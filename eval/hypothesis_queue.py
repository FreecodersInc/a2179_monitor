#!/usr/bin/env python3
"""Sequential, fault-tolerant hypothesis queue runner for Air CI (H-47..H-52 + runnable backlog).

Runs one hypothesis at a time in an isolated subprocess (or in-process for fast unit tests).
If any hypothesis crashes, times out, or raises an exception, the queue records its exact
failure reason and moves on to the next hypothesis. At the end, it writes ONE consolidated
summary.json and summary.md into --out so ci/write_results.py commits all outcomes in a
single results commit.

Usage:
  python eval/hypothesis_queue.py --out results/air/hypothesis_queue
  python eval/hypothesis_queue.py --run-one H-47 --out results/air/hypothesis_queue
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import random
import re
import statistics as st
import subprocess
import sys
import time
import traceback
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import gnn_experiment as GNN  # noqa: E402
import nested_cv as NCV  # noqa: E402
from a2179.normalize import normalize  # noqa: E402
from a2179.similarity import TfidfSim, char_ngrams  # noqa: E402
from a2179.target import DEFAULT_TARGET, load_target  # noqa: E402

# Reference EXP-031 baselines (5-fold grouped CV x 3 repeats, pooled test folds)
EXP031_BASELINES = {
    "a2179_screen": {
        "mlp_baseline": {"best_f1": 0.8366, "pr_auc": 0.8589, "roc_auc": 0.9675},
        "best_graph": {"name": "pyg_sage", "best_f1": 0.8571, "pr_auc": 0.8805, "roc_auc": 0.9718},
    },
    "de_jobs": {
        "mlp_baseline": {"best_f1": 0.8808, "pr_auc": 0.9469, "roc_auc": 0.9457},
        "best_graph": {"name": "pyg_sage", "best_f1": 0.8668, "pr_auc": 0.9225, "roc_auc": 0.9333},
        "best_embed_gated": {"name": "embed_bge-m3_gated", "best_f1": 0.8709},
    },
}

# Cheap backlog first (it fits the 600 s default with a wide margin, smoke run 35.8 s for all six),
# then the heavy new six, so a job that runs out of the total budget still lands the cheap results.
DEFAULT_QUEUE = [
    "H-26", "H-28", "H-36", "H-21", "H-29", "H-10",
    "H-47", "H-48", "H-49", "H-50", "H-51", "H-52",
]

# Per-hypothesis timeouts (seconds). H-47..H-52 run 5 folds x 3 repeats on both cases with graph and
# contrastive models, which on a passively cooled MacBook Air throttles under sustained load, so they
# get 2400 s each. Everything else keeps the --per-hyp-timeout default (600 s).
HEAVY_TIMEOUT_S = 2400
PER_HYP_TIMEOUT_S = {hid: HEAVY_TIMEOUT_S for hid in ("H-47", "H-48", "H-49", "H-50", "H-51", "H-52")}

# A hypothesis is not started when less than this many seconds of the total queue budget are left.
MIN_START_BUDGET_S = 60

SKIPPED_NON_RUNNABLE = {
    "H-02": "requires human timing of building a brand-new target profile from scratch",
    "H-05": "only 11 'buying/seeking' rows available; needs >= 50 manually labeled rows",
    "H-06": "inconclusive in EXP-007; doubling prototypes requires new human-authored prototypes",
    "H-07": "requires blind dual-annotator labeling of 100 rows by two humans",
    "H-09": "labeled.jsonl lacks price field; only 6 positives with price (needs >= 150)",
    "H-11": "already measured on CUDA MX130 in EXP-029 (max |dcos|=6.56e-7); Air is CPU-only",
    "H-18": "full transformer fine-tuning subsumed/tested via H-47/H-48 frozen+projection on CPU",
    "H-20": "requires LLM synthetic prototype generation (unavailable / disallowed)",
    "H-22": "requires LLM API access + 200 human-reviewed rows",
    "H-25": "requires cross-encoder reranker scores on all 430 A2179 rows (not cached)",
    "H-30": "inconclusive in EXP-003 due to only 4 sr_cyr rows; needs >= 50 Cyrillic rows",
    "H-31": "requires 2-week live monitor stream to measure daily human review queue",
    "H-32": "requires verified Serbian-to-English translations of >= 100 A2179 rows",
    "H-38": "only 12 KP positives with full card scraped; needs >= 15 from live scraping",
    "H-40": "requires 2-week live scraping of Limundo/KupindO + manual labeling",
    "H-41": "blocked by AliExpress/Temu robots.txt and JS challenge",
    "H-42": "blocked by eBay robots.txt and API key requirement",
}

# Published MTEB English/Multilingual Retrieval (v1 leaderboard) reference scores for H-28
MTEB_RETRIEVAL_REF = {
    "minilm": 39.2,
    "mpnet": 43.8,
    "labse": 33.0,
    "e5-small": 49.0,
    "e5-base": 50.3,
    "e5-base-en": 50.6,
    "e5-large": 52.7,
    "e5-large-instruct": 54.4,
    "bge-base-en": 53.3,
    "bge-m3": 54.6,
}


def _resolve_dataset_path(target_name: str) -> Path:
    unified = ROOT / "datasets" / target_name / "labeled.jsonl"
    if unified.is_file():
        return unified
    tg = load_target(target_name)
    if tg.eval.get("data"):
        p = ROOT / tg.eval["data"]
        if p.is_file():
            return p
    return ROOT / "eval" / "labeled.jsonl"


def load_case_bundle(
    target_name: str,
    folds: int = 5,
    repeats: int = 3,
    k: int = 8,
    svd_dim: int = 64,
    seed: int = 42,
    data_path: Path | None = None,
) -> dict:
    tg = load_target(target_name)
    if data_path is None:
        data_path = _resolve_dataset_path(target_name)
    rows = GNN.load_rows(data_path)
    y = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    groups = [normalize(r.get("title", "")) for r in rows]
    texts = [f"{r.get('title', '')} {r.get('snippet', '')}".strip() for r in rows]

    dense_paths = GNN.find_dense_files(None, target_name=tg.name)
    dense_map: dict[str, list[tuple[float, float]]] = {}
    for name, p in dense_paths.items():
        pairs = GNN.load_dense_pairs(p, rows)
        if pairs is not None:
            dense_map[name] = pairs

    tfidf_mat = GNN.build_tfidf_matrix(texts)
    tfidf_svd = GNN.svd_reduce(tfidf_mat, dim=svd_dim)
    edge_index, edge_weight = GNN.build_knn_graph(tfidf_mat, k=k)
    x_raw, feat_names, gates = GNN.build_node_features(rows, tfidf_svd, dense_map, target=tg)

    folds_per_repeat = [
        NCV.folds_grouped(y.tolist(), groups, folds, random.Random(seed + r))
        for r in range(repeats)
    ]
    return {
        "target": tg.name,
        "tg": tg,
        "path": str(data_path.relative_to(ROOT)) if data_path.is_relative_to(ROOT) else str(data_path),
        "rows": rows,
        "y": y,
        "groups": groups,
        "texts": texts,
        "dense_map": dense_map,
        "tfidf_mat": tfidf_mat,
        "tfidf_svd": tfidf_svd,
        "edge_index": edge_index,
        "edge_weight": edge_weight,
        "x_raw": x_raw,
        "feat_names": feat_names,
        "gates": gates,
        "folds_per_repeat": folds_per_repeat,
    }


def _summarize_pooled(
    all_y: list[int],
    all_s: list[float],
    all_p_f1: list[int],
    all_p_hr: list[int],
    rep_f1: list[float],
    rep_auc: list[float],
    rep_prauc: list[float],
    target_name: str,
    elapsed_s: float,
) -> dict:
    ay = np.array(all_y, dtype=np.int64)
    as_ = np.array(all_s, dtype=np.float64)
    bf = GNN.binary_metrics(ay, np.array(all_p_f1, dtype=np.int64))
    hr = GNN.binary_metrics(ay, np.array(all_p_hr, dtype=np.int64))
    fp_per_100 = round(bf["fp"] / max(1, bf["fp"] + bf["tn"]) * 100.0, 3)
    roc_auc = round(GNN.roc_auc_score(ay, as_), 4)
    pr_auc = round(GNN.pr_auc_score(ay, as_), 4)
    ref = EXP031_BASELINES.get(target_name, {})
    mlp_f1 = ref.get("mlp_baseline", {}).get("best_f1")
    grp_f1 = ref.get("best_graph", {}).get("best_f1")
    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "best_f1": bf["f1"],
        "precision": bf["precision"],
        "recall": bf["recall"],
        "macro_f1": bf["macro_f1"],
        "tp": bf["tp"],
        "fp": bf["fp"],
        "fn": bf["fn"],
        "tn": bf["tn"],
        "fp_per_100_neg": fp_per_100,
        "high_recall_95": hr,
        "repeat_f1_mean": round(st.mean(rep_f1), 4) if rep_f1 else 0.0,
        "repeat_f1_sd": round(st.stdev(rep_f1), 4) if len(rep_f1) > 1 else 0.0,
        "repeat_prauc_mean": round(st.mean(rep_prauc), 4) if rep_prauc else 0.0,
        "delta_vs_mlp_baseline": round(bf["f1"] - mlp_f1, 4) if mlp_f1 is not None else None,
        "delta_vs_best_graph": round(bf["f1"] - grp_f1, 4) if grp_f1 is not None else None,
        "elapsed_s": round(elapsed_s, 2),
    }


def _split_train_val(y: np.ndarray, tr_full: list[int], rnd: random.Random) -> tuple[list[int], list[int]]:
    tr_pos = [i for i in tr_full if y[i] == 1]
    tr_neg = [i for i in tr_full if y[i] == 0]
    rnd.shuffle(tr_pos)
    rnd.shuffle(tr_neg)
    vp = max(2, round(0.15 * len(tr_pos)))
    vn = max(5, round(0.15 * len(tr_neg)))
    val_idx = sorted(tr_pos[:vp] + tr_neg[:vn])
    tr_idx = sorted(tr_pos[vp:] + tr_neg[vn:])
    return tr_idx, val_idx


def _standardize_fold(x_raw: np.ndarray, tr_full: list[int]) -> np.ndarray:
    mu = x_raw[tr_full].mean(axis=0, keepdims=True)
    sd = x_raw[tr_full].std(axis=0, keepdims=True)
    sd = np.where(sd > 1e-6, sd, 1.0)
    return np.clip((x_raw - mu) / sd, -5.0, 5.0).astype(np.float32)


def _train_mlp_fold(x_feat: np.ndarray, y: np.ndarray, tr_idx: list[int], val_idx: list[int],
                    epochs: int, hidden: int, lr: float, wd: float, seed: int, device_str: str) -> np.ndarray:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    device = torch.device(device_str)
    x_t = torch.from_numpy(x_feat.astype(np.float32)).to(device)
    y_t = torch.from_numpy(y.astype(np.int64)).to(device)

    class MLP(nn.Module):
        def __init__(self, in_ch: int, hid: int):
            super().__init__()
            self.fc1 = nn.Linear(in_ch, hid)
            self.fc2 = nn.Linear(hid, 2)

        def forward(self, x):
            return self.fc2(F.dropout(F.relu(self.fc1(x)), p=0.4, training=self.training))

    n_pos_tr = max(1, int(y[tr_idx].sum()))
    n_neg_tr = max(1, len(tr_idx) - n_pos_tr)
    pos_w = min(5.0, math.sqrt(n_neg_tr / n_pos_tr))
    crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_w], dtype=torch.float32, device=device))

    model = MLP(x_feat.shape[1], hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best_v = float("inf")
    best_state = None
    tr_t = torch.tensor(tr_idx, dtype=torch.long, device=device)
    val_t = torch.tensor(val_idx, dtype=torch.long, device=device)

    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = crit(model(x_t)[tr_t], y_t[tr_t])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            vl = float(crit(model(x_t)[val_t], y_t[val_t]).item())
            if vl < best_v:
                best_v = vl
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        return F.softmax(model(x_t), dim=1)[:, 1].detach().cpu().numpy()


# ---------------------------------------------------------------------------
# H-47: Supervised Contrastive Loss (Khosla et al. 2021) projection -> MLP
# ---------------------------------------------------------------------------
def run_h47(cfg: dict) -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device(cfg["device"])
    out_cases = {}
    for tgt in ("a2179_screen", "de_jobs"):
        t0 = time.time()
        b = load_case_bundle(tgt, folds=cfg["folds"], repeats=cfg["repeats"], seed=cfg["seed"])
        x_raw, y, folds_per_repeat = b["x_raw"], b["y"], b["folds_per_repeat"]
        n = len(y)

        variants = ("supcon_concat_mlp", "supcon_proj_mlp")
        store = {k: {"ay": [], "as": [], "ap1": [], "aph": [], "rf1": [], "rauc": [], "rprauc": []}
                 for k in variants}

        for r_idx, folds in enumerate(folds_per_repeat):
            r_buf = {k: {"y": [], "s": [], "p": []} for k in variants}
            for f_idx, te in enumerate(folds):
                fseed = cfg["seed"] + 4700 + r_idx * 100 + f_idx
                torch.manual_seed(fseed)
                np.random.seed(fseed)
                rnd = random.Random(fseed)
                te_set = set(te)
                tr_full = [i for i in range(n) if i not in te_set]
                tr_idx, val_idx = _split_train_val(y, tr_full, rnd)
                x_std = _standardize_fold(x_raw, tr_full)

                proj_dim = 32
                enc = nn.Sequential(
                    nn.Linear(x_std.shape[1], 64),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(64, proj_dim),
                ).to(device)
                opt = torch.optim.Adam(enc.parameters(), lr=5e-3, weight_decay=5e-4)
                x_tr = torch.from_numpy(x_std[tr_idx]).to(device)
                y_tr = torch.from_numpy(y[tr_idx]).long().to(device)
                temp = 0.1
                m_tr = len(tr_idx)
                same = (y_tr.unsqueeze(0) == y_tr.unsqueeze(1)).float()
                eye = torch.eye(m_tr, device=device)
                pos_mask = same * (1.0 - eye)
                valid = pos_mask.sum(dim=1) > 0

                for _ in range(min(cfg["epochs"], 120)):
                    enc.train()
                    opt.zero_grad()
                    z = F.normalize(enc(x_tr), dim=1)
                    logits = (z @ z.T) / temp
                    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
                    exp_l = torch.exp(logits) * (1.0 - eye)
                    log_prob = logits - torch.log(exp_l.sum(dim=1, keepdim=True) + 1e-8)
                    mean_log_pos = (pos_mask * log_prob).sum(dim=1) / (pos_mask.sum(dim=1) + 1e-8)
                    loss = -mean_log_pos[valid].mean()
                    loss.backward()
                    opt.step()

                enc.eval()
                with torch.no_grad():
                    z_all = F.normalize(enc(torch.from_numpy(x_std).to(device)), dim=1).cpu().numpy()

                feat_map = {
                    "supcon_concat_mlp": np.concatenate([x_std, z_all], axis=1),
                    "supcon_proj_mlp": z_all,
                }
                for vname, xf in feat_map.items():
                    probs = _train_mlp_fold(xf, y, tr_idx, val_idx, cfg["epochs"], cfg["hidden"],
                                            0.01, 5e-4, fseed + 17, cfg["device"])
                    t_f1 = GNN.tune_threshold(y[val_idx], probs[val_idx], min_recall=None)
                    t_hr = GNN.tune_threshold(y[val_idx], probs[val_idx], min_recall=0.95)
                    p_f1 = (probs[te] >= t_f1).astype(np.int64)
                    p_hr = (probs[te] >= t_hr).astype(np.int64)
                    r_buf[vname]["y"].extend(y[te].tolist())
                    r_buf[vname]["s"].extend(probs[te].tolist())
                    r_buf[vname]["p"].extend(p_f1.tolist())
                    store[vname]["ay"].extend(y[te].tolist())
                    store[vname]["as"].extend(probs[te].tolist())
                    store[vname]["ap1"].extend(p_f1.tolist())
                    store[vname]["aph"].extend(p_hr.tolist())

            for vname in variants:
                ry = np.array(r_buf[vname]["y"])
                rs = np.array(r_buf[vname]["s"])
                rp = np.array(r_buf[vname]["p"])
                store[vname]["rf1"].append(GNN.binary_metrics(ry, rp)["f1"])
                store[vname]["rauc"].append(GNN.roc_auc_score(ry, rs))
                store[vname]["rprauc"].append(GNN.pr_auc_score(ry, rs))

        elapsed = time.time() - t0
        v_res = {
            k: _summarize_pooled(s["ay"], s["as"], s["ap1"], s["aph"], s["rf1"], s["rauc"], s["rprauc"], tgt, elapsed)
            for k, s in store.items()
        }
        best_k = max(v_res.keys(), key=lambda k: (v_res[k]["best_f1"], v_res[k]["pr_auc"]))
        out_cases[tgt] = {"best_variant": best_k, **v_res[best_k], "variants": v_res}

    return {"id": "H-47", "title": "SupCon projection -> MLP", "cases": out_cases}


# ---------------------------------------------------------------------------
# H-48: In-fold Hard-Negative Mining + Triplet/InfoNCE projection -> MLP
# ---------------------------------------------------------------------------
def run_h48(cfg: dict) -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device(cfg["device"])
    out_cases = {}
    for tgt in ("a2179_screen", "de_jobs"):
        t0 = time.time()
        b = load_case_bundle(tgt, folds=cfg["folds"], repeats=cfg["repeats"], seed=cfg["seed"])
        x_raw, y, tfidf_mat, folds_per_repeat = b["x_raw"], b["y"], b["tfidf_mat"], b["folds_per_repeat"]
        n = len(y)
        sim_all = tfidf_mat @ tfidf_mat.T

        ay, as_, ap1, aph = [], [], [], []
        rf1, rauc, rprauc = [], [], []

        for r_idx, folds in enumerate(folds_per_repeat):
            ry, rs, rp = [], [], []
            for f_idx, te in enumerate(folds):
                fseed = cfg["seed"] + 4800 + r_idx * 100 + f_idx
                torch.manual_seed(fseed)
                np.random.seed(fseed)
                rnd = random.Random(fseed)
                te_set = set(te)
                tr_full = [i for i in range(n) if i not in te_set]
                tr_idx, val_idx = _split_train_val(y, tr_full, rnd)
                x_std = _standardize_fold(x_raw, tr_full)

                pos_local = [idx for idx, gi in enumerate(tr_idx) if y[gi] == 1]
                neg_local = [idx for idx, gi in enumerate(tr_idx) if y[gi] == 0]
                sim_tr = sim_all[np.ix_(tr_idx, tr_idx)]

                hard_triplets = []
                k_hard = min(5, len(neg_local))
                for p_i in pos_local:
                    neg_sims = [(float(sim_tr[p_i, n_j]), n_j) for n_j in neg_local]
                    neg_sims.sort(reverse=True)
                    hard_negs = [n_j for _, n_j in neg_sims[:k_hard]]
                    other_pos = [p2 for p2 in pos_local if p2 != p_i]
                    if not other_pos:
                        continue
                    p_sims = [(float(sim_tr[p_i, p2]), p2) for p2 in other_pos]
                    p_sims.sort(reverse=True)
                    p_pos = p_sims[0][1]
                    for hn in hard_negs:
                        hard_triplets.append((p_i, p_pos, hn))

                proj_dim = 32
                enc = nn.Sequential(
                    nn.Linear(x_std.shape[1], 64),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(64, proj_dim),
                ).to(device)
                opt = torch.optim.Adam(enc.parameters(), lr=5e-3, weight_decay=5e-4)
                x_tr_t = torch.from_numpy(x_std[tr_idx]).to(device)
                y_tr_t = torch.from_numpy(y[tr_idx]).long().to(device)

                if hard_triplets:
                    a_idx = torch.tensor([t[0] for t in hard_triplets], dtype=torch.long, device=device)
                    p_idx = torch.tensor([t[1] for t in hard_triplets], dtype=torch.long, device=device)
                    n_idx = torch.tensor([t[2] for t in hard_triplets], dtype=torch.long, device=device)
                triplet_fn = nn.TripletMarginLoss(margin=0.3, p=2.0)

                m_tr = len(tr_idx)
                same = (y_tr_t.unsqueeze(0) == y_tr_t.unsqueeze(1)).float()
                eye = torch.eye(m_tr, device=device)
                pos_mask = same * (1.0 - eye)
                neg_mask = 1.0 - same
                valid = pos_mask.sum(dim=1) > 0
                sim_t = torch.from_numpy(np.clip(sim_tr, 0.0, 1.0).astype(np.float32)).to(device)
                hard_w = 1.0 + 3.0 * sim_t * neg_mask

                for _ in range(min(cfg["epochs"], 120)):
                    enc.train()
                    opt.zero_grad()
                    z = F.normalize(enc(x_tr_t), dim=1)
                    logits = (z @ z.T) / 0.1
                    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
                    exp_l = torch.exp(logits) * (1.0 - eye) * (pos_mask + hard_w * neg_mask)
                    log_prob = logits - torch.log(exp_l.sum(dim=1, keepdim=True) + 1e-8)
                    infonce = -((pos_mask * log_prob).sum(dim=1) / (pos_mask.sum(dim=1) + 1e-8))[valid].mean()
                    loss = infonce
                    if hard_triplets:
                        loss = loss + triplet_fn(z[a_idx], z[p_idx], z[n_idx])
                    loss.backward()
                    opt.step()

                enc.eval()
                with torch.no_grad():
                    z_all = F.normalize(enc(torch.from_numpy(x_std).to(device)), dim=1).cpu().numpy()

                xf = np.concatenate([x_std, z_all], axis=1)
                probs = _train_mlp_fold(xf, y, tr_idx, val_idx, cfg["epochs"], cfg["hidden"],
                                        0.01, 5e-4, fseed + 23, cfg["device"])
                t_f1 = GNN.tune_threshold(y[val_idx], probs[val_idx], min_recall=None)
                t_hr = GNN.tune_threshold(y[val_idx], probs[val_idx], min_recall=0.95)
                p_f1 = (probs[te] >= t_f1).astype(np.int64)
                p_hr = (probs[te] >= t_hr).astype(np.int64)
                ry.extend(y[te].tolist())
                rs.extend(probs[te].tolist())
                rp.extend(p_f1.tolist())
                ay.extend(y[te].tolist())
                as_.extend(probs[te].tolist())
                ap1.extend(p_f1.tolist())
                aph.extend(p_hr.tolist())

            rf1.append(GNN.binary_metrics(np.array(ry), np.array(rp))["f1"])
            rauc.append(GNN.roc_auc_score(np.array(ry), np.array(rs)))
            rprauc.append(GNN.pr_auc_score(np.array(ry), np.array(rs)))

        out_cases[tgt] = _summarize_pooled(ay, as_, ap1, aph, rf1, rauc, rprauc, tgt, time.time() - t0)

    return {"id": "H-48", "title": "In-fold hard-negative mining (Triplet + hard InfoNCE) -> MLP", "cases": out_cases}


# ---------------------------------------------------------------------------
# H-49: APPNP ("Predict then Propagate") and SGC ("SGConv") on kNN k=8 graph
# ---------------------------------------------------------------------------
def run_h49(cfg: dict) -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.data import Data
    from torch_geometric.nn import APPNP, SGConv

    device = torch.device(cfg["device"])

    class APPNPNet(nn.Module):
        def __init__(self, in_ch: int, hid: int, alpha: float = 0.15):
            super().__init__()
            self.fc1 = nn.Linear(in_ch, hid)
            self.fc2 = nn.Linear(hid, 2)
            self.prop = APPNP(K=10, alpha=alpha)

        def forward(self, data):
            h = F.dropout(F.relu(self.fc1(data.x)), p=0.4, training=self.training)
            logits = self.fc2(h)
            return self.prop(logits, data.edge_index, data.edge_weight)

    class SGCNet(nn.Module):
        def __init__(self, in_ch: int, hid: int):
            super().__init__()
            self.conv = SGConv(in_ch, 2, K=2, cached=False)

        def forward(self, data):
            return self.conv(data.x, data.edge_index, data.edge_weight)

    builders = {"pyg_appnp": APPNPNet, "pyg_sgc": SGCNet}
    out_cases = {}

    for tgt in ("a2179_screen", "de_jobs"):
        b = load_case_bundle(tgt, folds=cfg["folds"], repeats=cfg["repeats"], k=8, seed=cfg["seed"])
        x_raw, y, folds_per_repeat = b["x_raw"], b["y"], b["folds_per_repeat"]
        edge_index_t = torch.from_numpy(b["edge_index"]).long().to(device)
        edge_weight_t = torch.from_numpy(b["edge_weight"]).float().to(device)
        y_t = torch.from_numpy(y).long().to(device)
        n = len(y)
        in_ch = x_raw.shape[1]

        v_res = {}
        for m_idx, (vname, cls) in enumerate(builders.items()):
            t0 = time.time()
            ay, as_, ap1, aph = [], [], [], []
            rf1, rauc, rprauc = [], [], []
            for r_idx, folds in enumerate(folds_per_repeat):
                ry, rs, rp = [], [], []
                for f_idx, te in enumerate(folds):
                    fseed = cfg["seed"] + 4900 + m_idx * 500 + r_idx * 100 + f_idx
                    torch.manual_seed(fseed)
                    np.random.seed(fseed)
                    rnd = random.Random(fseed)
                    te_set = set(te)
                    tr_full = [i for i in range(n) if i not in te_set]
                    tr_idx, val_idx = _split_train_val(y, tr_full, rnd)
                    x_std = _standardize_fold(x_raw, tr_full)

                    tr_m = torch.zeros(n, dtype=torch.bool, device=device)
                    va_m = torch.zeros(n, dtype=torch.bool, device=device)
                    tr_m[tr_idx] = True
                    va_m[val_idx] = True
                    data = Data(x=torch.from_numpy(x_std).to(device), edge_index=edge_index_t,
                                edge_weight=edge_weight_t, y=y_t, train_mask=tr_m, val_mask=va_m)

                    n_pos_tr = max(1, int(y[tr_idx].sum()))
                    n_neg_tr = max(1, len(tr_idx) - n_pos_tr)
                    pos_w = min(5.0, math.sqrt(n_neg_tr / n_pos_tr))
                    crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_w], dtype=torch.float32, device=device))

                    model = cls(in_ch, cfg["hidden"]).to(device)
                    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
                    best_v, best_state = float("inf"), None
                    for _ in range(cfg["epochs"]):
                        model.train()
                        opt.zero_grad()
                        loss = crit(model(data)[tr_m], y_t[tr_m])
                        loss.backward()
                        opt.step()
                        model.eval()
                        with torch.no_grad():
                            vl = float(crit(model(data)[va_m], y_t[va_m]).item())
                            if vl < best_v:
                                best_v = vl
                                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    if best_state is not None:
                        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
                    model.eval()
                    with torch.no_grad():
                        probs = F.softmax(model(data), dim=1)[:, 1].detach().cpu().numpy()

                    t_f1 = GNN.tune_threshold(y[val_idx], probs[val_idx], min_recall=None)
                    t_hr = GNN.tune_threshold(y[val_idx], probs[val_idx], min_recall=0.95)
                    p_f1 = (probs[te] >= t_f1).astype(np.int64)
                    p_hr = (probs[te] >= t_hr).astype(np.int64)
                    ry.extend(y[te].tolist())
                    rs.extend(probs[te].tolist())
                    rp.extend(p_f1.tolist())
                    ay.extend(y[te].tolist())
                    as_.extend(probs[te].tolist())
                    ap1.extend(p_f1.tolist())
                    aph.extend(p_hr.tolist())
                rf1.append(GNN.binary_metrics(np.array(ry), np.array(rp))["f1"])
                rauc.append(GNN.roc_auc_score(np.array(ry), np.array(rs)))
                rprauc.append(GNN.pr_auc_score(np.array(ry), np.array(rs)))
            v_res[vname] = _summarize_pooled(ay, as_, ap1, aph, rf1, rauc, rprauc, tgt, time.time() - t0)

        best_k = max(v_res.keys(), key=lambda k: (v_res[k]["best_f1"], v_res[k]["pr_auc"]))
        out_cases[tgt] = {"best_variant": best_k, **v_res[best_k], "variants": v_res}

    return {"id": "H-49", "title": "APPNP & SGC propagation over MLP on kNN k=8 graph", "cases": out_cases}


# ---------------------------------------------------------------------------
# H-50: Heterogeneous / Bipartite Attribute Graph (Text GCN / HAN-style HeteroConv)
# ---------------------------------------------------------------------------
def _build_bipartite_attr_edges(rows: list[dict], max_attrs: int = 250) -> tuple[np.ndarray, int]:
    """Extract domain attributes (word tokens, source, company, lang) with df in [2, 0.5*N]."""
    n = len(rows)
    item_attrs: list[set[str]] = []
    df = Counter()
    for r in rows:
        attrs = set()
        if r.get("source"):
            attrs.add(f"src:{normalize(str(r['source']))}")
        if r.get("company"):
            attrs.add(f"co:{normalize(str(r['company']))}")
        if r.get("lang"):
            attrs.add(f"lang:{str(r['lang']).lower()}")
        toks = re.findall(r"[a-z0-9]{3,}", normalize(f"{r.get('title', '')} {r.get('snippet', '')}"))
        for tok in set(toks):
            attrs.add(f"tok:{tok}")
        item_attrs.append(attrs)
        df.update(attrs)

    max_df = max(3, int(0.5 * n))
    vocab = [a for a, c in df.most_common() if 2 <= c <= max_df][:max_attrs]
    if not vocab:
        vocab = [a for a, _ in df.most_common(min(50, len(df)))]
    a_idx = {a: i for i, a in enumerate(vocab)}

    src, dst = [], []
    for i, attrs in enumerate(item_attrs):
        for a in attrs:
            j = a_idx.get(a)
            if j is not None:
                src.append(i)
                dst.append(j)
    if not src:
        return np.zeros((2, 0), dtype=np.int64), len(vocab)
    return np.array([src, dst], dtype=np.int64), len(vocab)


def run_h50(cfg: dict) -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import HeteroConv, SAGEConv

    device = torch.device(cfg["device"])

    class HeteroAttrGNN(nn.Module):
        def __init__(self, in_ch: int, hid: int):
            super().__init__()
            self.conv1 = HeteroConv({
                ("item", "has_attr", "attr"): SAGEConv((in_ch, in_ch), hid),
                ("attr", "rev_has_attr", "item"): SAGEConv((in_ch, in_ch), hid),
            }, aggr="sum")
            self.conv2 = HeteroConv({
                ("item", "has_attr", "attr"): SAGEConv((hid, hid), hid),
                ("attr", "rev_has_attr", "item"): SAGEConv((hid, hid), hid),
            }, aggr="sum")
            self.head = nn.Linear(hid, 2)

        def forward(self, x_dict, edge_index_dict):
            h = self.conv1(x_dict, edge_index_dict)
            h = {k: F.dropout(F.relu(v), p=0.4, training=self.training) for k, v in h.items()}
            h = self.conv2(h, edge_index_dict)
            h_item = F.dropout(F.relu(h["item"]), p=0.3, training=self.training)
            return self.head(h_item)

    out_cases = {}
    for tgt in ("a2179_screen", "de_jobs"):
        t0 = time.time()
        b = load_case_bundle(tgt, folds=cfg["folds"], repeats=cfg["repeats"], seed=cfg["seed"])
        x_raw, y, rows, folds_per_repeat = b["x_raw"], b["y"], b["rows"], b["folds_per_repeat"]
        n = len(y)
        bi_edges, n_attrs = _build_bipartite_attr_edges(rows)
        e_i2a = torch.from_numpy(bi_edges).long().to(device)
        e_a2i = torch.stack([e_i2a[1], e_i2a[0]], dim=0)
        edge_dict = {("item", "has_attr", "attr"): e_i2a, ("attr", "rev_has_attr", "item"): e_a2i}
        y_t = torch.from_numpy(y).long().to(device)

        ay, as_, ap1, aph = [], [], [], []
        rf1, rauc, rprauc = [], [], []
        for r_idx, folds in enumerate(folds_per_repeat):
            ry, rs, rp = [], [], []
            for f_idx, te in enumerate(folds):
                fseed = cfg["seed"] + 5000 + r_idx * 100 + f_idx
                torch.manual_seed(fseed)
                np.random.seed(fseed)
                rnd = random.Random(fseed)
                te_set = set(te)
                tr_full = [i for i in range(n) if i not in te_set]
                tr_idx, val_idx = _split_train_val(y, tr_full, rnd)
                x_std = _standardize_fold(x_raw, tr_full)

                attr_x = np.zeros((max(1, n_attrs), x_std.shape[1]), dtype=np.float32)
                attr_cnt = np.zeros((max(1, n_attrs), 1), dtype=np.float32)
                for ii, aj in zip(bi_edges[0], bi_edges[1]):
                    attr_x[aj] += x_std[ii]
                    attr_cnt[aj, 0] += 1.0
                attr_x = attr_x / np.maximum(attr_cnt, 1.0)

                x_dict = {
                    "item": torch.from_numpy(x_std).to(device),
                    "attr": torch.from_numpy(attr_x).to(device),
                }
                tr_t = torch.tensor(tr_idx, dtype=torch.long, device=device)
                va_t = torch.tensor(val_idx, dtype=torch.long, device=device)
                n_pos_tr = max(1, int(y[tr_idx].sum()))
                n_neg_tr = max(1, len(tr_idx) - n_pos_tr)
                pos_w = min(5.0, math.sqrt(n_neg_tr / n_pos_tr))
                crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_w], dtype=torch.float32, device=device))

                model = HeteroAttrGNN(x_std.shape[1], cfg["hidden"]).to(device)
                opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
                best_v, best_state = float("inf"), None
                for _ in range(cfg["epochs"]):
                    model.train()
                    opt.zero_grad()
                    loss = crit(model(x_dict, edge_dict)[tr_t], y_t[tr_t])
                    loss.backward()
                    opt.step()
                    model.eval()
                    with torch.no_grad():
                        vl = float(crit(model(x_dict, edge_dict)[va_t], y_t[va_t]).item())
                        if vl < best_v:
                            best_v = vl
                            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if best_state is not None:
                    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
                model.eval()
                with torch.no_grad():
                    probs = F.softmax(model(x_dict, edge_dict), dim=1)[:, 1].detach().cpu().numpy()

                t_f1 = GNN.tune_threshold(y[val_idx], probs[val_idx], min_recall=None)
                t_hr = GNN.tune_threshold(y[val_idx], probs[val_idx], min_recall=0.95)
                p_f1 = (probs[te] >= t_f1).astype(np.int64)
                p_hr = (probs[te] >= t_hr).astype(np.int64)
                ry.extend(y[te].tolist())
                rs.extend(probs[te].tolist())
                rp.extend(p_f1.tolist())
                ay.extend(y[te].tolist())
                as_.extend(probs[te].tolist())
                ap1.extend(p_f1.tolist())
                aph.extend(p_hr.tolist())
            rf1.append(GNN.binary_metrics(np.array(ry), np.array(rp))["f1"])
            rauc.append(GNN.roc_auc_score(np.array(ry), np.array(rs)))
            rprauc.append(GNN.pr_auc_score(np.array(ry), np.array(rs)))

        out_cases[tgt] = {
            "attr_nodes": n_attrs,
            "bipartite_edges": int(bi_edges.shape[1]),
            **_summarize_pooled(ay, as_, ap1, aph, rf1, rauc, rprauc, tgt, time.time() - t0),
        }

    return {"id": "H-50", "title": "Heterogeneous bipartite item-attribute graph (HeteroConv)", "cases": out_cases}


# ---------------------------------------------------------------------------
# H-51: Learned Graph Structure (LDS-style edge gating + pruning) + DropEdge
# ---------------------------------------------------------------------------
def run_h51(cfg: dict) -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import GCNConv
    from torch_geometric.utils import dropout_edge

    device = torch.device(cfg["device"])

    class LearnedGraphDropEdgeNet(nn.Module):
        def __init__(self, in_ch: int, hid: int, num_edges: int):
            super().__init__()
            self.edge_logits = nn.Parameter(torch.zeros(num_edges))
            self.conv1 = GCNConv(in_ch, hid)
            self.conv2 = GCNConv(hid, 2)

        def forward(self, x, edge_index, base_weight, drop_p: float = 0.3):
            gates = torch.sigmoid(self.edge_logits) * base_weight
            if self.training and drop_p > 0.0:
                ei, mask = dropout_edge(edge_index, p=drop_p, training=True)
                ew = gates[mask]
            else:
                ei, ew = edge_index, gates
            h = F.dropout(F.relu(self.conv1(x, ei, ew)), p=0.4, training=self.training)
            return self.conv2(h, ei, ew), gates

    out_cases = {}
    for tgt in ("a2179_screen", "de_jobs"):
        t0 = time.time()
        b = load_case_bundle(tgt, folds=cfg["folds"], repeats=cfg["repeats"], k=16, seed=cfg["seed"])
        x_raw, y, folds_per_repeat = b["x_raw"], b["y"], b["folds_per_repeat"]
        ei_t = torch.from_numpy(b["edge_index"]).long().to(device)
        ew_t = torch.from_numpy(b["edge_weight"]).float().to(device)
        y_t = torch.from_numpy(y).long().to(device)
        n = len(y)

        ay, as_, ap1, aph = [], [], [], []
        rf1, rauc, rprauc = [], [], []
        for r_idx, folds in enumerate(folds_per_repeat):
            ry, rs, rp = [], [], []
            for f_idx, te in enumerate(folds):
                fseed = cfg["seed"] + 5100 + r_idx * 100 + f_idx
                torch.manual_seed(fseed)
                np.random.seed(fseed)
                rnd = random.Random(fseed)
                te_set = set(te)
                tr_full = [i for i in range(n) if i not in te_set]
                tr_idx, val_idx = _split_train_val(y, tr_full, rnd)
                x_std = _standardize_fold(x_raw, tr_full)
                x_t = torch.from_numpy(x_std).to(device)
                tr_t = torch.tensor(tr_idx, dtype=torch.long, device=device)
                va_t = torch.tensor(val_idx, dtype=torch.long, device=device)

                n_pos_tr = max(1, int(y[tr_idx].sum()))
                n_neg_tr = max(1, len(tr_idx) - n_pos_tr)
                pos_w = min(5.0, math.sqrt(n_neg_tr / n_pos_tr))
                crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_w], dtype=torch.float32, device=device))

                model = LearnedGraphDropEdgeNet(x_std.shape[1], cfg["hidden"], ei_t.shape[1]).to(device)
                opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
                best_v, best_state = float("inf"), None
                for _ in range(cfg["epochs"]):
                    model.train()
                    opt.zero_grad()
                    logits, gates = model(x_t, ei_t, ew_t, drop_p=0.3)
                    loss = crit(logits[tr_t], y_t[tr_t]) + 0.01 * gates.mean()
                    loss.backward()
                    opt.step()
                    model.eval()
                    with torch.no_grad():
                        vl_logits, _ = model(x_t, ei_t, ew_t, drop_p=0.0)
                        vl = float(crit(vl_logits[va_t], y_t[va_t]).item())
                        if vl < best_v:
                            best_v = vl
                            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if best_state is not None:
                    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
                model.eval()
                with torch.no_grad():
                    logits, _ = model(x_t, ei_t, ew_t, drop_p=0.0)
                    probs = F.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()

                t_f1 = GNN.tune_threshold(y[val_idx], probs[val_idx], min_recall=None)
                t_hr = GNN.tune_threshold(y[val_idx], probs[val_idx], min_recall=0.95)
                p_f1 = (probs[te] >= t_f1).astype(np.int64)
                p_hr = (probs[te] >= t_hr).astype(np.int64)
                ry.extend(y[te].tolist())
                rs.extend(probs[te].tolist())
                rp.extend(p_f1.tolist())
                ay.extend(y[te].tolist())
                as_.extend(probs[te].tolist())
                ap1.extend(p_f1.tolist())
                aph.extend(p_hr.tolist())
            rf1.append(GNN.binary_metrics(np.array(ry), np.array(rp))["f1"])
            rauc.append(GNN.roc_auc_score(np.array(ry), np.array(rs)))
            rprauc.append(GNN.pr_auc_score(np.array(ry), np.array(rs)))

        out_cases[tgt] = _summarize_pooled(ay, as_, ap1, aph, rf1, rauc, rprauc, tgt, time.time() - t0)

    return {"id": "H-51", "title": "Learned graph structure (edge gating + L1 pruning) + DropEdge", "cases": out_cases}


# ---------------------------------------------------------------------------
# H-52: Unsupervised Pretraining (SimCSE-style dropout contrastive + DGI) -> MLP
# ---------------------------------------------------------------------------
def _load_extra_unlabeled_texts(target_name: str) -> list[str]:
    texts = []
    for fname in ("unlabeled_pool.jsonl", "holdout.jsonl"):
        p = ROOT / "datasets" / target_name / fname
        if p.is_file():
            for r in GNN.load_rows(p):
                t = f"{r.get('title', '')} {r.get('snippet', '')}".strip()
                if t:
                    texts.append(t)
    return texts


def run_h52(cfg: dict) -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import DeepGraphInfomax, GCNConv

    device = torch.device(cfg["device"])
    out_cases = {}

    for tgt in ("a2179_screen", "de_jobs"):
        b = load_case_bundle(tgt, folds=cfg["folds"], repeats=cfg["repeats"], k=8, seed=cfg["seed"])
        x_raw, y, folds_per_repeat = b["x_raw"], b["y"], b["folds_per_repeat"]
        n = len(y)
        extra_texts = _load_extra_unlabeled_texts(tgt)
        all_texts = b["texts"] + extra_texts
        tfidf_all = GNN.build_tfidf_matrix(all_texts)
        svd_all = GNN.svd_reduce(tfidf_all, dim=64)
        ei_all, ew_all = GNN.build_knn_graph(tfidf_all, k=8)

        mu_u = svd_all.mean(axis=0, keepdims=True)
        sd_u = np.where(svd_all.std(axis=0, keepdims=True) > 1e-6, svd_all.std(axis=0, keepdims=True), 1.0)
        xu_t = torch.from_numpy(((svd_all - mu_u) / sd_u).astype(np.float32)).to(device)
        ei_all_t = torch.from_numpy(ei_all).long().to(device)
        ew_all_t = torch.from_numpy(ew_all).float().to(device)

        t0 = time.time()
        torch.manual_seed(cfg["seed"] + 5201)
        simcse_enc = nn.Sequential(
            nn.Linear(xu_t.shape[1], 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 32),
        ).to(device)
        opt_s = torch.optim.Adam(simcse_enc.parameters(), lr=3e-3, weight_decay=1e-4)
        m_u = xu_t.shape[0]
        batch_sz = min(128, m_u)
        for _ in range(min(cfg["epochs"], 100)):
            simcse_enc.train()
            perm = torch.randperm(m_u, device=device)
            for start in range(0, m_u, batch_sz):
                idx = perm[start:start + batch_sz]
                if len(idx) < 4:
                    continue
                opt_s.zero_grad()
                z1 = F.normalize(simcse_enc(xu_t[idx]), dim=1)
                z2 = F.normalize(simcse_enc(xu_t[idx]), dim=1)
                logits = (z1 @ z2.T) / 0.1
                labels = torch.arange(len(idx), device=device)
                loss = F.cross_entropy(logits, labels)
                loss.backward()
                opt_s.step()
        simcse_enc.eval()
        with torch.no_grad():
            z_simcse = F.normalize(simcse_enc(xu_t[:n]), dim=1).cpu().numpy()
        simcse_pretrain_s = time.time() - t0

        t1 = time.time()
        torch.manual_seed(cfg["seed"] + 5202)

        class DGIEncoder(nn.Module):
            def __init__(self, in_ch: int, hid: int):
                super().__init__()
                self.conv = GCNConv(in_ch, hid)
                self.prelu = nn.PReLU(hid)

            def forward(self, x, edge_index, edge_weight):
                return self.prelu(self.conv(x, edge_index, edge_weight))

        def corruption(x, edge_index, edge_weight):
            return x[torch.randperm(x.size(0), device=x.device)], edge_index, edge_weight

        dgi = DeepGraphInfomax(
            hidden_channels=32,
            encoder=DGIEncoder(xu_t.shape[1], 32),
            summary=lambda z, *args, **kwargs: torch.sigmoid(z.mean(dim=0)),
            corruption=corruption,
        ).to(device)
        opt_d = torch.optim.Adam(dgi.parameters(), lr=5e-3)
        for _ in range(min(cfg["epochs"], 100)):
            dgi.train()
            opt_d.zero_grad()
            pos_z, neg_z, summary = dgi(xu_t, ei_all_t, ew_all_t)
            loss = dgi.loss(pos_z, neg_z, summary)
            loss.backward()
            opt_d.step()
        dgi.eval()
        with torch.no_grad():
            z_dgi, _, _ = dgi(xu_t, ei_all_t, ew_all_t)
            z_dgi_np = F.normalize(z_dgi[:n], dim=1).cpu().numpy()
        dgi_pretrain_s = time.time() - t1

        v_res = {}
        for vname, z_pre, pt_s in (("simcse_mlp", z_simcse, simcse_pretrain_s), ("dgi_mlp", z_dgi_np, dgi_pretrain_s)):
            t_ev = time.time()
            ay, as_, ap1, aph = [], [], [], []
            rf1, rauc, rprauc = [], [], []
            for r_idx, folds in enumerate(folds_per_repeat):
                ry, rs, rp = [], [], []
                for f_idx, te in enumerate(folds):
                    fseed = cfg["seed"] + 5250 + r_idx * 100 + f_idx
                    rnd = random.Random(fseed)
                    te_set = set(te)
                    tr_full = [i for i in range(n) if i not in te_set]
                    tr_idx, val_idx = _split_train_val(y, tr_full, rnd)
                    x_std = _standardize_fold(x_raw, tr_full)
                    xf = np.concatenate([x_std, z_pre], axis=1)
                    probs = _train_mlp_fold(xf, y, tr_idx, val_idx, cfg["epochs"], cfg["hidden"],
                                            0.01, 5e-4, fseed + 11, cfg["device"])
                    t_f1 = GNN.tune_threshold(y[val_idx], probs[val_idx], min_recall=None)
                    t_hr = GNN.tune_threshold(y[val_idx], probs[val_idx], min_recall=0.95)
                    p_f1 = (probs[te] >= t_f1).astype(np.int64)
                    p_hr = (probs[te] >= t_hr).astype(np.int64)
                    ry.extend(y[te].tolist())
                    rs.extend(probs[te].tolist())
                    rp.extend(p_f1.tolist())
                    ay.extend(y[te].tolist())
                    as_.extend(probs[te].tolist())
                    ap1.extend(p_f1.tolist())
                    aph.extend(p_hr.tolist())
                rf1.append(GNN.binary_metrics(np.array(ry), np.array(rp))["f1"])
                rauc.append(GNN.roc_auc_score(np.array(ry), np.array(rs)))
                rprauc.append(GNN.pr_auc_score(np.array(ry), np.array(rs)))
            v_res[vname] = _summarize_pooled(ay, as_, ap1, aph, rf1, rauc, rprauc, tgt, pt_s + (time.time() - t_ev))

        best_k = max(v_res.keys(), key=lambda k: (v_res[k]["best_f1"], v_res[k]["pr_auc"]))
        out_cases[tgt] = {
            "unlabeled_extra_rows": len(extra_texts),
            "best_variant": best_k,
            **v_res[best_k],
            "variants": v_res,
        }

    return {"id": "H-52", "title": "Unsupervised pretraining (SimCSE-style dropout + DGI) -> MLP", "cases": out_cases}


# ---------------------------------------------------------------------------
# Older runnable backlog hypotheses (pure numpy + repo modules, zero new labels)
# ---------------------------------------------------------------------------
def _minmax(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (arr - lo) / (hi - lo) if hi > lo else np.zeros_like(arr)


def _spearman(xs: list[float], ys: list[float]) -> float:
    def _ranks(vals):
        order = np.argsort(vals)
        r = np.empty(len(vals), dtype=np.float64)
        i = 0
        while i < len(vals):
            j = i + 1
            while j < len(vals) and vals[order[j]] == vals[order[i]]:
                j += 1
            avg = 0.5 * (i + j - 1) + 1.0
            r[order[i:j]] = avg
            i = j
        return r
    rx, ry = _ranks(xs), _ranks(ys)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt((rx ** 2).sum() * (ry ** 2).sum()))
    return float((rx * ry).sum() / denom) if denom > 0 else 0.0


def run_h26(cfg: dict) -> dict:
    """H-26: Fusion weight w* shift (TF-IDF vs dense) between pure and gated, and across models."""
    out_cases = {}
    ws = [round(0.1 * i, 1) for i in range(11)]
    for tgt in ("a2179_screen", "de_jobs"):
        t0 = time.time()
        b = load_case_bundle(tgt, folds=cfg["folds"], repeats=cfg["repeats"], seed=cfg["seed"])
        y, gates, dense_map, folds_per_repeat = b["y"], b["gates"], b["dense_map"], b["folds_per_repeat"]
        sim = TfidfSim(b["tg"].positive, b["tg"].negative)
        tf_margin = np.array([sim.score(t)[0] - sim.score(t)[1] for t in b["texts"]], dtype=np.float64)

        per_model = {}
        for dk, pairs in sorted(dense_map.items()):
            dm = np.array([p - n for p, n in pairs], dtype=np.float64)
            best_pure = (-1.0, 0.0)
            best_gated = (-1.0, 0.0)
            for w in ws:
                s_comb = (1.0 - w) * _minmax(tf_margin, float(tf_margin.min()), float(tf_margin.max())) + \
                         w * _minmax(dm, float(dm.min()), float(dm.max()))
                r_pure = GNN.evaluate_score_baseline(y, s_comb, folds_per_repeat, gates=None)
                r_gate = GNN.evaluate_score_baseline(y, s_comb, folds_per_repeat, gates=gates)
                if r_pure["best_f1"]["f1"] > best_pure[0]:
                    best_pure = (r_pure["best_f1"]["f1"], w)
                if r_gate["best_f1"]["f1"] > best_gated[0]:
                    best_gated = (r_gate["best_f1"]["f1"], w)
            per_model[dk] = {
                "pure_w_star": best_pure[1],
                "pure_best_f1": best_pure[0],
                "gated_w_star": best_gated[1],
                "gated_best_f1": best_gated[0],
                "shift_gated_minus_pure": round(best_gated[1] - best_pure[1], 2),
            }
        pure_ws = [v["pure_w_star"] for v in per_model.values()]
        out_cases[tgt] = {
            "models_evaluated": len(per_model),
            "pure_w_range": [min(pure_ws), max(pure_ws)] if pure_ws else None,
            "pure_w_spread": round(max(pure_ws) - min(pure_ws), 2) if pure_ws else 0.0,
            "per_model": per_model,
            "elapsed_s": round(time.time() - t0, 2),
        }
    return {"id": "H-26", "title": "Fusion weight w* shift (pure vs gated, across 12 dense models)", "cases": out_cases}


def run_h28(cfg: dict) -> dict:
    """H-28: Spearman rank correlation between MTEB Retrieval scores and task P@R1 / PR-AUC / best-F1."""
    out_cases = {}
    for tgt in ("a2179_screen", "de_jobs"):
        t0 = time.time()
        b = load_case_bundle(tgt, folds=cfg["folds"], repeats=cfg["repeats"], seed=cfg["seed"])
        y, dense_map, folds_per_repeat = b["y"], b["dense_map"], b["folds_per_repeat"]
        rows_m = []
        for dk, pairs in sorted(dense_map.items()):
            if dk not in MTEB_RETRIEVAL_REF:
                continue
            dm = np.array([p - n for p, n in pairs], dtype=np.float64)
            res = GNN.evaluate_score_baseline(y, dm, folds_per_repeat, gates=None)
            t_r1 = GNN.tune_threshold(y, dm, min_recall=1.0)
            p_r1 = GNN.binary_metrics(y, (dm >= t_r1).astype(np.int64))["precision"]
            rows_m.append({
                "model": dk,
                "mteb_retrieval": MTEB_RETRIEVAL_REF[dk],
                "p_at_r1": p_r1,
                "pr_auc": res["pr_auc"],
                "best_f1": res["best_f1"]["f1"],
            })
        mteb_v = [r["mteb_retrieval"] for r in rows_m]
        out_cases[tgt] = {
            "models_compared": len(rows_m),
            "spearman_mteb_vs_p_at_r1": round(_spearman(mteb_v, [r["p_at_r1"] for r in rows_m]), 4),
            "spearman_mteb_vs_pr_auc": round(_spearman(mteb_v, [r["pr_auc"] for r in rows_m]), 4),
            "spearman_mteb_vs_best_f1": round(_spearman(mteb_v, [r["best_f1"] for r in rows_m]), 4),
            "per_model": rows_m,
            "elapsed_s": round(time.time() - t0, 2),
        }
    return {"id": "H-28", "title": "MTEB Retrieval rank correlation vs task P@R1 / PR-AUC / best-F1", "cases": out_cases}


def run_h36(cfg: dict) -> dict:
    """H-36: Embedder ensemble (min-max avg of 2-3 models) vs best single model in nested CV."""
    out_cases = {}
    for tgt in ("a2179_screen", "de_jobs"):
        t0 = time.time()
        b = load_case_bundle(tgt, folds=cfg["folds"], repeats=cfg["repeats"], seed=cfg["seed"])
        y, gates, dense_map, folds_per_repeat = b["y"], b["gates"], b["dense_map"], b["folds_per_repeat"]
        n = len(y)
        cand_models = [m for m in ("minilm", "e5-small", "e5-base", "e5-large", "bge-m3", "bge-base-en") if m in dense_map]
        margins = {m: np.array([p - n_ for p, n_ in dense_map[m]], dtype=np.float64) for m in cand_models}
        gate_arr = np.asarray(gates, dtype=bool)

        combos = []
        for i in range(len(cand_models)):
            for j in range(i + 1, len(cand_models)):
                combos.append((cand_models[i], cand_models[j]))
                for k in range(j + 1, len(cand_models)):
                    combos.append((cand_models[i], cand_models[j], cand_models[k]))

        ay, as_, ap1, aph = [], [], [], []
        rf1, rauc, rprauc = [], [], []
        single_rf1 = []
        chosen_combos = Counter()

        for folds in folds_per_repeat:
            ry, rs, rp, s_rp = [], [], [], []
            for te in folds:
                te_set = set(te)
                tr = [i for i in range(n) if i not in te_set]
                norm_m = {}
                for m, arr in margins.items():
                    lo, hi = float(arr[tr].min()), float(arr[tr].max())
                    s = _minmax(arr, lo, hi)
                    norm_m[m] = np.where(gate_arr, s, -1.0)

                best_s_name, best_s_f1, best_s_t = None, -1.0, 0.0
                for m, s in norm_m.items():
                    t_m = GNN.tune_threshold(y[tr], s[tr], min_recall=None)
                    f1_m = GNN.binary_metrics(y[tr], (s[tr] >= t_m).astype(np.int64))["f1"]
                    if f1_m > best_s_f1:
                        best_s_name, best_s_f1, best_s_t = m, f1_m, t_m
                s_rp.extend((norm_m[best_s_name][te] >= best_s_t).astype(np.int64).tolist())

                best_c, best_c_f1, best_c_t, best_c_thr, best_c_scores = None, -1.0, 0.0, 0.0, None
                for c in combos:
                    ens = sum(norm_m[m] for m in c) / len(c)
                    t_c = GNN.tune_threshold(y[tr], ens[tr], min_recall=None)
                    f1_c = GNN.binary_metrics(y[tr], (ens[tr] >= t_c).astype(np.int64))["f1"]
                    if f1_c > best_c_f1:
                        best_c, best_c_f1, best_c_t = c, f1_c, t_c
                        best_c_thr = GNN.tune_threshold(y[tr], ens[tr], min_recall=0.95)
                        best_c_scores = ens
                chosen_combos["+".join(best_c)] += 1
                p_f1 = (best_c_scores[te] >= best_c_t).astype(np.int64)
                p_hr = (best_c_scores[te] >= best_c_thr).astype(np.int64)
                ry.extend(y[te].tolist())
                rs.extend(best_c_scores[te].tolist())
                rp.extend(p_f1.tolist())
                ay.extend(y[te].tolist())
                as_.extend(best_c_scores[te].tolist())
                ap1.extend(p_f1.tolist())
                aph.extend(p_hr.tolist())

            rf1.append(GNN.binary_metrics(np.array(ry), np.array(rp))["f1"])
            single_rf1.append(GNN.binary_metrics(np.array(ry), np.array(s_rp))["f1"])
            rauc.append(GNN.roc_auc_score(np.array(ry), np.array(rs)))
            rprauc.append(GNN.pr_auc_score(np.array(ry), np.array(rs)))

        summary = _summarize_pooled(ay, as_, ap1, aph, rf1, rauc, rprauc, tgt, time.time() - t0)
        summary["nested_single_repeat_f1_mean"] = round(st.mean(single_rf1), 4)
        summary["delta_vs_nested_single"] = round(summary["repeat_f1_mean"] - summary["nested_single_repeat_f1_mean"], 4)
        summary["top_chosen_combos"] = chosen_combos.most_common(3)
        out_cases[tgt] = summary

    return {"id": "H-36", "title": "Nested-CV embedder ensemble (min-max avg of 2-3 models) vs best single", "cases": out_cases}


def _fit_platt(scores: np.ndarray, y: np.ndarray, steps: int = 300, lr: float = 0.2) -> tuple[float, float]:
    """1D logistic calibration (Platt scaling) in pure numpy."""
    a, b = 1.0, 0.0
    s = scores.astype(np.float64)
    yf = y.astype(np.float64)
    for _ in range(steps):
        z = np.clip(a * s + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = p - yf
        ga = float(np.mean(err * s)) + 1e-4 * a
        gb = float(np.mean(err))
        a -= lr * ga
        b -= lr * gb
    return a, b


def run_h21(cfg: dict) -> dict:
    """H-21: Platt calibration vs raw threshold shift across dataset growth (99 -> 430)."""
    t0 = time.time()
    tg = load_target(DEFAULT_TARGET)
    sim = TfidfSim(tg.positive, tg.negative)
    base_p = ROOT / "tests" / "fixtures" / "labeled_base.jsonl"
    full_p = _resolve_dataset_path(DEFAULT_TARGET)

    sets = {}
    for name, p in (("base_99", base_p), ("full_430", full_p)):
        rows = [r for r in GNN.load_rows(p) if r.get("label") in (0, 1)]
        y = np.array([int(r["label"]) for r in rows], dtype=np.int64)
        s = np.array([sim.score(f"{r.get('title', '')} {r.get('snippet', '')}")[0] -
                      sim.score(f"{r.get('title', '')} {r.get('snippet', '')}")[1] for r in rows], dtype=np.float64)
        sets[name] = (y, s)

    y99, s99 = sets["base_99"]
    y430, s430 = sets["full_430"]
    t_raw_99 = GNN.tune_threshold(y99, s99, min_recall=0.95)
    t_raw_430 = GNN.tune_threshold(y430, s430, min_recall=0.95)

    a99, b99 = _fit_platt(s99, y99)
    a430, b430 = _fit_platt(s430, y430)
    p99 = 1.0 / (1.0 + np.exp(-np.clip(a99 * s99 + b99, -30.0, 30.0)))
    p430 = 1.0 / (1.0 + np.exp(-np.clip(a430 * s430 + b430, -30.0, 30.0)))
    t_cal_99 = GNN.tune_threshold(y99, p99, min_recall=0.95)
    t_cal_430 = GNN.tune_threshold(y430, p430, min_recall=0.95)

    p430_with_99 = 1.0 / (1.0 + np.exp(-np.clip(a99 * s430 + b99, -30.0, 30.0)))
    raw_transfer = GNN.binary_metrics(y430, (s430 >= t_raw_99).astype(np.int64))
    cal_transfer = GNN.binary_metrics(y430, (p430_with_99 >= t_cal_99).astype(np.int64))

    res = {
        "raw_threshold_99": round(t_raw_99, 4),
        "raw_threshold_430": round(t_raw_430, 4),
        "raw_shift_abs": round(abs(t_raw_430 - t_raw_99), 4),
        "cal_threshold_99": round(t_cal_99, 4),
        "cal_threshold_430": round(t_cal_430, 4),
        "cal_shift_abs": round(abs(t_cal_430 - t_cal_99), 4),
        "transfer_99_to_430_raw": raw_transfer,
        "transfer_99_to_430_cal": cal_transfer,
        "elapsed_s": round(time.time() - t0, 2),
    }
    return {"id": "H-21", "title": "Platt calibration threshold stability across 99 -> 430 growth", "cases": {"a2179_screen": res}}


def run_h29(cfg: dict) -> dict:
    """H-29: Continuous Active Learning (relevance feedback) vs random ordering to reach 95% recall."""
    out_cases = {}
    for tgt in ("a2179_screen", "de_jobs"):
        t0 = time.time()
        b = load_case_bundle(tgt, folds=cfg["folds"], repeats=1, seed=cfg["seed"])
        y = b["y"]
        n = len(y)
        n_pos = int(y.sum())
        target_pos = math.ceil(0.95 * n_pos)
        x = b["tfidf_svd"].astype(np.float64)
        xb = np.concatenate([x, np.ones((n, 1), dtype=np.float64)], axis=1)
        d = xb.shape[1]

        al_fracs, rnd_fracs = [], []
        for s_idx in range(10):
            rng = random.Random(cfg["seed"] + 2900 + s_idx)
            order = list(range(n))
            rng.shuffle(order)
            found = 0
            for step, idx in enumerate(order, 1):
                found += int(y[idx])
                if found >= target_pos:
                    rnd_fracs.append(step / n)
                    break

            pos_all = [i for i in range(n) if y[i] == 1]
            neg_all = [i for i in range(n) if y[i] == 0]
            labeled = [rng.choice(pos_all)] + rng.sample(neg_all, min(4, len(neg_all)))
            unlabeled = [i for i in range(n) if i not in set(labeled)]
            found = sum(int(y[i]) for i in labeled)
            batch = 5
            while unlabeled and found < target_pos:
                xl = xb[labeled]
                yl = y[labeled].astype(np.float64)
                w = np.linalg.solve(xl.T @ xl + 1.0 * np.eye(d), xl.T @ yl)
                scores = xb[unlabeled] @ w
                pick_local = np.argsort(-scores)[:batch]
                picked = [unlabeled[j] for j in pick_local]
                picked_set = set(picked)
                labeled.extend(picked)
                unlabeled = [i for i in unlabeled if i not in picked_set]
                found += sum(int(y[i]) for i in picked)
                if found >= target_pos:
                    break
            al_fracs.append(len(labeled) / n)

        out_cases[tgt] = {
            "n_rows": n,
            "n_positives": n_pos,
            "al_frac_to_r95_mean": round(st.mean(al_fracs), 4),
            "al_frac_to_r95_sd": round(st.stdev(al_fracs), 4),
            "random_frac_to_r95_mean": round(st.mean(rnd_fracs), 4),
            "savings_vs_random_pp": round((st.mean(rnd_fracs) - st.mean(al_fracs)) * 100.0, 2),
            "elapsed_s": round(time.time() - t0, 2),
        }
    return {"id": "H-29", "title": "Continuous Active Learning vs random ordering to 95% recall", "cases": out_cases}


def _normalize_no_cyr(text: str) -> str:
    """Lowercase + strip diacritics/punct WITHOUT Cyrillic-to-Latin transliteration (H-10 ablation)."""
    if not text:
        return ""
    t = unicodedata.normalize("NFKD", str(text).lower())
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    t = re.sub(r"[\u2010-\u2015\u2212_|/\\,;:!?()\[\]{}\"'«»„“”‘’\x60*+=<>~]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def run_h10(cfg: dict) -> dict:
    """H-10: Script normalization (Cyrillic->Latin) ablation on TF-IDF recall for sr_cyr + ru."""
    t0 = time.time()
    tg = load_target(DEFAULT_TARGET)
    rows = GNN.load_rows(_resolve_dataset_path(DEFAULT_TARGET))
    y = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    texts = [f"{r.get('title', '')} {r.get('snippet', '')}".strip() for r in rows]
    cyr_mask = np.array([r.get("lang") in ("sr_cyr", "ru") for r in rows], dtype=bool)

    def _tfidf_scores(norm_fn) -> np.ndarray:
        pos_docs = [Counter(char_ngrams(norm_fn(t))) for t in tg.positive]
        neg_docs = [Counter(char_ngrams(norm_fn(t))) for t in tg.negative]
        all_p = pos_docs + neg_docs
        df = Counter()
        for d in all_p:
            df.update(d.keys())
        n_p = len(all_p)
        idf = {g: math.log((1 + n_p) / (1 + c)) + 1.0 for g, c in df.items()}

        def _vec(d):
            v = {g: (1.0 + math.log(c)) * idf[g] for g, c in d.items() if g in idf}
            nm = math.sqrt(sum(val * val for val in v.values())) or 1.0
            return {g: val / nm for g, val in v.items()}

        pv = [_vec(d) for d in pos_docs]
        nv = [_vec(d) for d in neg_docs]
        out = []
        for t in texts:
            qv = _vec(Counter(char_ngrams(norm_fn(t))))
            pmax = max((sum(qv.get(g, 0.0) * v for g, v in d.items()) for d in pv), default=0.0)
            nmax = max((sum(qv.get(g, 0.0) * v for g, v in d.items()) for d in nv), default=0.0)
            out.append(pmax - nmax)
        return np.array(out, dtype=np.float64)

    s_on = _tfidf_scores(normalize)
    s_off = _tfidf_scores(_normalize_no_cyr)
    t_on = GNN.tune_threshold(y, s_on, min_recall=None)
    t_off = GNN.tune_threshold(y, s_off, min_recall=None)
    m_on_all = GNN.binary_metrics(y, (s_on >= t_on).astype(np.int64))
    m_off_all = GNN.binary_metrics(y, (s_off >= t_off).astype(np.int64))
    m_on_cyr = GNN.binary_metrics(y[cyr_mask], (s_on[cyr_mask] >= t_on).astype(np.int64))
    m_off_cyr = GNN.binary_metrics(y[cyr_mask], (s_off[cyr_mask] >= t_off).astype(np.int64))

    return {
        "id": "H-10",
        "title": "Script normalization (Cyrillic->Latin) ablation on TF-IDF",
        "cases": {
            "a2179_screen": {
                "cyr_rows": int(cyr_mask.sum()),
                "cyr_positives": int(y[cyr_mask].sum()),
                "all_norm_on": m_on_all,
                "all_norm_off": m_off_all,
                "cyr_norm_on": m_on_cyr,
                "cyr_norm_off": m_off_cyr,
                "cyr_recall_delta": round(m_on_cyr["recall"] - m_off_cyr["recall"], 4),
                "elapsed_s": round(time.time() - t0, 2),
            }
        },
    }


REGISTRY = {
    "H-47": run_h47,
    "H-48": run_h48,
    "H-49": run_h49,
    "H-50": run_h50,
    "H-51": run_h51,
    "H-52": run_h52,
    "H-26": run_h26,
    "H-28": run_h28,
    "H-36": run_h36,
    "H-21": run_h21,
    "H-29": run_h29,
    "H-10": run_h10,
}


def run_single(hid: str, cfg: dict, registry: dict | None = None) -> dict:
    reg = registry if registry is not None else REGISTRY
    t0 = time.time()
    if hid not in reg:
        return {"id": hid, "status": "skipped", "elapsed_s": 0.0, "error": f"unknown hypothesis {hid}"}
    try:
        payload = reg[hid](cfg)
        return {
            "id": hid,
            "status": "ok",
            "elapsed_s": round(time.time() - t0, 2),
            "title": payload.get("title", ""),
            "cases": payload.get("cases", {}),
        }
    except Exception as exc:
        return {
            "id": hid,
            "status": "failed",
            "elapsed_s": round(time.time() - t0, 2),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback_tail": traceback.format_exc()[-1200:],
        }


def run_single_subprocess(hid: str, out_dir: Path, cfg: dict, timeout_s: int) -> dict:
    t0 = time.time()
    item_path = out_dir / f"{hid}.json"
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--run-one", hid,
        "--out", str(out_dir),
        "--device", str(cfg["device"]),
        "--folds", str(cfg["folds"]),
        "--repeats", str(cfg["repeats"]),
        "--epochs", str(cfg["epochs"]),
        "--hidden", str(cfg["hidden"]),
        "--seed", str(cfg["seed"]),
    ]
    try:
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        rec = {
            "id": hid,
            "status": "failed",
            "elapsed_s": round(time.time() - t0, 2),
            "error": f"TimeoutExpired after {timeout_s}s",
        }
        item_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        return rec

    if item_path.is_file():
        try:
            return json.loads(item_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass

    err_tail = (p.stderr or p.stdout or "").strip()[-800:]
    rec = {
        "id": hid,
        "status": "failed",
        "elapsed_s": round(time.time() - t0, 2),
        "error": f"subprocess exit={p.returncode}: {err_tail or 'no output'}",
    }
    item_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    return rec


def format_summary_md(summary: dict) -> str:
    lines = [
        "# Sequential Hypothesis Queue Results",
        "",
        f"- Generated UTC: {summary['generated_utc']}",
        f"- Protocol: {summary['protocol']['folds']}-fold grouped CV x {summary['protocol']['repeats']} repeats, "
        f"epochs={summary['protocol']['epochs']}, device={summary['protocol']['device']}",
        f"- Totals: {summary['counts']['ok']} ok, {summary['counts']['failed']} failed, "
        f"{summary['counts']['skipped']} skipped (of {summary['counts']['total']})",
        f"- Queue wall time: {summary.get('total_elapsed_s', 0.0):.1f} s"
        + (f" of {summary['protocol']['total_budget_s']} s budget" if summary['protocol'].get('total_budget_s') else ""),
        "- Reference EXP-031 baselines: A2179 mlp_baseline 0.8366 / pyg_sage 0.8571; "
        "de_jobs mlp_baseline 0.8808 / pyg_sage 0.8668",
        "",
        "| ID | Status | Time (s) | Timeout (s) | A2179 summary | de_jobs summary | Note / Error |",
        "|---|---|---:|---:|---|---|---|",
    ]
    for r in summary["results"]:
        hid = r["id"]
        st_str = r["status"]
        el = r.get("elapsed_s", 0.0)
        cases = r.get("cases") or {}

        def _fmt_case(c: dict | None) -> str:
            if not c:
                return "-"
            if "best_f1" in c and isinstance(c["best_f1"], (int, float)):
                dm = c.get("delta_vs_mlp_baseline")
                dg = c.get("delta_vs_best_graph")
                dms = f"{dm:+.4f}" if isinstance(dm, (int, float)) else "?"
                dgs = f"{dg:+.4f}" if isinstance(dg, (int, float)) else "?"
                return f"F1 {c['best_f1']:.4f} (PR {c.get('pr_auc', 0):.4f}, dMLP {dms}, dG {dgs})"
            if "spearman_mteb_vs_p_at_r1" in c:
                return f"rho(P@R1)={c['spearman_mteb_vs_p_at_r1']:.3f}, rho(PR)={c['spearman_mteb_vs_pr_auc']:.3f}"
            if "pure_w_spread" in c:
                return f"pure w* in {c['pure_w_range']} (spread {c['pure_w_spread']})"
            if "al_frac_to_r95_mean" in c:
                return f"AL {c['al_frac_to_r95_mean']:.2%} vs rnd {c['random_frac_to_r95_mean']:.2%}"
            if "cal_shift_abs" in c:
                return f"raw shift {c['raw_shift_abs']:.4f} vs cal {c['cal_shift_abs']:.4f}"
            if "cyr_recall_delta" in c:
                return f"cyr dR={c['cyr_recall_delta']:+.4f} (n={c['cyr_rows']})"
            return "ok"

        note = r.get("error", "") or r.get("title", "")
        note = note.replace("\n", " ").replace("|", "/")[:140]
        lines.append(
            f"| {hid} | {st_str} | {el:.1f} | {r.get('timeout_s', '-')} | {_fmt_case(cases.get('a2179_screen'))} | "
            f"{_fmt_case(cases.get('de_jobs'))} | {note} |"
        )
    return "\n".join(lines) + "\n"


def run_queue(
    hyp_ids: list[str],
    out_dir: Path,
    cfg: dict,
    per_hyp_timeout: int = 600,
    in_process: bool = False,
    registry: dict | None = None,
    per_hyp_timeouts: dict | None = None,
    total_budget_s: int = 0,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    timeouts = dict(PER_HYP_TIMEOUT_S if per_hyp_timeouts is None else per_hyp_timeouts)
    q0 = time.time()
    results = []
    for hid in hyp_ids:
        hyp_timeout = int(timeouts.get(hid, per_hyp_timeout))
        if total_budget_s and total_budget_s > 0:
            left = total_budget_s - (time.time() - q0)
            if left < MIN_START_BUDGET_S:
                rec = {
                    "id": hid,
                    "status": "skipped",
                    "elapsed_s": 0.0,
                    "timeout_s": hyp_timeout,
                    "error": f"queue budget exhausted ({total_budget_s}s total, {max(left, 0):.0f}s left), not started",
                }
                (out_dir / f"{hid}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
                results.append(rec)
                print(f"[queue] skipped {hid}: {rec['error']}", flush=True)
                continue
            hyp_timeout = max(1, min(hyp_timeout, int(left)))
        print(f"[queue] starting {hid} (timeout {hyp_timeout}s) ...", flush=True)
        if in_process:
            rec = run_single(hid, cfg, registry=registry)
            rec["timeout_s"] = hyp_timeout
            (out_dir / f"{hid}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        else:
            rec = run_single_subprocess(hid, out_dir, cfg, timeout_s=hyp_timeout)
            rec["timeout_s"] = hyp_timeout
        results.append(rec)
        print(f"[queue] finished {hid}: status={rec['status']} ({rec.get('elapsed_s', 0)}s)"
              + (f" error={rec.get('error')}" if rec["status"] != "ok" else ""), flush=True)

    counts = {
        "total": len(results),
        "ok": sum(1 for r in results if r["status"] == "ok"),
        "failed": sum(1 for r in results if r["status"] == "failed"),
        "skipped": sum(1 for r in results if r["status"] == "skipped"),
    }
    summary = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol": {
            "folds": cfg["folds"],
            "repeats": cfg["repeats"],
            "epochs": cfg["epochs"],
            "hidden": cfg["hidden"],
            "seed": cfg["seed"],
            "device": cfg["device"],
            "per_hyp_timeout_s": per_hyp_timeout,
            "per_hyp_timeout_overrides_s": timeouts,
            "total_budget_s": total_budget_s,
            "sequential": True,
            "fault_tolerant": True,
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "baselines_exp031": EXP031_BASELINES,
        "skipped_non_runnable": SKIPPED_NON_RUNNABLE,
        "counts": counts,
        "total_elapsed_s": round(time.time() - q0, 2),
        "results": results,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md = format_summary_md(summary)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Sequential fault-tolerant hypothesis queue runner")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default="", help="Comma-separated hypothesis IDs (default: full runnable queue)")
    ap.add_argument("--run-one", default="", help="Internal: execute exactly one hypothesis and write <id>.json")
    ap.add_argument("--per-hyp-timeout", type=int, default=600,
                    help="Default per-hypothesis timeout; H-47..H-52 use PER_HYP_TIMEOUT_S (2400 s)")
    ap.add_argument("--total-budget", type=int, default=0,
                    help="Total queue wall-clock budget in seconds (0 = unlimited); keeps the job under its cap")
    ap.add_argument("--in-process", action="store_true")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu", choices=("cpu", "auto", "mps", "cuda"))
    args = ap.parse_args(argv)

    cfg = {
        "folds": args.folds,
        "repeats": args.repeats,
        "epochs": args.epochs,
        "hidden": args.hidden,
        "seed": args.seed,
        "device": args.device,
    }

    if args.run_one:
        args.out.mkdir(parents=True, exist_ok=True)
        rec = run_single(args.run_one.strip(), cfg)
        (args.out / f"{rec['id']}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        return 0 if rec["status"] == "ok" else 1

    hyp_ids = [h.strip() for h in args.only.split(",") if h.strip()] if args.only else list(DEFAULT_QUEUE)
    run_queue(hyp_ids, args.out, cfg, per_hyp_timeout=args.per_hyp_timeout, in_process=args.in_process,
              total_budget_s=args.total_budget)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
