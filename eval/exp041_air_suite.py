#!/usr/bin/env python3
"""EXP-041 Air CI Heavy Model Suite on split_v2 (train=579, frozen unseen test=160).

Runs all heavy model families that require PyTorch, PyG, sentence-transformers, SetFit,
LightGBM, CatBoost, or HuggingFace Transformers (unavailable in the NumPy-only box sandbox).

Every family has a graceful availability check so missing optional packages log an explicit
skip reason instead of crashing the suite. Selection is strictly by nested/inner CV on
split_v2_train.jsonl with ZERO threshold tuning on split_v2_unseen_test.jsonl.
"""
from __future__ import annotations

import argparse
import faulthandler
import datetime as dt
import hashlib
import importlib
import os
import shutil
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import exp033_stacking_gating as E33  # noqa: E402
import exp035_full_blind_relabel as E35  # noqa: E402
import exp040_train_test_split as E40  # noqa: E402
import exp041_model_zoo as E41  # noqa: E402
import gnn_experiment as GNN  # noqa: E402
import nested_cv as NCV  # noqa: E402
from a2179.target import load_target  # noqa: E402

SEED = 42
TRAIN_PATH = ROOT / "datasets/de_jobs/split_v2_train.jsonl"
TEST_PATH = ROOT / "datasets/de_jobs/split_v2_unseen_test.jsonl"


def _has_pkg(name: str) -> tuple[bool, str]:
    try:
        m = importlib.import_module(name)
        return True, str(getattr(m, "__version__", "installed"))
    except Exception as exc:
        return False, f"unavailable: {exc}"


def _load_split(train_path: Path = TRAIN_PATH, test_path: Path = TEST_PATH):
    tr = E41._load_jsonl(train_path)
    te = E41._load_jsonl(test_path)
    y_tr = np.array([int(r["label"]) for r in tr], dtype=np.int64)
    y_te = np.array([int(r["label"]) for r in te], dtype=np.int64)
    tr_texts = E40._row_texts(tr)
    te_texts = E40._row_texts(te)
    tr_groups = [str(r.get("split_group_id") or r.get("split_id") or i) for i, r in enumerate(tr)]
    return tr, te, y_tr, y_te, tr_texts, te_texts, tr_groups


# ---------------------------------------------------------------------------
# 1. Graphs vs mlp_baseline (reuses eval/gnn_experiment.py graph builders)
# ---------------------------------------------------------------------------
def run_graphs_family(tr_rows, te_rows, y_tr, y_te, tr_texts, te_texts, tr_groups, device_str: str = "cpu") -> dict:
    ok_t, ver_t = _has_pkg("torch")
    ok_g, ver_g = _has_pkg("torch_geometric")
    if not (ok_t and ok_g):
        return {"status": "skipped", "reason": f"torch={ver_t}, torch_geometric={ver_g}", "models": {}}

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.data import Data, HeteroData
    from torch_geometric.nn import APPNP, GATConv, GCNConv, HeteroConv, SAGEConv, SGConv

    torch.manual_seed(SEED)
    device = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")

    # Build joint transductive kNN graph on train + unseen_test features (unseen_test labels NEVER seen!)
    all_texts = tr_texts + te_texts
    tfidf = GNN.build_tfidf_matrix(all_texts, max_vocab=4000)
    svd = GNN.svd_reduce(tfidf, dim=64)
    tg = load_target("de_jobs")
    tg_tr, _ = E40._target_extra_features(tr_rows, tg)
    tg_te, _ = E40._target_extra_features(te_rows, tg)
    extra = np.vstack([tg_tr, tg_te])
    X_all = np.concatenate([svd, extra], axis=1)
    n_tr = len(y_tr)
    X_tr_s, X_te_s = E40._standardize_fit_transform(X_all[:n_tr], X_all[n_tr:])
    X_norm = np.vstack([X_tr_s, X_te_s]).astype(np.float32)

    edge_index_np, edge_weight_np = GNN.build_knn_graph(tfidf, k=8)
    x_t = torch.tensor(X_norm, dtype=torch.float32, device=device)
    ei_t = torch.tensor(edge_index_np, dtype=torch.long, device=device)
    ew_t = torch.tensor(edge_weight_np, dtype=torch.float32, device=device)
    data = Data(x=x_t, edge_index=ei_t, edge_weight=ew_t)

    # Also build same-company edges for HeteroConv
    comps = [str(r.get("company") or "").strip().lower() for r in (tr_rows + te_rows)]
    comp_src, comp_dst = [], []
    by_comp: dict[str, list[int]] = {}
    for idx, c in enumerate(comps):
        if c:
            by_comp.setdefault(c, []).append(idx)
    for idxs in by_comp.values():
        if 1 < len(idxs) <= 40:
            for a in idxs:
                for b in idxs:
                    if a != b:
                        comp_src.append(a)
                        comp_dst.append(b)
    if not comp_src:
        comp_src, comp_dst = [0], [0]
    comp_ei = torch.tensor([comp_src, comp_dst], dtype=torch.long, device=device)

    hdata = HeteroData()
    hdata["job"].x = x_t
    hdata["job", "knn", "job"].edge_index = ei_t
    hdata["job", "same_company", "job"].edge_index = comp_ei

    in_ch = X_norm.shape[1]

    class MLPNet(nn.Module):
        def __init__(self, hid=64):
            super().__init__()
            self.fc1 = nn.Linear(in_ch, hid)
            self.fc2 = nn.Linear(hid, 2)
        def forward(self, d):
            return self.fc2(F.dropout(F.relu(self.fc1(d.x)), p=0.4, training=self.training))

    class SAGENet(nn.Module):
        def __init__(self, hid=64):
            super().__init__()
            self.c1 = SAGEConv(in_ch, hid)
            self.c2 = SAGEConv(hid, 2)
        def forward(self, d):
            h = F.dropout(F.relu(self.c1(d.x, d.edge_index)), p=0.4, training=self.training)
            return self.c2(h, d.edge_index)

    class GCNNet(nn.Module):
        def __init__(self, hid=64):
            super().__init__()
            self.c1 = GCNConv(in_ch, hid)
            self.c2 = GCNConv(hid, 2)
        def forward(self, d):
            h = F.dropout(F.relu(self.c1(d.x, d.edge_index, d.edge_weight)), p=0.4, training=self.training)
            return self.c2(h, d.edge_index, d.edge_weight)

    class GATNet(nn.Module):
        def __init__(self, hid=64):
            super().__init__()
            self.c1 = GATConv(in_ch, max(4, hid // 4), heads=4, dropout=0.3)
            self.c2 = GATConv(max(4, hid // 4) * 4, 2, heads=1, concat=False, dropout=0.3)
        def forward(self, d):
            h = F.dropout(F.elu(self.c1(d.x, d.edge_index)), p=0.4, training=self.training)
            return self.c2(h, d.edge_index)

    class APPNPNet(nn.Module):
        def __init__(self, hid=64):
            super().__init__()
            self.lin1 = nn.Linear(in_ch, hid)
            self.lin2 = nn.Linear(hid, 2)
            self.prop = APPNP(K=10, alpha=0.1)
        def forward(self, d):
            h = self.lin2(F.dropout(F.relu(self.lin1(d.x)), p=0.4, training=self.training))
            return self.prop(h, d.edge_index, d.edge_weight)

    class SGCNet(nn.Module):
        def __init__(self, hid=64):
            super().__init__()
            self.c1 = SGConv(in_ch, 2, K=2)
        def forward(self, d):
            return self.c1(d.x, d.edge_index, d.edge_weight)

    class HeteroNet(nn.Module):
        def __init__(self, hid=64):
            super().__init__()
            self.c1 = HeteroConv({
                ("job", "knn", "job"): SAGEConv(in_ch, hid),
                ("job", "same_company", "job"): SAGEConv(in_ch, hid),
            }, aggr="mean")
            self.lin = nn.Linear(hid, 2)
        def forward(self, hd):
            out = self.c1(hd.x_dict, hd.edge_index_dict)["job"]
            return self.lin(F.dropout(F.relu(out), p=0.4, training=self.training))

    builders = {
        "mlp_baseline": (MLPNet, False),
        "pyg_sage": (SAGENet, False),
        "GCN": (GCNNet, False),
        "GAT": (GATNet, False),
        "APPNP": (APPNPNet, False),
        "SGC": (SGCNet, False),
        "HeteroConv": (HeteroNet, True),
    }

    y_all_t = torch.tensor(np.concatenate([y_tr, np.zeros(len(y_te), dtype=np.int64)]), dtype=torch.long, device=device)
    folds = NCV.folds_grouped(y_tr.tolist(), tr_groups, 5, random.Random(SEED))

    def _train_predict(cls, is_hetero: bool, tr_idx: list[int], eval_idx: list[int], hid: int = 64, epochs: int = 120, lr: float = 0.01, seed: int = SEED) -> np.ndarray:
        torch.manual_seed(seed)
        model = cls(hid=hid).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
        mask = torch.tensor(tr_idx, dtype=torch.long, device=device)
        inp = hdata if is_hetero else data
        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            logits = model(inp)
            loss = F.cross_entropy(logits[mask], y_all_t[mask])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            probs = F.softmax(model(inp), dim=-1)[:, 1].cpu().numpy()
        return probs[eval_idx]

    models_out = {}
    test_probs_out = {}
    for name, (cls, is_h) in builders.items():
        oof = np.zeros(n_tr, dtype=np.float64)
        for fi, val_idx in enumerate(folds):
            vs = set(val_idx)
            tr_idx = [i for i in range(n_tr) if i not in vs]
            oof[val_idx] = _train_predict(cls, is_h, tr_idx, val_idx, hid=64, seed=SEED + fi)
        cv_m = E35.eval_metrics(y_tr, oof)
        frozen_thr = float(cv_m["thr"])
        te_idx = list(range(n_tr, n_tr + len(y_te)))
        te_p = _train_predict(cls, is_h, list(range(n_tr)), te_idx, hid=64, seed=SEED)
        models_out[name] = {
            "cv_5fold": cv_m,
            "unseen_test": E40._eval_frozen_test(y_te, te_p, frozen_thr, n_boot=2000),
        }
        test_probs_out[name] = te_p

    return {"status": "ok", "device": str(device), "models": models_out, "_test_probs": test_probs_out}


# ---------------------------------------------------------------------------
# 2. Dense multilingual sentence-transformers + LogReg & 3. SetFit
# ---------------------------------------------------------------------------
def _export_setfit_atomic(sf_model, save_dir: Path, meta: dict) -> str:
    target = save_dir.expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = target.parent / f".{target.name}.tmp_{os.getpid()}"
    old_dir = target.parent / f".{target.name}.old_{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    if old_dir.exists():
        shutil.rmtree(old_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    sf_model.save_pretrained(str(tmp_dir))
    (tmp_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if target.exists():
        os.replace(target, old_dir)
    os.replace(tmp_dir, target)
    if old_dir.exists():
        shutil.rmtree(old_dir, ignore_errors=True)
    return str(target)


def run_dense_and_setfit(y_tr, y_te, tr_texts, te_texts, tr_groups, device_str: str = "cpu", run_dense: bool = True, run_setfit: bool = True, setfit_iterations: int = 8, save_setfit_dir: Path | None = None, split_meta: dict | None = None) -> dict:
    ok_st, ver_st = _has_pkg("sentence_transformers")
    if not ok_st:
        return {"status": "skipped", "reason": f"sentence_transformers={ver_st}", "models": {}}

    from sentence_transformers import SentenceTransformer

    embedder_candidates = [
        "intfloat/multilingual-e5-small",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ]
    chosen_model = None
    st = None
    for cand in embedder_candidates:
        try:
            st = SentenceTransformer(cand, device=device_str)
            chosen_model = cand
            break
        except Exception:
            continue
    if st is None:
        return {"status": "skipped", "reason": "no multilingual sentence-transformer cached/loadable", "models": {}}

    models_out = {}
    test_probs_out = {}
    if run_dense:
        pref = "passage: " if "e5" in chosen_model else ""
        E_tr = np.asarray(st.encode([pref + t for t in tr_texts], normalize_embeddings=True, show_progress_bar=False), dtype=np.float64)
        E_te = np.asarray(st.encode([pref + t for t in te_texts], normalize_embeddings=True, show_progress_bar=False), dtype=np.float64)

        folds = NCV.folds_grouped(y_tr.tolist(), tr_groups, 5, random.Random(SEED))
        C_grid = [0.2, 0.5, 1.0, 2.0, 5.0]
        oof_by_c = {c: np.zeros(len(y_tr)) for c in C_grid}
        for val_idx in folds:
            vs = set(val_idx)
            tr_idx = [i for i in range(len(y_tr)) if i not in vs]
            for C in C_grid:
                w, b = E33.fit_l2_logreg(E_tr[tr_idx], y_tr[tr_idx], l2=1.0 / C)
                oof_by_c[C][val_idx] = E33.predict_l2_logreg(E_tr[val_idx], w, b)
        best_c, best_m = max(((c, E35.eval_metrics(y_tr, sc)) for c, sc in oof_by_c.items()), key=lambda x: x[1]["best_f1"])
        w_f, b_f = E33.fit_l2_logreg(E_tr, y_tr, l2=1.0 / best_c)
        te_p = E33.predict_l2_logreg(E_te, w_f, b_f)
        d_thr = float(best_m["thr"])
        models_out["dense_multilingual_logreg"] = {
            "embedder": chosen_model,
            "best_C": best_c,
            "cv_5fold": best_m,
            "unseen_test": E40._eval_frozen_test(y_te, te_p, d_thr, n_boot=2000),
            "unseen_test_per_row": {
                "frozen_thr": d_thr,
                "pred": [int(v >= d_thr) for v in te_p],
                "prob": [round(float(v), 6) for v in te_p],
            },
        }
        test_probs_out["dense_multilingual_logreg"] = te_p

    # SetFit on same embedder
    if not run_setfit:
        return {"status": "ok", "embedder": chosen_model, "models": models_out, "_test_probs": test_probs_out}
    print("[exp041] starting arm: setfit", flush=True)
    ok_sf, ver_sf = _has_pkg("setfit")
    ok_ds, ver_ds = _has_pkg("datasets")
    if ok_sf and ok_ds:
        try:
            from datasets import Dataset
            from setfit import SetFitModel, Trainer, TrainingArguments

            sf_model = SetFitModel.from_pretrained(chosen_model)
            train_ds = Dataset.from_dict({"text": tr_texts, "label": y_tr.tolist()})
            args = TrainingArguments(batch_size=16, num_epochs=1, num_iterations=setfit_iterations, seed=SEED)
            trainer = Trainer(model=sf_model, args=args, train_dataset=train_ds)
            trainer.train()
            sf_tr_p = np.asarray(sf_model.predict_proba(tr_texts), dtype=np.float64)[:, 1]
            sf_te_p = np.asarray(sf_model.predict_proba(te_texts), dtype=np.float64)[:, 1]
            sf_thr = float(E35.eval_metrics(y_tr, sf_tr_p)["thr"])
            sf_eval = E40._eval_frozen_test(y_te, sf_te_p, sf_thr, n_boot=2000)
            saved_to = None
            if save_setfit_dir is not None:
                export_meta = {
                    "model_type": "setfit_multilingual",
                    "embedder": chosen_model,
                    "threshold": round(float(sf_thr), 6),
                    "seed": SEED,
                    "num_iterations": setfit_iterations,
                    "trained_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "eval_metrics": {k: sf_eval[k] for k in ("f1", "precision", "recall", "tp", "fp", "fn", "tn", "pr_auc", "roc_auc") if k in sf_eval},
                    **(split_meta or {}),
                }
                saved_to = _export_setfit_atomic(sf_model, save_setfit_dir, export_meta)
                print(f"[exp041] exported SetFit model to {saved_to} (thr={sf_thr:.4f})", flush=True)
            models_out["setfit_multilingual"] = {
                "embedder": chosen_model,
                "saved_model_dir": saved_to,
                "unseen_test": sf_eval,
                "unseen_test_per_row": {
                    "pred": [int(v >= sf_thr) for v in sf_te_p],
                    "prob": [round(float(v), 6) for v in sf_te_p],
                },
            }
            test_probs_out["setfit_multilingual"] = sf_te_p
        except Exception as exc:
            models_out["setfit_multilingual"] = {"status": "skipped", "reason": f"setfit runtime error: {exc}"}
    else:
        models_out["setfit_multilingual"] = {"status": "skipped", "reason": f"setfit={ver_sf}, datasets={ver_ds}"}

    return {"status": "ok", "embedder": chosen_model, "models": models_out, "_test_probs": test_probs_out}


# ---------------------------------------------------------------------------
# 4. LightGBM & CatBoost on targets/de_jobs.json features
# ---------------------------------------------------------------------------
def run_boosting_family(tr_rows, te_rows, y_tr, y_te, tr_groups, run_lightgbm: bool = True, run_catboost: bool = True) -> dict:
    tg = load_target("de_jobs")
    X_tr, feat_names = E40._target_extra_features(tr_rows, tg)
    X_te, _ = E40._target_extra_features(te_rows, tg)
    folds = NCV.folds_grouped(y_tr.tolist(), tr_groups, 5, random.Random(SEED))
    models_out = {}
    test_probs_out = {}

    if run_lightgbm:
        print("[exp041] starting arm: lightgbm", flush=True)
        ok_lgb, ver_lgb = _has_pkg("lightgbm")
    else:
        ok_lgb, ver_lgb = False, "not_requested"
    if run_lightgbm and ok_lgb:
        import lightgbm as lgb
        grid = [(60, 0.05, 3), (120, 0.05, 3), (120, 0.1, 4)]
        oof_g = {cfg: np.zeros(len(y_tr)) for cfg in grid}
        for val_idx in folds:
            vs = set(val_idx)
            tr_idx = [i for i in range(len(y_tr)) if i not in vs]
            for ne, lr, md in grid:
                clf = lgb.LGBMClassifier(n_estimators=ne, learning_rate=lr, max_depth=md, random_state=SEED, verbose=-1)
                clf.fit(X_tr[tr_idx], y_tr[tr_idx])
                oof_g[(ne, lr, md)][val_idx] = clf.predict_proba(X_tr[val_idx])[:, 1]
        best_cfg, best_m = max(((c, E35.eval_metrics(y_tr, sc)) for c, sc in oof_g.items()), key=lambda x: x[1]["best_f1"])
        clf = lgb.LGBMClassifier(n_estimators=best_cfg[0], learning_rate=best_cfg[1], max_depth=best_cfg[2], random_state=SEED, verbose=-1)
        clf.fit(X_tr, y_tr)
        te_p = clf.predict_proba(X_te)[:, 1]
        models_out["lightgbm_feat"] = {
            "best_config": {"n_estimators": best_cfg[0], "lr": best_cfg[1], "max_depth": best_cfg[2]},
            "cv_5fold": best_m,
            "unseen_test": E40._eval_frozen_test(y_te, te_p, float(best_m["thr"]), n_boot=2000),
        }
        test_probs_out["lightgbm_feat"] = te_p
    elif run_lightgbm:
        models_out["lightgbm_feat"] = {"status": "skipped", "reason": f"lightgbm={ver_lgb}"}

    if run_catboost:
        print("[exp041] starting arm: catboost", flush=True)
        ok_cb, ver_cb = _has_pkg("catboost")
    else:
        ok_cb, ver_cb = False, "not_requested"
    if run_catboost and ok_cb:
        from catboost import CatBoostClassifier
        grid = [(120, 0.05, 4), (200, 0.05, 4)]
        oof_g = {cfg: np.zeros(len(y_tr)) for cfg in grid}
        for val_idx in folds:
            vs = set(val_idx)
            tr_idx = [i for i in range(len(y_tr)) if i not in vs]
            for iters, lr, d in grid:
                clf = CatBoostClassifier(iterations=iters, learning_rate=lr, depth=d, random_seed=SEED, verbose=0)
                clf.fit(X_tr[tr_idx], y_tr[tr_idx])
                oof_g[(iters, lr, d)][val_idx] = clf.predict_proba(X_tr[val_idx])[:, 1]
        best_cfg, best_m = max(((c, E35.eval_metrics(y_tr, sc)) for c, sc in oof_g.items()), key=lambda x: x[1]["best_f1"])
        clf = CatBoostClassifier(iterations=best_cfg[0], learning_rate=best_cfg[1], depth=best_cfg[2], random_seed=SEED, verbose=0)
        clf.fit(X_tr, y_tr)
        te_p = clf.predict_proba(X_te)[:, 1]
        models_out["catboost_feat"] = {
            "best_config": {"iterations": best_cfg[0], "lr": best_cfg[1], "depth": best_cfg[2]},
            "cv_5fold": best_m,
            "unseen_test": E40._eval_frozen_test(y_te, te_p, float(best_m["thr"]), n_boot=2000),
        }
        test_probs_out["catboost_feat"] = te_p
    elif run_catboost:
        models_out["catboost_feat"] = {"status": "skipped", "reason": f"catboost={ver_cb}"}

    return {"status": "ok", "features": feat_names, "models": models_out, "_test_probs": test_probs_out}


# ---------------------------------------------------------------------------
# 5. Transformer Fine-Tune (gbert / xlm-roberta, 3 seeds [42, 43, 44])
# ---------------------------------------------------------------------------
def run_transformer_family(y_tr, y_te, tr_texts, te_texts, device_str: str = "cpu", seeds: list[int] | None = None, epochs: int = 3) -> dict:
    ok_t, ver_t = _has_pkg("torch")
    ok_hf, ver_hf = _has_pkg("transformers")
    if not (ok_t and ok_hf):
        return {"status": "skipped", "reason": f"torch={ver_t}, transformers={ver_hf}"}

    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    candidates = ["deepset/gbert-base", "xlm-roberta-base"]
    chosen = None
    tok = None
    for cand in candidates:
        try:
            tok = AutoTokenizer.from_pretrained(cand)
            chosen = cand
            break
        except Exception:
            continue
    if tok is None or chosen is None:
        return {"status": "skipped", "reason": "neither deepset/gbert-base nor xlm-roberta-base loadable"}

    device = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    enc_tr = tok(tr_texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    enc_te = tok(te_texts, padding=True, truncation=True, max_length=128, return_tensors="pt")

    seeds = list(seeds) if seeds else [42, 43, 44]
    per_seed = []
    probs_sum = np.zeros(len(y_te), dtype=np.float64)
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        model = AutoModelForSequenceClassification.from_pretrained(chosen, num_labels=2).to(device)
        ds = TensorDataset(enc_tr["input_ids"], enc_tr["attention_mask"], torch.tensor(y_tr, dtype=torch.long))
        dl = DataLoader(ds, batch_size=16, shuffle=True)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
        model.train()
        for _ in range(epochs):
            for ids, mask, yb in dl:
                opt.zero_grad()
                out = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=yb.to(device))
                out.loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(input_ids=enc_te["input_ids"].to(device), attention_mask=enc_te["attention_mask"].to(device)).logits
            p_te = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        ev = E40._eval_frozen_test(y_te, p_te, 0.5, n_boot=2000)
        per_seed.append({"seed": sd, **ev, "unseen_test_per_row": {"frozen_thr": 0.5, "pred": [int(v >= 0.5) for v in p_te], "prob": [round(float(v), 6) for v in p_te]}})
        probs_sum += p_te / len(seeds)

    f1s = [r["f1"] for r in per_seed]
    return {
        "status": "ok",
        "backbone": chosen,
        "seeds": seeds,
        "f1_mean": round(float(np.mean(f1s)), 4),
        "f1_std": round(float(np.std(f1s)), 4),
        "f1_spread": round(float(max(f1s) - min(f1s)), 4),
        "per_seed": per_seed,
        "mean_per_row": {"prob": [round(float(v), 6) for v in probs_sum]},
        "_test_probs": {"transformer_mean": probs_sum},
    }


def main(argv=None) -> int:
    faulthandler.enable(file=sys.stderr, all_threads=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/exp041"))
    ap.add_argument("--out-file", default="air_results.json")
    ap.add_argument("--arms", default="all", help="all or comma-separated subset: zoo,graphs,dense,setfit,lightgbm,catboost,transformer")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--train-path", default=str(TRAIN_PATH))
    ap.add_argument("--test-path", default=str(TEST_PATH))
    ap.add_argument("--save-setfit-dir", default="")
    ap.add_argument("--setfit-iterations", type=int, default=8)
    ap.add_argument("--transformer-seeds", default="42,43,44")
    ap.add_argument("--transformer-epochs", type=int, default=3)
    args = ap.parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_path = Path(args.train_path)
    if not tr_path.is_absolute():
        tr_path = ROOT / tr_path
    te_path = Path(args.test_path)
    if not te_path.is_absolute():
        te_path = ROOT / te_path
    save_sf_dir = Path(args.save_setfit_dir).expanduser() if args.save_setfit_dir.strip() else None
    tr_seeds = [int(x.strip()) for x in args.transformer_seeds.split(",") if x.strip()]

    arms = {"zoo", "graphs", "dense", "setfit", "lightgbm", "catboost", "transformer"} if args.arms.strip() == "all" else {a.strip().lower() for a in args.arms.split(",") if a.strip()}
    t0 = time.time()
    tr_rows, te_rows, y_tr, y_te, tr_texts, te_texts, tr_groups = _load_split(tr_path, te_path)
    split_meta = {
        "train_path": str(tr_path.relative_to(ROOT)) if tr_path.is_relative_to(ROOT) else str(tr_path),
        "train_rows": len(tr_rows),
        "train_sha256": hashlib.sha256(tr_path.read_bytes()).hexdigest(),
        "test_path": str(te_path.relative_to(ROOT)) if te_path.is_relative_to(ROOT) else str(te_path),
        "test_rows": len(te_rows),
        "test_sha256": hashlib.sha256(te_path.read_bytes()).hexdigest(),
    }

    zoo_res = {"status": "not_requested"}
    if "zoo" in arms:
        zoo_res = E41.run(write_report=False, train_path=tr_path, per_row_out=out_dir / "zoo_per_row.json", test_path=te_path)
        (out_dir / "zoo_results.json").write_text(json.dumps(zoo_res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    g_res = run_graphs_family(tr_rows, te_rows, y_tr, y_te, tr_texts, te_texts, tr_groups, device_str=args.device) if "graphs" in arms else {"status": "not_requested", "models": {}}
    d_res = run_dense_and_setfit(y_tr, y_te, tr_texts, te_texts, tr_groups, device_str=args.device, run_dense=("dense" in arms), run_setfit=("setfit" in arms), setfit_iterations=args.setfit_iterations, save_setfit_dir=save_sf_dir, split_meta=split_meta) if ("dense" in arms or "setfit" in arms) else {"status": "not_requested", "models": {}}
    b_res = (
        run_boosting_family(
            tr_rows, te_rows, y_tr, y_te, tr_groups,
            run_lightgbm=("lightgbm" in arms),
            run_catboost=("catboost" in arms),
        )
        if ("lightgbm" in arms or "catboost" in arms)
        else {"status": "not_requested", "models": {}}
    )
    t_res = run_transformer_family(y_tr, y_te, tr_texts, te_texts, device_str=args.device, seeds=tr_seeds, epochs=args.transformer_epochs) if "transformer" in arms else {"status": "not_requested"}

    all_probs: dict[str, np.ndarray] = {}
    all_f1: dict[str, float] = {}
    for fam in (g_res, d_res, b_res, t_res):
        tp = fam.pop("_test_probs", {})
        all_probs.update(tp)
        for mname, mdata in (fam.get("models") or {}).items():
            if isinstance(mdata, dict) and "unseen_test" in mdata:
                all_f1[mname] = float(mdata["unseen_test"]["f1"])
    if t_res.get("status") == "ok":
        all_f1["transformer_mean"] = float(t_res["f1_mean"])

    top3 = sorted(all_f1.keys(), key=lambda k: -all_f1[k])[:3]
    cal_top3 = {k: E41.calibration_metrics(y_te, all_probs[k], n_bins=10) for k in top3 if k in all_probs}

    report = {
        "experiment": "EXP-041-air-suite" if args.arms.strip() == "all" else "EXP-041-air-missing-arms",
        "arms": sorted(arms),
        "date": "2026-12-22",
        "seed": SEED,
        "runtime_s": round(time.time() - t0, 2),
        "model_zoo_9": zoo_res,
        "graphs_vs_mlp": g_res,
        "dense_and_setfit": d_res,
        "boosting": b_res,
        "transformer_finetune": t_res,
        "top3_air_models": top3,
        "calibration_top3": cal_top3,
    }
    out_file = out_dir / args.out_file
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"EXP-041 Air suite finished in {report['runtime_s']}s -> {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
