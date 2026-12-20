#!/usr/bin/env python3
"""PyTorch Geometric GNN node classification experiment vs earlier embedder baselines.

Follows the PyTorch Geometric introduction tutorial (Data, GCNConv, SAGEConv, GATConv,
transductive node classification on a similarity graph) on eval/labeled.jsonl (430 A2179
listings: 48 positives, 382 negatives), evaluated on the exact same 5-fold stratified
grouped CV (near-duplicate titles kept together via eval/nested_cv.folds_grouped) as the
earlier embedder-based classification.

Usage:
  python eval/gnn_experiment.py --out results/air/gnn_exp [--repeats 3] [--k 8] [--epochs 150]
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import random
import statistics as st
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import nested_cv as NCV  # noqa: E402
import sweep as S  # noqa: E402
from a2179.normalize import normalize  # noqa: E402
from a2179.rules import classify  # noqa: E402
from a2179.similarity import TfidfSim, char_ngrams  # noqa: E402
from a2179.target import DEFAULT_TARGET, load_target  # noqa: E402


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def find_dense_files(dense_dir: Path | None, target_name: str | None = None) -> dict[str, Path]:
    candidates = []
    if dense_dir and dense_dir.is_dir():
        candidates.append(dense_dir)
    tgt = target_name or DEFAULT_TARGET
    canonical_dir = ROOT / "datasets" / tgt / "dense_scores"
    if canonical_dir.is_dir():
        candidates.append(canonical_dir)
    res_dir = ROOT / "results"
    non_default = bool(target_name and target_name != DEFAULT_TARGET)
    if res_dir.is_dir():
        for d in sorted(res_dir.iterdir(), reverse=True):
            if not d.is_dir():
                continue
            sub = (d / "targets" / target_name) if non_default else d
            if sub.is_dir() and (sub / "dense_scores.jsonl").is_file():
                candidates.append(sub)
    if not non_default:
        candidates.append(ROOT / "eval")

    out: dict[str, Path] = {}
    for d in candidates:
        for p in sorted(d.glob("dense_scores*.jsonl")):
            name = "minilm" if p.name == "dense_scores.jsonl" else p.stem.replace("dense_scores_", "")
            if name not in out:
                out[name] = p
    return out


def load_dense_pairs(path: Path, rows: list[dict]) -> list[tuple[float, float]] | None:
    if not path.is_file():
        return None
    by_id = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        by_id[rec["id"]] = (float(rec["pos"]), float(rec["neg"]))
    if not all(r["id"] in by_id for r in rows):
        return None
    return [by_id[r["id"]] for r in rows]


def build_tfidf_matrix(texts: list[str], max_vocab: int = 4000) -> np.ndarray:
    """L2-normalized char 3..5-gram TF-IDF matrix (N x V) in pure numpy."""
    docs = [Counter(char_ngrams(t)) for t in texts]
    df = Counter()
    for d in docs:
        df.update(d.keys())
    n = len(docs)
    vocab = [g for g, c in df.most_common() if c >= 2][:max_vocab]
    if not vocab:
        vocab = [g for g, _ in df.most_common(max_vocab)]
    idx = {g: i for i, g in enumerate(vocab)}
    idf = np.array([math.log((1.0 + n) / (1.0 + df[g])) + 1.0 for g in vocab], dtype=np.float32)

    mat = np.zeros((n, len(vocab)), dtype=np.float32)
    for row_i, d in enumerate(docs):
        for g, c in d.items():
            j = idx.get(g)
            if j is not None:
                mat[row_i, j] = (1.0 + math.log(c)) * idf[j]
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return mat / norms


def svd_reduce(mat: np.ndarray, dim: int = 64) -> np.ndarray:
    """Truncated SVD via numpy for dense text representations (unsupervised)."""
    k = min(dim, mat.shape[0], mat.shape[1])
    u, s, _ = np.linalg.svd(mat.astype(np.float64), full_matrices=False)
    proj = (u[:, :k] * s[:k]).astype(np.float32)
    norms = np.linalg.norm(proj, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return proj / norms


def build_knn_graph(tfidf_norm: np.ndarray, k: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Undirected cosine k-NN graph over L2-normalized listing vectors (no self-loops)."""
    sim = tfidf_norm @ tfidf_norm.T
    n = sim.shape[0]
    np.fill_diagonal(sim, -1.0)
    k_eff = min(k, max(1, n - 1))

    edges: dict[tuple[int, int], float] = {}
    for i in range(n):
        top = np.argpartition(sim[i], -k_eff)[-k_eff:]
        for j in top:
            w = float(sim[i, j])
            if w <= 0.0:
                continue
            j_int = int(j)
            edges[(i, j_int)] = max(edges.get((i, j_int), 0.0), w)
            edges[(j_int, i)] = max(edges.get((j_int, i), 0.0), w)

    if not edges:
        return np.zeros((2, 0), dtype=np.int64), np.zeros((0,), dtype=np.float32)

    pairs = sorted(edges.keys())
    src = np.array([a for a, _ in pairs], dtype=np.int64)
    dst = np.array([b for _, b in pairs], dtype=np.int64)
    wts = np.array([edges[p] for p in pairs], dtype=np.float32)
    return np.stack([src, dst], axis=0), wts


def build_node_features(
    rows: list[dict],
    tfidf_svd: np.ndarray,
    dense_map: dict[str, list[tuple[float, float]]],
    target=None,
) -> tuple[np.ndarray, list[str], list[bool]]:
    """Combine unsupervised TF-IDF SVD, prototype similarities, embedder scores, and domain signals."""
    tg = load_target(target) if isinstance(target, (str, Path)) else target
    sim = TfidfSim(tg.positive, tg.negative) if tg is not None else TfidfSim()
    rx_disp, rx_other = S.feature_rx(tg)
    strong_tier = tg.rules.models[0].name if (tg is not None and tg.rules.models) else "strong"
    other_keys = sorted(rx_other.keys())
    dense_keys = sorted(dense_map.keys())

    extra_rows = []
    gates: list[bool] = []
    for i, r in enumerate(rows):
        title = r.get("title", "")
        snippet = r.get("snippet", "")
        text = f"{title} {snippet}".strip()
        nt = normalize(text)
        ntitle = normalize(title)
        rr = classify(title, snippet, target=tg)
        gates.append(bool(rr.gate))
        tpos, tneg = sim.score(text)

        feats = [
            float(tpos),
            float(tneg),
            float(tpos - tneg),
            1.0 if rx_disp.search(nt) else 0.0,
            1.0 if rx_disp.search(ntitle) else 0.0,
            1.0 if rr.gate else 0.0,
            1.0 if rr.model == strong_tier else 0.0,
            1.0 if rr.model != "none" else 0.0,
            1.0 if rr.match else 0.0,
            min(len(title) / 100.0, 2.0),
            1.0 if snippet.strip() else 0.0,
        ]
        for k_other in other_keys:
            feats.append(1.0 if rx_other[k_other].search(nt) else 0.0)
        for dk in dense_keys:
            dpos, dneg = dense_map[dk][i]
            feats.extend([dpos, dneg, dpos - dneg])
        extra_rows.append(feats)

    extra = np.array(extra_rows, dtype=np.float32)
    x = np.concatenate([tfidf_svd, extra], axis=1)
    names = (
        [f"svd_{j}" for j in range(tfidf_svd.shape[1])]
        + ["tfidf_pos", "tfidf_neg", "tfidf_margin", "has_disp_text", "has_disp_title",
           "rule_gate", "rule_strong", "rule_any_model", "rule_match", "title_len", "has_snippet"]
        + [f"other_{k}" for k in other_keys]
        + [f"dense_{dk}_{s}" for dk in dense_keys for s in ("pos", "neg", "margin")]
    )
    return x, names, gates


def roc_auc_score(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    s_sorted = s[order]
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    n_pos = len(pos)
    n_neg = len(neg)
    sum_pos_ranks = float(ranks[y == 1].sum())
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def pr_auc_score(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    y_ord = y[order]
    tp = np.cumsum(y_ord == 1)
    fp = np.cumsum(y_ord == 0)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / n_pos
    prev_rec = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - prev_rec) * prec))


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_pred, dtype=np.int64)
    tp = int(((y == 1) & (p == 1)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    acc = (tp + tn) / len(y) if len(y) else 0.0
    prec0 = tn / (tn + fn) if (tn + fn) else 0.0
    rec0 = tn / (tn + fp) if (tn + fp) else 0.0
    f1_0 = 2 * prec0 * rec0 / (prec0 + rec0) if (prec0 + rec0) else 0.0
    macro_f1 = 0.5 * (f1 + f1_0)
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "macro_f1": round(macro_f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def tune_threshold(y_true: np.ndarray, scores: np.ndarray, min_recall: float | None = None) -> float:
    uniq = np.unique(scores)
    if len(uniq) == 0:
        return 0.5
    cands = np.concatenate([[uniq[0] - 1e-6], 0.5 * (uniq[:-1] + uniq[1:]), [uniq[-1] + 1e-6]])
    best_t = float(cands[0])
    best_key = (-1.0, -1.0, -1.0)
    for t in cands:
        pred = (scores >= t).astype(np.int64)
        m = binary_metrics(y_true, pred)
        if min_recall is not None:
            ok = 1.0 if m["recall"] >= min_recall else 0.0
            key = (ok, m["f1"], float(t))
        else:
            key = (m["f1"], m["precision"], float(t))
        if key > best_key:
            best_key = key
            best_t = float(t)
    return best_t


def evaluate_score_baseline(
    y: np.ndarray,
    scores: np.ndarray,
    folds_per_repeat: list[list[list[int]]],
    gates: list[bool] | None = None,
) -> dict:
    s = np.asarray(scores, dtype=np.float64).copy()
    if gates is not None:
        gate_arr = np.asarray(gates, dtype=bool)
        lo = float(s.min()) - 1.0
        s = np.where(gate_arr, s, lo)

    all_y, all_s, all_p_f1, all_p_hr = [], [], [], []
    rep_f1, rep_auc, rep_prauc = [], [], []

    for folds in folds_per_repeat:
        ry, rs, rp = [], [], []
        n = len(y)
        for te in folds:
            te_set = set(te)
            tr = [i for i in range(n) if i not in te_set]
            t_f1 = tune_threshold(y[tr], s[tr], min_recall=None)
            t_hr = tune_threshold(y[tr], s[tr], min_recall=0.95)
            p_f1 = (s[te] >= t_f1).astype(np.int64)
            p_hr = (s[te] >= t_hr).astype(np.int64)
            ry.extend(y[te].tolist())
            rs.extend(s[te].tolist())
            rp.extend(p_f1.tolist())
            all_y.extend(y[te].tolist())
            all_s.extend(s[te].tolist())
            all_p_f1.extend(p_f1.tolist())
            all_p_hr.extend(p_hr.tolist())
        rep_f1.append(binary_metrics(np.array(ry), np.array(rp))["f1"])
        rep_auc.append(roc_auc_score(np.array(ry), np.array(rs)))
        rep_prauc.append(pr_auc_score(np.array(ry), np.array(rs)))

    ay = np.array(all_y)
    as_ = np.array(all_s)
    return {
        "roc_auc": round(roc_auc_score(ay, as_), 4),
        "pr_auc": round(pr_auc_score(ay, as_), 4),
        "best_f1": binary_metrics(ay, np.array(all_p_f1)),
        "high_recall_95": binary_metrics(ay, np.array(all_p_hr)),
        "repeat_f1_mean": round(st.mean(rep_f1), 4),
        "repeat_f1_sd": round(st.stdev(rep_f1), 4) if len(rep_f1) > 1 else 0.0,
        "repeat_auc_mean": round(st.mean(rep_auc), 4),
        "repeat_prauc_mean": round(st.mean(rep_prauc), 4),
    }


def run_neural_models(
    x_raw: np.ndarray,
    y: np.ndarray,
    edge_index_np: np.ndarray,
    edge_weight_np: np.ndarray,
    folds_per_repeat: list[list[list[int]]],
    epochs: int = 150,
    hidden: int = 64,
    lr: float = 0.01,
    weight_decay: float = 5e-4,
    seed: int = 42,
    device_choice: str = "cpu",
) -> tuple[dict[str, dict], dict]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch_geometric
    from torch_geometric.data import Data
    from torch_geometric.nn import GATConv, GCNConv, SAGEConv

    if device_choice == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_choice)

    runtime_info = {
        "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__,
        "device": str(device),
        "mps_available": bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
        "cuda_available": bool(torch.cuda.is_available()),
    }

    class MLPNet(nn.Module):
        def __init__(self, in_ch: int, hid: int):
            super().__init__()
            self.fc1 = nn.Linear(in_ch, hid)
            self.fc2 = nn.Linear(hid, 2)

        def forward(self, data):
            h = F.dropout(F.relu(self.fc1(data.x)), p=0.4, training=self.training)
            return self.fc2(h)

    class GCNNet(nn.Module):
        def __init__(self, in_ch: int, hid: int):
            super().__init__()
            self.conv1 = GCNConv(in_ch, hid)
            self.conv2 = GCNConv(hid, 2)

        def forward(self, data):
            h = self.conv1(data.x, data.edge_index, data.edge_weight)
            h = F.dropout(F.relu(h), p=0.4, training=self.training)
            return self.conv2(h, data.edge_index, data.edge_weight)

    class SAGENet(nn.Module):
        def __init__(self, in_ch: int, hid: int):
            super().__init__()
            self.conv1 = SAGEConv(in_ch, hid)
            self.conv2 = SAGEConv(hid, 2)

        def forward(self, data):
            h = self.conv1(data.x, data.edge_index)
            h = F.dropout(F.relu(h), p=0.4, training=self.training)
            return self.conv2(h, data.edge_index)

    class GATNet(nn.Module):
        def __init__(self, in_ch: int, hid: int):
            super().__init__()
            heads = 4
            per_head = max(4, hid // heads)
            self.conv1 = GATConv(in_ch, per_head, heads=heads, dropout=0.3)
            self.conv2 = GATConv(per_head * heads, 2, heads=1, concat=False, dropout=0.3)

        def forward(self, data):
            h = self.conv1(data.x, data.edge_index)
            h = F.dropout(F.elu(h), p=0.4, training=self.training)
            return self.conv2(h, data.edge_index)

    builders = {
        "mlp_baseline": MLPNet,
        "pyg_gcn": GCNNet,
        "pyg_sage": SAGENet,
        "pyg_gat": GATNet,
    }

    edge_index_t = torch.from_numpy(edge_index_np).long().to(device)
    edge_weight_t = torch.from_numpy(edge_weight_np).float().to(device)
    y_t = torch.from_numpy(y).long().to(device)
    n = len(y)
    in_ch = x_raw.shape[1]

    results: dict[str, dict] = {}
    for m_idx, (name, cls) in enumerate(builders.items()):
        t0 = time.time()
        all_y, all_s, all_p_f1, all_p_hr = [], [], [], []
        rep_f1, rep_auc, rep_prauc = [], [], []

        for r_idx, folds in enumerate(folds_per_repeat):
            ry, rs, rp = [], [], []
            for f_idx, te in enumerate(folds):
                fold_seed = seed + m_idx * 1000 + r_idx * 100 + f_idx
                torch.manual_seed(fold_seed)
                np.random.seed(fold_seed)
                rnd = random.Random(fold_seed)

                te_set = set(te)
                tr_full = [i for i in range(n) if i not in te_set]
                tr_pos = [i for i in tr_full if y[i] == 1]
                tr_neg = [i for i in tr_full if y[i] == 0]
                rnd.shuffle(tr_pos)
                rnd.shuffle(tr_neg)
                vp = max(2, round(0.15 * len(tr_pos)))
                vn = max(5, round(0.15 * len(tr_neg)))
                val_idx = sorted(tr_pos[:vp] + tr_neg[:vn])
                tr_idx = sorted(tr_pos[vp:] + tr_neg[vn:])

                mu = x_raw[tr_full].mean(axis=0, keepdims=True)
                sd = x_raw[tr_full].std(axis=0, keepdims=True)
                sd = np.where(sd > 1e-6, sd, 1.0)
                x_std = np.clip((x_raw - mu) / sd, -5.0, 5.0).astype(np.float32)

                tr_mask = torch.zeros(n, dtype=torch.bool, device=device)
                val_mask = torch.zeros(n, dtype=torch.bool, device=device)
                te_mask = torch.zeros(n, dtype=torch.bool, device=device)
                tr_mask[tr_idx] = True
                val_mask[val_idx] = True
                te_mask[te] = True

                data = Data(
                    x=torch.from_numpy(x_std).to(device),
                    edge_index=edge_index_t,
                    edge_weight=edge_weight_t,
                    y=y_t,
                    train_mask=tr_mask,
                    val_mask=val_mask,
                    test_mask=te_mask,
                )

                n_pos_tr = max(1, int(y[tr_idx].sum()))
                n_neg_tr = max(1, len(tr_idx) - n_pos_tr)
                pos_w = min(5.0, math.sqrt(n_neg_tr / n_pos_tr))
                criterion = nn.CrossEntropyLoss(
                    weight=torch.tensor([1.0, pos_w], dtype=torch.float32, device=device)
                )

                model = cls(in_ch, hidden).to(device)
                opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

                best_val_loss = float("inf")
                best_state = None
                for _ in range(epochs):
                    model.train()
                    opt.zero_grad()
                    logits = model(data)
                    loss = criterion(logits[data.train_mask], data.y[data.train_mask])
                    loss.backward()
                    opt.step()

                    model.eval()
                    with torch.no_grad():
                        val_logits = model(data)[data.val_mask]
                        vloss = float(criterion(val_logits, data.y[data.val_mask]).item())
                        if vloss < best_val_loss:
                            best_val_loss = vloss
                            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

                if best_state is not None:
                    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
                model.eval()
                with torch.no_grad():
                    probs = F.softmax(model(data), dim=1)[:, 1].detach().cpu().numpy()

                t_f1 = tune_threshold(y[val_idx], probs[val_idx], min_recall=None)
                t_hr = tune_threshold(y[val_idx], probs[val_idx], min_recall=0.95)
                p_f1 = (probs[te] >= t_f1).astype(np.int64)
                p_hr = (probs[te] >= t_hr).astype(np.int64)

                ry.extend(y[te].tolist())
                rs.extend(probs[te].tolist())
                rp.extend(p_f1.tolist())
                all_y.extend(y[te].tolist())
                all_s.extend(probs[te].tolist())
                all_p_f1.extend(p_f1.tolist())
                all_p_hr.extend(p_hr.tolist())

            rep_f1.append(binary_metrics(np.array(ry), np.array(rp))["f1"])
            rep_auc.append(roc_auc_score(np.array(ry), np.array(rs)))
            rep_prauc.append(pr_auc_score(np.array(ry), np.array(rs)))

        ay = np.array(all_y)
        as_ = np.array(all_s)
        results[name] = {
            "roc_auc": round(roc_auc_score(ay, as_), 4),
            "pr_auc": round(pr_auc_score(ay, as_), 4),
            "best_f1": binary_metrics(ay, np.array(all_p_f1)),
            "high_recall_95": binary_metrics(ay, np.array(all_p_hr)),
            "repeat_f1_mean": round(st.mean(rep_f1), 4),
            "repeat_f1_sd": round(st.stdev(rep_f1), 4) if len(rep_f1) > 1 else 0.0,
            "repeat_auc_mean": round(st.mean(rep_auc), 4),
            "repeat_prauc_mean": round(st.mean(rep_prauc), 4),
            "train_seconds": round(time.time() - t0, 2),
        }

    return results, runtime_info


def format_markdown(report: dict) -> str:
    case_label = report["dataset"].get("label") or report["dataset"].get("target") or "A2179"
    lines = [
        f"# PyTorch Geometric GNN vs Embedder Classification ({case_label})",
        "",
        f"- Generated UTC: {report['generated_utc']}",
        f"- Dataset: {report['dataset']['rows']} listings ({report['dataset']['positives']} pos, {report['dataset']['negatives']} neg)",
        f"- Graph: k-NN cosine similarity (k={report['graph']['k']}), {report['graph']['nodes']} nodes, {report['graph']['directed_edges']} directed edges ({report['graph']['undirected_edges']} undirected), avg degree {report['graph']['avg_degree']:.2f}",
        f"- Node features: {report['graph']['feature_dim']} dims (64 SVD char n-gram TF-IDF + TF-IDF proto + {len(report['dataset']['embedders'])} embedder proto scores + domain features)",
        f"- Protocol: {report['cv']['folds']}-fold stratified grouped CV x {report['cv']['repeats']} repeats (near-duplicate titles grouped together)",
        f"- Runtime: Python {report['runtime']['python']}, PyTorch {report['runtime']['torch']}, PyG {report['runtime']['torch_geometric']}, device={report['runtime']['device']}, machine={report['runtime']['machine']}",
        "",
        "## Comparison Table (pooled over all test folds)",
        "",
        "| Model | ROC-AUC | PR-AUC | Best-F1 | Prec | Rec | Macro-F1 | Acc | TP/FP/FN/TN | Repeat F1 (mean +/- sd) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    order = [
        "embed_minilm_pure",
        "embed_minilm_gated",
        "embed_best_single_gated",
        "mlp_baseline",
        "pyg_gcn",
        "pyg_sage",
        "pyg_gat",
    ]
    models = report["models"]
    for name in order:
        if name not in models:
            continue
        m = models[name]
        bf = m["best_f1"]
        conf = f"{bf['tp']}/{bf['fp']}/{bf['fn']}/{bf['tn']}"
        lines.append(
            f"| {name} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {bf['f1']:.4f} | "
            f"{bf['precision']:.4f} | {bf['recall']:.4f} | {bf['macro_f1']:.4f} | "
            f"{bf['accuracy']:.4f} | {conf} | {m['repeat_f1_mean']:.4f} +/- {m['repeat_f1_sd']:.4f} |"
        )

    lines.extend([
        "",
        "## High-Recall Operating Point (train/val recall >= 0.95)",
        "",
        "| Model | Precision | Recall | F1 | FP | FN |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for name in order:
        if name not in models:
            continue
        hr = models[name]["high_recall_95"]
        lines.append(
            f"| {name} | {hr['precision']:.4f} | {hr['recall']:.4f} | {hr['f1']:.4f} | {hr['fp']} | {hr['fn']} |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="PyG GNN vs embedder classification")
    ap.add_argument("--target", default=None, help="Target profile name or path (e.g. a2179_screen, de_jobs)")
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--dense-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--svd-dim", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu", choices=("cpu", "auto", "mps", "cuda"))
    args = ap.parse_args(argv)

    tg = load_target(args.target) if args.target else None
    if args.data is not None:
        data_path = args.data
    elif tg is not None and tg.eval.get("data"):
        data_path = ROOT / tg.eval["data"]
    else:
        data_path = ROOT / "eval" / "labeled.jsonl"

    rows = load_rows(data_path)
    y = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    groups = [normalize(r.get("title", "")) for r in rows]
    texts = [f"{r.get('title', '')} {r.get('snippet', '')}".strip() for r in rows]

    dense_paths = find_dense_files(args.dense_dir, target_name=(tg.name if tg is not None else None))
    dense_map: dict[str, list[tuple[float, float]]] = {}
    for name, p in dense_paths.items():
        pairs = load_dense_pairs(p, rows)
        if pairs is not None:
            dense_map[name] = pairs

    tfidf_mat = build_tfidf_matrix(texts)
    tfidf_svd = svd_reduce(tfidf_mat, dim=args.svd_dim)
    edge_index, edge_weight = build_knn_graph(tfidf_mat, k=args.k)
    x_raw, feat_names, gates = build_node_features(rows, tfidf_svd, dense_map, target=tg)

    folds_per_repeat = [
        NCV.folds_grouped(y.tolist(), groups, args.folds, random.Random(args.seed + r))
        for r in range(args.repeats)
    ]

    models: dict[str, dict] = {}
    if "minilm" in dense_map:
        minilm_margin = np.array([p - n for p, n in dense_map["minilm"]], dtype=np.float64)
        models["embed_minilm_pure"] = evaluate_score_baseline(y, minilm_margin, folds_per_repeat, gates=None)
        models["embed_minilm_gated"] = evaluate_score_baseline(y, minilm_margin, folds_per_repeat, gates=gates)

    best_emb_name = None
    best_emb_res = None
    for dk, pairs in sorted(dense_map.items()):
        margin = np.array([p - n for p, n in pairs], dtype=np.float64)
        res = evaluate_score_baseline(y, margin, folds_per_repeat, gates=gates)
        if best_emb_res is None or res["best_f1"]["f1"] > best_emb_res["best_f1"]["f1"]:
            best_emb_name = dk
            best_emb_res = res
    if best_emb_res is not None:
        best_emb_res["embedder_name"] = best_emb_name
        models["embed_best_single_gated"] = best_emb_res

    neural_res, runtime_info = run_neural_models(
        x_raw=x_raw,
        y=y,
        edge_index_np=edge_index,
        edge_weight_np=edge_weight,
        folds_per_repeat=folds_per_repeat,
        epochs=args.epochs,
        hidden=args.hidden,
        seed=args.seed,
        device_choice=args.device,
    )
    models.update(neural_res)

    directed_edges = int(edge_index.shape[1])
    report = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": {
            "target": tg.name if tg is not None else DEFAULT_TARGET,
            "label": tg.label if tg is not None else "A2179",
            "path": str(data_path.relative_to(ROOT)) if data_path.is_relative_to(ROOT) else str(data_path),
            "rows": len(rows),
            "positives": int(y.sum()),
            "negatives": int((y == 0).sum()),
            "embedders": sorted(dense_map.keys()),
        },
        "graph": {
            "k": args.k,
            "nodes": len(rows),
            "directed_edges": directed_edges,
            "undirected_edges": directed_edges // 2,
            "avg_degree": round(directed_edges / max(1, len(rows)), 3),
            "feature_dim": int(x_raw.shape[1]),
            "feature_count": len(feat_names),
        },
        "cv": {"folds": args.folds, "repeats": args.repeats, "seed": args.seed},
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            **runtime_info,
        },
        "models": models,
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "gnn_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md = format_markdown(report)
    (args.out / "gnn_report.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
