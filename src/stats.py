#!/usr/bin/env python3
"""Metrics and statistics for the v2 analysis (numpy; scipy only for the hypothesis tests).

Positive class = diseased (Sakit). Count order everywhere: (TP, FP, FN, TN).
"""
from __future__ import annotations

from itertools import combinations
from typing import Iterable, Sequence

import numpy as np

LABELS = ("healthy", "diseased")


def counts(y_true: Sequence[str], y_pred: Sequence[str]) -> np.ndarray:
    t = np.asarray(y_true) == "diseased"
    p = np.asarray(y_pred) == "diseased"
    return np.array([np.sum(t & p), np.sum(~t & p), np.sum(t & ~p), np.sum(~t & ~p)], dtype=np.int64)


def _safe_div(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    out = np.zeros(np.broadcast(a, b).shape, dtype=float)
    np.divide(a, b, out=out, where=b > 0)
    return out


def macro_f1_from_counts(c: np.ndarray) -> np.ndarray:
    """c[..., 4] = TP, FP, FN, TN (diseased positive) -> macro-F1 over both classes."""
    tp, fp, fn, tn = (c[..., i].astype(float) for i in range(4))
    f1_d = _safe_div(2 * tp, 2 * tp + fp + fn)
    f1_h = _safe_div(2 * tn, 2 * tn + fn + fp)  # healthy: TP_h = TN, FP_h = FN, FN_h = FP
    return (f1_d + f1_h) / 2


def metrics_from_counts(c: np.ndarray) -> dict[str, float]:
    tp, fp, fn, tn = (int(x) for x in c)
    total = tp + fp + fn + tn
    prec_d = tp / (tp + fp) if tp + fp else 0.0
    rec_d = tp / (tp + fn) if tp + fn else 0.0
    prec_h = tn / (tn + fn) if tn + fn else 0.0
    rec_h = tn / (tn + fp) if tn + fp else 0.0
    f1 = lambda p, r: 2 * p * r / (p + r) if p + r else 0.0
    f1_d, f1_h = f1(prec_d, rec_d), f1(prec_h, rec_h)
    sup_d, sup_h = tp + fn, tn + fp
    return {
        "n": total,
        "accuracy": (tp + tn) / total if total else 0.0,
        "macro_f1": (f1_d + f1_h) / 2,
        "weighted_f1": (f1_d * sup_d + f1_h * sup_h) / total if total else 0.0,
        "precision_diseased": prec_d, "recall_diseased": rec_d, "f1_diseased": f1_d,
        "precision_healthy": prec_h, "recall_healthy": rec_h, "f1_healthy": f1_h,
        "support_diseased": sup_d, "support_healthy": sup_h,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def cluster_count_tensor(clusters: Sequence[str], y_true: Sequence[str],
                         preds_by_model: Sequence[Sequence[str]]) -> tuple[list[str], np.ndarray]:
    """Per-cluster confusion counts: returns (cluster ids, array [n_clusters, n_models, 4])."""
    ids = sorted(set(clusters))
    index = {c: i for i, c in enumerate(ids)}
    ci = np.array([index[c] for c in clusters])
    t = np.asarray(y_true) == "diseased"
    out = np.zeros((len(ids), len(preds_by_model), 4), dtype=np.int64)
    for m, preds in enumerate(preds_by_model):
        p = np.asarray(preds) == "diseased"
        for k, mask in enumerate((t & p, ~t & p, t & ~p, ~t & ~p)):
            out[:, m, k] = np.bincount(ci, weights=mask.astype(float), minlength=len(ids)).astype(np.int64)
    return ids, out


def bootstrap_weights(rng: np.random.Generator, n_clusters: int, n_boot: int,
                      strata: Sequence[str] | None = None) -> np.ndarray:
    """Multiplicity of each cluster in each replicate: array [n_boot, n_clusters].

    With `strata` (one label per cluster) clusters are resampled within each stratum, so the
    class composition of the evaluation set is kept fixed (photos never span classes).
    """
    groups = [np.arange(n_clusters)] if strata is None else \
        [np.flatnonzero(np.asarray(strata) == s) for s in sorted(set(strata))]
    w = np.zeros((n_boot, n_clusters), dtype=np.int64)
    rows = np.arange(n_boot)
    for members in groups:
        draws = members[rng.integers(0, len(members), size=(n_boot, len(members)))]
        np.add.at(w, (np.repeat(rows, len(members)), draws.ravel()), 1)
    return w


def cluster_strata(clusters: Sequence[str], y_true: Sequence[str]) -> list[str]:
    """Class of each cluster, in the sorted order used by cluster_count_tensor."""
    label: dict[str, str] = {}
    for c, y in zip(clusters, y_true):
        if label.setdefault(c, y) != y:
            raise ValueError(f"Cluster {c} contains both classes")
    return [label[c] for c in sorted(label)]


def bootstrap_macro_f1(cluster_counts: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """[n_boot, n_clusters] x [n_clusters, n_models, 4] -> macro-F1 [n_boot, n_models]."""
    c = np.einsum("bk,kmj->bmj", weights, cluster_counts)
    return macro_f1_from_counts(c)


def percentile_ci(samples: np.ndarray, level: float = 0.95, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    a = (1 - level) / 2
    return np.quantile(samples, a, axis=axis), np.quantile(samples, 1 - a, axis=axis)


def holm(pvalues: Iterable[float]) -> list[float]:
    p = np.asarray(list(pvalues), dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted.tolist()


def friedman_with_posthoc(table: np.ndarray, names: Sequence[str]) -> dict:
    """table[n_blocks, k_conditions]. Friedman, Kendall's W, pairwise Wilcoxon (Pratt) + Holm."""
    from scipy import stats

    table = np.asarray(table, dtype=float)
    n, k = table.shape
    result: dict = {"n_blocks": n, "conditions": list(names),
                    "mean": dict(zip(names, table.mean(axis=0).round(4).tolist())),
                    "median": dict(zip(names, np.median(table, axis=0).round(4).tolist()))}
    if np.allclose(table, table[:, :1]):
        result.update(friedman_chi2=0.0, friedman_p=1.0, kendall_w=0.0, note="all conditions identical")
    else:
        chi2, p = stats.friedmanchisquare(*[table[:, j] for j in range(k)])
        result.update(friedman_chi2=float(chi2), friedman_p=float(p), kendall_w=float(chi2 / (n * (k - 1))))
    pairs, raw = [], []
    for a, b in combinations(range(k), 2):
        diff = table[:, a] - table[:, b]
        if np.allclose(diff, 0):
            stat, p = float("nan"), 1.0
        else:
            res = stats.wilcoxon(table[:, a], table[:, b], zero_method="pratt")
            stat, p = float(res.statistic), float(res.pvalue)
        pairs.append({"a": names[a], "b": names[b], "median_diff_a_minus_b": float(np.median(diff)),
                      "mean_diff_a_minus_b": float(np.mean(diff)), "wilcoxon_stat": stat, "p": p})
        raw.append(p)
    for pair, adj in zip(pairs, holm(raw)):
        pair["p_holm"] = adj
    result["pairwise"] = pairs
    return result


def mcnemar_exact(y_true: Sequence[str], pred_a: Sequence[str], pred_b: Sequence[str]) -> dict:
    from scipy import stats

    t = np.asarray(y_true)
    a_ok = np.asarray(pred_a) == t
    b_ok = np.asarray(pred_b) == t
    n01 = int(np.sum(a_ok & ~b_ok))
    n10 = int(np.sum(~a_ok & b_ok))
    p = 1.0 if n01 + n10 == 0 else float(stats.binomtest(n01, n01 + n10, 0.5).pvalue)
    return {"a_right_b_wrong": n01, "a_wrong_b_right": n10, "p": p}
