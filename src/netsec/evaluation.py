from __future__ import annotations

import warnings

import numpy as np
from scipy import stats
from sklearn.metrics import (auc, confusion_matrix, f1_score,
                             precision_recall_curve, roc_auc_score)


def binary_metrics(y_true, probabilities) -> dict:
    y, p = np.asarray(y_true), np.asarray(probabilities, dtype=float)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Both true classes are required; no silent metric fallback")
    if p.shape != y.shape or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid positive-class probabilities")
    pred = (p >= 0.5).astype("int8")
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision, recall, _ = precision_recall_curve(y, p, pos_label=1)
    return {"n": len(y), "benign_n": int(tn + fp), "botnet_n": int(tp + fn),
            "macro_f1": float(f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0)),
            "balanced_accuracy": float((tp / (tp + fn) + tn / (tn + fp)) / 2),
            "botnet_recall": float(tp / (tp + fn)),
            "precision": float(tp / (tp + fp)) if tp + fp else None,
            "precision_defined": bool(tp + fp),
            "fpr": float(fp / (fp + tn)),
            "roc_auc": float(roc_auc_score(y, p)),
            "pr_auc": float(auc(recall, precision)),
            "pr_auc_definition": "trapezoidal PR area, not Average Precision",
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "threshold": 0.5, "threshold_comparison": ">="}


def paired_summary(random_scores, lodo_scores) -> dict:
    a, b = np.asarray(random_scores, dtype=float), np.asarray(lodo_scores, dtype=float)
    if a.shape != (9,) or b.shape != (9,) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Exactly nine paired finite device scores are required")
    diff = a - b
    samples = np.random.default_rng(42).integers(0, 9, size=(10000, 9))
    medians = np.median(diff[samples], axis=1)
    ci = np.quantile(medians, [0.025, 0.975], method="linear")
    notes = []
    result = None
    if np.any(diff != 0):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox", method="auto")
        notes = [str(w.message) for w in caught]
        if np.isfinite(r.pvalue):
            result = {"statistic": float(r.statistic), "pvalue": float(r.pvalue)}
    else:
        notes = ["All paired differences are zero; supporting Wilcoxon reported as undefined"]
    return {"paired_device_gaps": diff.tolist(), "median_paired_gap": float(np.median(diff)),
            "ci95_percentile": ci.tolist(), "bootstrap_resamples": 10000, "bootstrap_seed": 42,
            "effect_size_definition": "median paired macro-F1 difference",
            "wilcoxon": result, "wilcoxon_requested_method": "auto",
            "wilcoxon_zero_method": "wilcox", "wilcoxon_alternative": "two-sided",
            "zero_difference_count": int((diff == 0).sum()),
            "absolute_difference_ties": int(len(diff) - len(np.unique(np.abs(diff)))),
            "warnings": notes}


def ranking_comparison(random_medians: dict, lodo_medians: dict) -> dict:
    names = ["lr", "dt", "rf", "xgb"]
    if set(random_medians) != set(names) or set(lodo_medians) != set(names):
        raise ValueError("Ranking must include exactly the four learned models")
    a = np.array([random_medians[n] for n in names])
    b = np.array([lodo_medians[n] for n in names])
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite ranking score")
    tau = None if np.ptp(a) == 0 or np.ptp(b) == 0 else float(stats.kendalltau(a, b, variant="b").statistic)
    reversals = []
    for i in range(4):
        for j in range(i + 1, 4):
            if np.sign(a[i] - a[j]) * np.sign(b[i] - b[j]) == -1:
                reversals.append([names[i], names[j]])
    return {"models": names, "random_medians": a.tolist(), "lodo_medians": b.tolist(),
            "random_ranks": stats.rankdata(-a, method="average").tolist(),
            "lodo_ranks": stats.rankdata(-b, method="average").tolist(),
            "kendall_tau_b": tau, "strict_reversals": reversals,
            "ties": "exact unrounded aggregate scores; no FPR/cost tie-break in RQ2"}
