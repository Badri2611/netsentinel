import numpy as np
from sklearn.metrics import (average_precision_score, precision_recall_curve, roc_auc_score)


def binary_report(y, score, threshold, curve_points=60) -> dict:
    y, score = np.asarray(y).astype(int), np.asarray(score, dtype=float)
    pred = (score >= threshold).astype(int)
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    tn, fn = int(((pred == 0) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    out = dict(threshold=float(threshold), precision=prec, recall=rec,
               f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0,
               fpr=fp / (fp + tn) if fp + tn else 0.0,
               tp=tp, fp=fp, tn=tn, fn=fn, n=int(len(y)), n_attack=int(y.sum()))
    if 0 < y.sum() < len(y):
        out["roc_auc"] = float(roc_auc_score(y, score))
        out["pr_auc"] = float(average_precision_score(y, score))
        p, r, _ = precision_recall_curve(y, score)
        idx = np.linspace(0, len(p) - 1, min(curve_points, len(p))).astype(int)
        out["pr_curve"] = {"precision": [float(p[i]) for i in idx], "recall": [float(r[i]) for i in idx]}
    return out


def pick_threshold_max_f1(y, score) -> float:
    """Threshold that maximises F1 on a *validation* set."""
    p, r, t = precision_recall_curve(y, score)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-9, None)
    return float(t[int(np.argmax(f1))])
