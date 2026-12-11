"""Train + evaluate the network-flow classifier (CNN) against classical baselines.

Works on any numeric CSV with a binary `label` column (e.g. CIC-IDS2017 / UNSW-NB15 exports):
    python -m netsentinel.train_flow --data my_flows.csv --drop timestamp,attack_type
If a `timestamp` column exists the split is chronological (60/20/20), otherwise stratified random.
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import DATA, MODELS, REPORTS, SEED
from .metrics import binary_report, pick_threshold_max_f1
from .models import FlowCNN


def slog(x):  # signed log1p: tames heavy-tailed byte/packet counts, tolerates negatives
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.log1p(np.abs(x))


def train(data=None, drop="timestamp,attack_type", epochs=40, seed=SEED, quiet=False):
    torch.manual_seed(seed); np.random.seed(seed)
    df = pd.read_csv(data or DATA / "flows.csv").replace([np.inf, -np.inf], np.nan).dropna()
    drop_cols = [c for c in drop.split(",") if c in df.columns]
    kinds = df["attack_type"].to_numpy() if "attack_type" in df else None
    ts = df["timestamp"] if "timestamp" in df else None
    y = df["label"].astype(int).to_numpy()
    X = df.drop(columns=drop_cols + ["label"]).select_dtypes("number")
    feats = list(X.columns); X = X.to_numpy(float)

    if ts is not None:
        order = np.argsort(ts.to_numpy()); X, y = X[order], y[order]
        kinds = kinds[order] if kinds is not None else None
        n = len(y); a, b = int(.6 * n), int(.8 * n)
        tr, va, te = np.arange(a), np.arange(a, b), np.arange(b, n); split = "chronological 60/20/20"
    else:
        idx = np.arange(len(y))
        tr, rest = train_test_split(idx, test_size=.4, stratify=y, random_state=seed)
        va, te = train_test_split(rest, test_size=.5, stratify=y[rest], random_state=seed); split = "stratified random 60/20/20"

    scaler = StandardScaler().fit(slog(X[tr]))            # fit on TRAIN only (no leakage)
    Z = scaler.transform(slog(X)).astype(np.float32)

    # --- CNN ---------------------------------------------------------------
    model = FlowCNN(len(feats))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    pos_w = torch.tensor((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1), dtype=torch.float32)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    Xtr, ytr = torch.tensor(Z[tr]), torch.tensor(y[tr], dtype=torch.float32)
    best, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        for i in torch.randperm(len(Xtr)).split(128):
            loss = lossf(model(Xtr[i]), ytr[i]); opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): pv = torch.sigmoid(model(torch.tensor(Z[va]))).numpy()
        from sklearn.metrics import average_precision_score
        ap = average_precision_score(y[va], pv)           # model selection on validation PR-AUC
        if ap > best: best, best_state = ap, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        p = lambda idx: torch.sigmoid(model(torch.tensor(Z[idx]))).numpy()
        pva, pte = p(va), p(te)
    thr = pick_threshold_max_f1(y[va], pva)
    rep = {"cnn": binary_report(y[te], pte, thr)}

    # --- baselines (same split, same scaling, threshold also picked on validation) ---
    for name, clf in {"random_forest_baseline": RandomForestClassifier(200, n_jobs=-1, random_state=seed, class_weight="balanced"),
                      "logistic_regression_baseline": LogisticRegression(max_iter=2000, class_weight="balanced")}.items():
        clf.fit(Z[tr], y[tr])
        rep[name] = binary_report(y[te], clf.predict_proba(Z[te])[:, 1],
                                  pick_threshold_max_f1(y[va], clf.predict_proba(Z[va])[:, 1]))

    if kinds is not None:  # recall per attack family at the CNN threshold
        rep["cnn_recall_by_attack_type"] = {k: float((pte[kinds[te] == k] >= thr).mean())
                                            for k in sorted(set(kinds[te])) if k != "benign"}
    rep["_info"] = {"features": feats, "n_train": int(len(tr)), "n_test": int(len(te)),
                    "attack_rate_test": float(y[te].mean()), "split": split, "data_source": "synthetic",
                    "threshold_rule": "maximises F1 on the validation split"}

    MODELS.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODELS / "flow_model.pt")
    (MODELS / "flow_meta.json").write_text(json.dumps({
        "features": feats, "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
        "threshold": float(thr), "data_source": "synthetic", "split": split, "seed": seed}, indent=1))
    (REPORTS / "flow_metrics.json").write_text(json.dumps(rep, indent=1))
    if not quiet:
        for k, v in rep.items():
            if isinstance(v, dict) and "f1" in v:
                print(f"{k:30s} P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f} FPR={v['fpr']:.4f} PR-AUC={v['pr_auc']:.3f}")
        print("recall by attack type:", {k: round(v, 3) for k, v in rep.get("cnn_recall_by_attack_type", {}).items()})
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data"); ap.add_argument("--drop", default="timestamp,attack_type")
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(); train(a.data, a.drop, a.epochs, a.seed)
