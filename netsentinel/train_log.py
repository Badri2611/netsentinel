"""Train + calibrate + evaluate the log anomaly model.

Protocol: chronological 60/20/20 split. Parser and model are fit on BENIGN training lines only
(a clean baseline period); the alert threshold is the 99th percentile of benign validation
window scores; metrics are reported on the untouched test split.
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest

from .config import MASK, MODELS, N_SPECIAL, PAD, REPORTS, SEED, SEQ_LEN, TOPK, DATA
from .logscore import burst_counts, default_unk_nll, encode, make_windows, position_nll, window_score
from .metrics import binary_report
from .models import LogTransformer
from .parser import STATE_PATH, LogParser


def bag_of_events(windows: np.ndarray, vocab_size: int) -> np.ndarray:
    out = np.zeros((len(windows), vocab_size))
    for i, w in enumerate(windows):
        out[i] = np.bincount(w, minlength=vocab_size)[:vocab_size]
    return out


def train(data=None, epochs=25, seed=SEED, quiet=False):
    torch.manual_seed(seed); np.random.seed(seed)
    df = pd.read_csv(data or DATA / "logs.csv")
    label = df["label"].to_numpy() if "label" in df else np.zeros(len(df), int)
    msgs = df["message"].astype(str).tolist()
    n = len(df); a, b = int(.6 * n), int(.8 * n)
    spl = {"train": (0, a), "val": (a, b), "test": (b, n)}

    # 1) parser: fit on benign training lines only, persist state
    MODELS.mkdir(exist_ok=True)
    if STATE_PATH.exists(): STATE_PATH.unlink()
    parser = LogParser(STATE_PATH)
    parser.fit([m for m, l in zip(msgs[:a], label[:a]) if l == 0]); parser.save()
    templates = parser.templates()
    vocab = {str(cid): N_SPECIAL + i for i, cid in enumerate(sorted(templates))}
    V = N_SPECIAL + len(vocab)
    unk_nll = default_unk_nll(V)
    if not quiet: print(f"parser: {len(templates)} templates, vocab={V}")

    tok = {k: encode(parser, vocab, msgs[s:e]) for k, (s, e) in spl.items()}
    lab = {k: label[s:e] for k, (s, e) in spl.items()}
    Xtr, ytr = make_windows(tok["train"], lab["train"], SEQ_LEN, 4)
    Xtr = Xtr[ytr == 0]
    # truncated copies so the model also sees short, right-padded inputs (as the API allows)
    rng = np.random.default_rng(seed)
    short = Xtr[rng.choice(len(Xtr), size=len(Xtr) // 4, replace=False)].copy()
    for row in short: row[rng.integers(4, SEQ_LEN):] = PAD
    Xtr = torch.tensor(np.concatenate([Xtr, short]))

    # 2) masked-event training
    model = LogTransformer(V, SEQ_LEN)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(Xtr)); losses = []
        for idx in perm.split(64):
            x = Xtr[idx]; valid = x != PAD
            mask = (torch.rand(x.shape) < 0.15) & valid
            empty = ~mask.any(1)
            if empty.any():  # guarantee >=1 masked position per row
                pick = (torch.rand(x.shape) * valid).argmax(1)
                mask[empty, pick[empty]] = True
            inp = x.clone(); inp[mask] = MASK
            loss = torch.nn.functional.cross_entropy(model(inp)[mask], x[mask])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            losses.append(loss.item())
        if not quiet and (ep % 5 == 4 or ep == 0): print(f"  epoch {ep + 1:>2}: loss={np.mean(losses):.4f}")

    # 3) calibrate threshold on BENIGN validation windows (99th percentile score)
    Xv, yv = make_windows(tok["val"], lab["val"], SEQ_LEN, SEQ_LEN // 2)
    sv = window_score(position_nll(model, torch.tensor(Xv), unk_nll))
    threshold = float(np.percentile(sv[yv == 0], 99))
    # rate-based companion signal: repetition of one known template (catches brute-force bursts that a
    # sequence model finds "predictable"). Threshold = just above the largest benign validation burst.
    burst_thr = int(burst_counts(Xv[yv == 0], V).max()) + 1

    # 4) evaluate on the untouched test split (+ Isolation Forest baseline on event counts)
    Xt, yt = make_windows(tok["test"], lab["test"], SEQ_LEN, SEQ_LEN // 2)
    st = window_score(position_nll(model, torch.tensor(Xt), unk_nll))
    bt = burst_counts(Xt, V)
    rep = {"hybrid_transformer_plus_burst_rule": binary_report(yt, np.maximum(st / threshold, bt / burst_thr), 1.0),
           "log_transformer_only": binary_report(yt, st, threshold),
           "burst_rule_only": binary_report(yt, bt / burst_thr, 1.0)}
    Xb = make_windows(tok["train"], lab["train"], SEQ_LEN, 4)
    iso = IsolationForest(n_estimators=200, random_state=seed).fit(bag_of_events(Xb[0][Xb[1] == 0], V))
    f = lambda W: -iso.score_samples(bag_of_events(W, V))
    iso_thr = float(np.percentile(f(Xv[yv == 0]), 99))
    rep["isolation_forest_baseline"] = binary_report(yt, f(Xt), iso_thr)

    torch.save(model.state_dict(), MODELS / "log_model.pt")
    meta = {"vocab": vocab, "vocab_size": V, "seq_len": SEQ_LEN, "topk": TOPK, "unk_nll": unk_nll,
            "threshold": threshold, "burst_threshold": burst_thr, "templates": {str(k): v for k, v in templates.items()},
            "data_source": "synthetic", "split": "chronological 60/20/20", "seed": seed}
    (MODELS / "log_meta.json").write_text(json.dumps(meta, indent=1))
    REPORTS.mkdir(exist_ok=True)
    rep["_info"] = {"windows_test": int(len(yt)), "attack_windows_test": int(yt.sum()),
                    "threshold_rule": "model: 99th percentile of benign validation window scores; burst rule: 1 above max benign validation repeat count",
                    "data_source": "synthetic", "split": "chronological 60/20/20"}
    (REPORTS / "log_metrics.json").write_text(json.dumps(rep, indent=1))
    if not quiet:
        for k, v in rep.items():
            if k != "_info":
                print(f"{k:28s} P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f} FPR={v['fpr']:.3f} "
                      f"PR-AUC={v.get('pr_auc', float('nan')):.3f}")
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data"); ap.add_argument("--epochs", type=int, default=25); ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(); train(a.data, a.epochs, a.seed)
