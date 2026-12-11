"""Inference engine shared by the API, the tests and any script."""
import json
import math

import numpy as np
import torch

from .config import MODELS, PAD, SEQ_LEN
from .logscore import burst_counts, encode, position_nll, window_score
from .models import FlowCNN, LogTransformer
from .parser import STATE_PATH, LogParser
from .train_flow import slog


def log_severity(ratio: float) -> str:
    return "high" if ratio >= 1.5 else "medium" if ratio >= 1.2 else "low" if ratio >= 1.0 else "normal"


def flow_severity(p: float, thr: float) -> str:
    return "normal" if p < thr else "high" if p >= 0.98 else "medium" if p >= 0.9 else "low"


class Detector:
    def __init__(self, models_dir=MODELS):
        d = models_dir
        self.log_meta = json.loads((d / "log_meta.json").read_text())
        self.flow_meta = json.loads((d / "flow_meta.json").read_text())
        self.parser = LogParser(STATE_PATH if models_dir == MODELS else d / "drain_state.bin")
        self.log_model = LogTransformer(self.log_meta["vocab_size"], self.log_meta["seq_len"])
        self.log_model.load_state_dict(torch.load(d / "log_model.pt", map_location="cpu", weights_only=True))
        self.log_model.eval()
        self.flow_model = FlowCNN(len(self.flow_meta["features"]))
        self.flow_model.load_state_dict(torch.load(d / "flow_model.pt", map_location="cpu", weights_only=True))
        self.flow_model.eval()
        self.features = self.flow_meta["features"]
        self._mean = np.array(self.flow_meta["mean"]); self._scale = np.array(self.flow_meta["scale"])

    # ------------------------------------------------------------------ logs
    def detect_log(self, messages: list[str]) -> dict:
        if not messages:
            raise ValueError("messages must not be empty")
        meta, L = self.log_meta, self.log_meta["seq_len"]
        tokens = encode(self.parser, meta["vocab"], messages)
        n = len(tokens)
        starts = [0] if n <= L else list(range(0, n - L + 1, L // 2))
        if n > L and starts[-1] != n - L:
            starts.append(n - L)
        windows = np.full((len(starts), L), PAD, dtype=np.int64)
        for r, s in enumerate(starts):
            chunk = tokens[s:s + L]; windows[r, :len(chunk)] = chunk
        nll = position_nll(self.log_model, torch.tensor(windows), meta["unk_nll"])
        scores = window_score(nll, meta["topk"])
        per_line = np.full(n, np.nan)
        for r, s in enumerate(starts):
            for j in range(min(L, n - s)):
                v = float(nll[r, j]); per_line[s + j] = v if np.isnan(per_line[s + j]) else max(per_line[s + j], v)
        score, thr = float(scores.max()), float(meta["threshold"])
        bthr = int(meta["burst_threshold"])
        counts = burst_counts(windows, meta["vocab_size"]); burst = int(counts.max())
        by_model, by_burst = score >= thr, burst >= bthr
        is_anom = by_model or by_burst
        ratio = max(score / thr, burst / bthr)
        # template that is repeating (for explanations / line flagging)
        rep_tok = None
        if by_burst:
            toks = np.array([t for t in tokens if t >= 3]); rep_tok = int(np.bincount(toks).argmax())
        lines = []
        for i, (m, tk) in enumerate(zip(messages, tokens)):
            cid = self.parser.match(m)
            lines.append({"index": i, "message": m, "surprise": round(float(per_line[i]), 3),
                          "unseen_template": tk == 1, "template": meta["templates"].get(str(cid)) if cid else None,
                          "flagged": bool((by_model and per_line[i] >= thr) or (by_burst and tk == rep_tok))})
        return {"is_anomaly": bool(is_anom), "score": round(score, 4), "threshold": round(thr, 4),
                "severity": log_severity(ratio), "burst": burst, "burst_threshold": bthr,
                "reason": "model+burst" if by_model and by_burst else "model" if by_model else "burst" if by_burst else "none",
                "n_lines": n, "n_unseen_templates": int(sum(t == 1 for t in tokens)),
                "lines": lines}

    # ----------------------------------------------------------------- flows
    def _vector(self, features) -> np.ndarray:
        if isinstance(features, dict):
            missing = [f for f in self.features if f not in features]
            if missing:
                raise ValueError(f"missing features: {missing}")
            vec = [features[f] for f in self.features]
        else:
            if len(features) != len(self.features):
                raise ValueError(f"expected {len(self.features)} features {self.features}, got {len(features)}")
            vec = list(features)
        arr = np.asarray(vec, dtype=float)
        if not np.isfinite(arr).all():
            raise ValueError("features must be finite numbers")
        return arr

    @torch.no_grad()
    def detect_flow(self, features) -> dict:
        x = self._vector(features)
        z = (slog(x) - self._mean) / self._scale
        p = float(torch.sigmoid(self.flow_model(torch.tensor(z, dtype=torch.float32).unsqueeze(0)))[0])
        thr = float(self.flow_meta["threshold"])
        top = np.argsort(-np.abs(z))[:3]
        return {"is_anomaly": p >= thr, "probability": round(p, 4), "threshold": round(thr, 4),
                "severity": flow_severity(p, thr),
                "features": dict(zip(self.features, x.tolist())),
                "top_features": [{"feature": self.features[i], "z_score": round(float(z[i]), 2)} for i in top]}
