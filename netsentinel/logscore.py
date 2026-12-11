"""Windowing + masked-event scoring shared by training, evaluation and the live detector."""
import math

import numpy as np
import torch
import torch.nn.functional as F

from .config import MASK, N_SPECIAL, PAD, TOPK, UNK


def encode(parser, vocab: dict, messages) -> list[int]:
    """Message -> token id. `vocab` maps str(cluster_id) -> token. Unseen templates -> UNK."""
    out = []
    for m in messages:
        cid = parser.match(m)
        out.append(vocab.get(str(cid), UNK) if cid is not None else UNK)
    return out


def make_windows(tokens, labels, length, stride):
    tokens, labels = np.asarray(tokens), np.asarray(labels)
    xs, ys = [], []
    for s in range(0, max(len(tokens) - length + 1, 0), stride):
        xs.append(tokens[s:s + length]); ys.append(int(labels[s:s + length].max()))
    return np.array(xs, dtype=np.int64).reshape(-1, length), np.array(ys, dtype=int)


@torch.no_grad()
def position_nll(model, windows: torch.Tensor, unk_nll: float, chunk: int = 512) -> torch.Tensor:
    """Surprise (negative log-likelihood) of every event given the rest of its window.
    PAD positions -> NaN, UNK (unseen template) positions -> `unk_nll`."""
    model.eval()
    outs = []
    for part in windows.split(chunk):
        B, L = part.shape
        nll = torch.full((B, L), float("nan"))
        for i in range(L):
            masked = part.clone(); masked[:, i] = MASK
            logits = model(masked)[:, i, :]
            nll[:, i] = F.cross_entropy(logits, part[:, i], reduction="none")
        nll[part == UNK] = unk_nll
        nll[part == PAD] = float("nan")
        outs.append(nll)
    return torch.cat(outs)


def window_score(nll: torch.Tensor, k: int = TOPK) -> np.ndarray:
    """Mean of the k most surprising events per window (NaNs ignored)."""
    arr = nll.numpy()
    scores = np.zeros(len(arr))
    for r, row in enumerate(arr):
        v = np.sort(row[~np.isnan(row)])[::-1]
        scores[r] = v[:k].mean() if len(v) else 0.0
    return scores


def default_unk_nll(vocab_size: int) -> float:
    return math.log(vocab_size) + 2.0


def burst_counts(windows: np.ndarray, vocab_size: int) -> np.ndarray:
    """Largest number of times one known template repeats inside a window (rate-based signal)."""
    out = np.zeros(len(windows), dtype=int)
    for i, w in enumerate(windows):
        c = np.bincount(w[w >= N_SPECIAL], minlength=vocab_size)
        out[i] = c.max() if len(c) else 0
    return out
