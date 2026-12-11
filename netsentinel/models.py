import torch
from torch import nn

from .config import PAD


class LogTransformer(nn.Module):
    """Small masked-event Transformer: predict a hidden event from its neighbours."""

    def __init__(self, vocab_size: int, max_len: int = 16, d_model: int = 64, nhead: int = 4, layers: int = 2):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.position = nn.Embedding(max_len, d_model)
        enc = nn.TransformerEncoderLayer(d_model, nhead, 4 * d_model, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        pos = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        h = self.embedding(x) + self.position(pos)
        return self.head(self.encoder(h, src_key_padding_mask=(x == PAD)))


class FlowCNN(nn.Module):
    """1D-CNN over the (scaled) flow feature vector -> attack logit."""

    def __init__(self, n_features: int):
        super().__init__()
        self.n_features = n_features
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveMaxPool1d(4), nn.Flatten(),
            nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.25), nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x.unsqueeze(1)).squeeze(1)
