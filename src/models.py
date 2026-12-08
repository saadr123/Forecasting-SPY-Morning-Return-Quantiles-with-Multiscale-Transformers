"""The two Transformers.

They share everything except the front end. STQM projects the 18 raw
features straight into the encoder. MTQM first runs three parallel
convolutions over the same window at 3-, 5- and 15-minute widths. That
single difference is what the project set out to test, so nothing else
about the two models is allowed to vary.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

D_MODEL = 64
NUM_HEADS = 4
FF_DIM = 128
DROPOUT = 0.1
SEQ_LEN = 30
N_FEATURES = 18
N_OUTPUTS = 9          # 3 horizons x 3 quantiles
CONV_KERNELS = (3, 5, 15)
CONV_CHANNELS = 16     # per kernel, concatenated to 48


class EncoderBlock(nn.Module):
    """One Transformer encoder layer.

    Attention is bidirectional. No causal mask is applied, and none is
    wanted: the whole 30-minute window is already observed at 10:00 and
    every target lies outside it, so there is no future to hide.
    """

    def __init__(self, d_model=D_MODEL, num_heads=NUM_HEADS,
                 ff_dim=FF_DIM, dropout=DROPOUT):
        super().__init__()
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            self.encoder_layer, num_layers=1
        )

    def forward(self, x):
        return self.transformer_encoder(x)


def ordered_quantiles(raw: torch.Tensor) -> torch.Tensor:
    """Force the three predictions per horizon into increasing order.

    The head emits a free 10th percentile and two gaps. Passing the gaps
    through softplus makes them positive, so the 50th can never fall
    below the 10th and the 90th can never fall below the 50th. Without
    this the quantiles can cross and the interval stops being readable.
    """
    raw = raw.view(-1, 3, 3)
    low = raw[..., :1]
    gaps = F.softplus(raw[..., 1:])
    return torch.cat([low, low + torch.cumsum(gaps, dim=-1)], dim=-1)


class STQM(nn.Module):
    """Standard Transformer Quantile Model."""

    def __init__(self):
        super().__init__()
        self.feature_projection = nn.Linear(N_FEATURES, D_MODEL)
        self.pos_embedding = nn.Embedding(SEQ_LEN, D_MODEL)
        self.enc_layer1 = EncoderBlock()
        self.enc_layer2 = EncoderBlock()
        self.head = nn.Linear(D_MODEL, N_OUTPUTS)

    def forward(self, x):
        # x: (batch, 30, 18)
        batch_size, seq_len, _ = x.shape
        x = self.feature_projection(x)

        positions = torch.arange(seq_len, device=x.device)
        positions = positions.unsqueeze(0).expand(batch_size, -1)
        x = x + self.pos_embedding(positions)

        x = self.enc_layer1(x)
        x = self.enc_layer2(x)

        x = x.mean(dim=1)          # mean pool over the 30 minutes
        return ordered_quantiles(self.head(x))


class MTQM(nn.Module):
    """Multiscale Transformer Quantile Model.

    Padding is kernel_size // 2 with stride 1, which preserves all 30 time
    steps, so the encoder sees a sequence of the same length as STQM's.
    """

    def __init__(self):
        super().__init__()
        self.conv3 = nn.Conv1d(N_FEATURES, CONV_CHANNELS, 3, padding=1)
        self.conv5 = nn.Conv1d(N_FEATURES, CONV_CHANNELS, 5, padding=2)
        self.conv15 = nn.Conv1d(N_FEATURES, CONV_CHANNELS, 15, padding=7)

        self.feature_projection = nn.Linear(
            CONV_CHANNELS * len(CONV_KERNELS), D_MODEL
        )
        self.pos_embedding = nn.Embedding(SEQ_LEN, D_MODEL)
        self.enc_layer1 = EncoderBlock()
        self.enc_layer2 = EncoderBlock()
        self.head = nn.Linear(D_MODEL, N_OUTPUTS)

    def forward(self, x):
        # Conv1d wants (batch, channels, length)
        x_conv = x.permute(0, 2, 1)

        out3 = self.conv3(x_conv).permute(0, 2, 1)
        out5 = self.conv5(x_conv).permute(0, 2, 1)
        out15 = self.conv15(x_conv).permute(0, 2, 1)

        x = self.feature_projection(torch.cat([out3, out5, out15], dim=-1))

        batch_size, seq_len, _ = x.shape
        positions = torch.arange(seq_len, device=x.device)
        positions = positions.unsqueeze(0).expand(batch_size, -1)
        x = x + self.pos_embedding(positions)

        x = self.enc_layer1(x)
        x = self.enc_layer2(x)

        x = x.mean(dim=1)
        return ordered_quantiles(self.head(x))


MODEL_CLASSES = {
    "standard transformer": STQM,
    "multiscale transformer": MTQM,
}


def count_parameters(model: nn.Module) -> int:
    """Used to confirm the multiscale model is not the smaller of the two."""
    return sum(p.numel() for p in model.parameters())
