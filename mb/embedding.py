"""Time embeddings. Ablations go here: add a class and register it in EMBEDDINGS."""
import math

import torch
from torch import nn


class Sinusoidal(nn.Module):
    """ITO's PositionalEncoder (ito/model/embedding.py): cos/sin(x / length * r * pi), r = 0..dim/2-1."""

    def __init__(self, dim, length):
        super().__init__()
        self.register_buffer("freqs", torch.arange(dim // 2) * math.pi / length)
        self.dim = dim

    def forward(self, x):                       # x: (B,) -> (B, dim)
        arg = x.float()[:, None] * self.freqs
        return torch.stack([arg.cos(), arg.sin()], -1).flatten(1)


EMBEDDINGS = {"sinusoidal": Sinusoidal}
