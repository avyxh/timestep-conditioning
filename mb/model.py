"""MB-ITO noise predictor (ITO Fig. 2B): concat(x_0, noisy x_N, emb(N), emb(k)) -> MLP -> eps."""
import torch
from torch import nn

from mb.embedding import EMBEDDINGS


class MBITO(nn.Module):
    def __init__(self, lag_emb="sinusoidal", emb_dim=32, hidden=32, n_layers=5,
                 max_lag=1000, diff_steps=1000):
        super().__init__()
        self.lag_emb = EMBEDDINGS[lag_emb](emb_dim, max_lag)
        self.diff_emb = EMBEDDINGS["sinusoidal"](emb_dim, diff_steps)
        dims = [4 + 2 * emb_dim] + [hidden] * (n_layers - 1) + [2]
        layers = []
        for i in range(n_layers):
            layers += [nn.Linear(dims[i], dims[i + 1]), nn.SiLU()]
        self.mlp = nn.Sequential(*layers[:-1])               # no activation after the last layer

    def forward(self, x_noisy, x0, lag, k):
        return self.mlp(torch.cat([x0, x_noisy, self.lag_emb(lag), self.diff_emb(k)], -1))
