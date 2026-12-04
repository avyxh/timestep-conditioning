"""VAMP-2 gap (ITO Table 1): VAMP-2 of model transitions minus VAMP-2 of true test transitions.

python -m mb.evaluate --name stochastic --lag 10
"""
import argparse
import json

import numpy as np
import torch
from sklearn.cluster import KMeans

from mb.data import LaggedPairs
from mb.ddpm import DDPM
from mb.model import MBITO


def vamp2(f0, f1, eps=1e-6):
    """Squared Frobenius norm of the whitened cross-covariance of mean-free features."""
    f0, f1 = f0 - f0.mean(0), f1 - f1.mean(0)

    def inv_sqrt(c):
        w, v = np.linalg.eigh(c)
        keep = w > eps
        return v[:, keep] @ np.diag(w[keep] ** -0.5) @ v[:, keep].T

    n = len(f0)
    k = inv_sqrt(f0.T @ f0 / n) @ (f0.T @ f1 / n) @ inv_sqrt(f1.T @ f1 / n)
    return (k ** 2).sum()


p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--lag", type=int, required=True)
p.add_argument("--n_samples", type=int, default=250_000)
p.add_argument("--n_clusters", type=int, default=100)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

rng = np.random.default_rng(args.seed)
torch.manual_seed(args.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"
train_args = json.load(open(f"runs/{args.name}/args.json"))
model = MBITO(train_args["lag_emb"], max_lag=train_args["max_lag"]).to(device)
model.load_state_dict(torch.load(f"runs/{args.name}/model.pt", map_location=device))

train = LaggedPairs(train_args["data"], "train", train_args["max_lag"])
test = LaggedPairs(train_args["data"], "test", train_args["max_lag"])

# features: one-hot k-means cluster membership, clusters fit on train frames
kmeans = KMeans(args.n_clusters, random_state=0, n_init=1).fit(train.trajs.reshape(-1, 2))
onehot = lambda x: np.eye(args.n_clusters)[kmeans.predict(np.asarray(x, dtype=np.float64))]

# reference: true (x_t, x_{t+lag}) pairs from the test set
n_traj, n_frames, _ = test.trajs.shape
j = rng.integers(n_traj, size=args.n_samples)
i = rng.integers(n_frames - args.lag, size=args.n_samples)
x0, xt = test.trajs[j, i], test.trajs[j, i + args.lag]

# model: one sample of x_{t+lag} from each of the same starting points
x0_t = torch.tensor(x0, dtype=torch.float32, device=device)
xs = torch.cat([DDPM(device=device).sample(model, chunk, args.lag)
                for chunk in x0_t.split(50_000)]).cpu().numpy()

ref, mod = vamp2(onehot(x0), onehot(xt)), vamp2(onehot(x0), onehot(xs))
print(f"lag {args.lag}: VAMP2 reference {ref:.4f}  model {mod:.4f}  gap {mod - ref:.4f}")
