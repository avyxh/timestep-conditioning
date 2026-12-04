"""Train MB-ITO.

python -m mb.train --name stochastic
python -m mb.train --name fixed10  --fixed_lag 10
python -m mb.train --name fixed100 --fixed_lag 100
"""
import argparse
import json
import os

import torch

from mb.data import LaggedPairs
from mb.ddpm import DDPM
from mb.model import MBITO

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--data", default="data/mb.h5")
p.add_argument("--lag_emb", default="sinusoidal")
p.add_argument("--fixed_lag", type=int, default=None)
p.add_argument("--max_lag", type=int, default=1000)
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--batch_size", type=int, default=128)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

torch.manual_seed(args.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"
out = f"runs/{args.name}"
os.makedirs(out, exist_ok=True)
json.dump(vars(args), open(f"{out}/args.json", "w"), indent=2)

data = LaggedPairs(args.data, "train", args.max_lag, args.fixed_lag)
loader = torch.utils.data.DataLoader(data, batch_size=args.batch_size, shuffle=True, num_workers=2)
model = MBITO(args.lag_emb, max_lag=args.max_lag).to(device)
ddpm = DDPM(device=device)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

for epoch in range(args.epochs):
    total = 0.0
    for x0, xt, lag in loader:
        loss = ddpm.loss(model, x0.to(device), xt.to(device), lag.to(device))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += loss.item()
    sched.step()
    print(f"epoch {epoch}  loss {total / len(loader):.4f}", flush=True)
    torch.save(model.state_dict(), f"{out}/model.pt")
