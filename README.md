# Timestep conditioning

Minimal reproduction of ITO's Müller–Brown experiment
([Schreiner et al., 2023](https://arxiv.org/abs/2305.18046), [code](https://github.com/olsson-group/ito)),
as a base for time-embedding ablations.

```
pip install -r requirements.txt
python -m mb.simulate                                   # data/mb.h5: train, test (32, 9900, 2)
python -m mb.stationarity                               # runs/stationarity.png
python -m mb.train --name stochastic                    # stochastic lag (DisExp)
python -m mb.train --name fixed10  --fixed_lag 10
python -m mb.train --name fixed100 --fixed_lag 100
python -m mb.evaluate --name stochastic --lag 10        # VAMP-2 gap
python -m mb.evaluate --name stochastic --lag 100
```

| File | What it is |
|---|---|
| `mb/simulate.py` | Müller–Brown potential and Euler–Maruyama simulation (Appendix B.1, Eq. 2) |
| `mb/stationarity.py` | per-frame mean/variance across trajectories, per-trajectory comparison, well occupancy vs Boltzmann |
| `mb/data.py` | (x_t, x_{t+N}, N) pairs with DisExp lag sampling |
| `mb/embedding.py` | time embeddings; **add ablations here** and register them in `EMBEDDINGS` |
| `mb/model.py` | MB-ITO (Fig. 2B): concat(x_0, noisy target, emb(N), emb(k)) → 5-layer MLP, width 32 |
| `mb/ddpm.py` | sigmoidal β schedule, ε-prediction loss, ancestral sampler, following `ito/model/ddpm.py` |
| `mb/train.py`, `mb/evaluate.py` | training and the VAMP-2 gap |

To add an ablation: write a module with signature `(dim, length)` whose forward maps a `(B,)` lag tensor to `(B, dim)`,
add it to `EMBEDDINGS`, and train with `--lag_emb <name>`.

## Choices not specified by the paper
- γ = 1, step 1e-4, β = 1/450 (effective kT = 15).
- Coordinates standardized with the train mean and one scalar std.
- Training length (`--epochs 20`, cosine schedule over all epochs).
- VAMP-2 features: one-hot k-means, 100 clusters fit on the train frames. Absolute gaps depend on this, so compare orderings, not numbers.
