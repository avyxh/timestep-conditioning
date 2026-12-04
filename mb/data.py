"""(x_t, x_{t+N}, N) pairs with ITO's stochastic lag (ito/data.py, StochasticLaggedDataset)."""
import h5py
import numpy as np
import torch


class LaggedPairs(torch.utils.data.Dataset):
    def __init__(self, path, split, max_lag=1000, fixed_lag=None):
        f = h5py.File(path, "r")
        train = f["train"][:]
        self.mean, self.std = train.mean((0, 1)), train.std()      # scaling from the train split
        self.trajs = (f[split][:] - self.mean) / self.std           # (n_traj, n_frames, 2)
        self.max_lag, self.fixed_lag = max_lag, fixed_lag
        n_traj, n_frames, _ = self.trajs.shape
        self.n_start = n_frames - max_lag                           # start frames per trajectory
        self.length = n_traj * self.n_start

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if self.fixed_lag:
            lag = self.fixed_lag
        else:                                                        # DisExp: floor(exp(U(0, ln N_max)))
            lag = int(np.floor(np.exp(np.random.uniform(0, np.log(self.max_lag)))))
        j, i = divmod(idx, self.n_start)
        x0, xt = self.trajs[j, i], self.trajs[j, i + lag]
        return torch.tensor(x0, dtype=torch.float32), torch.tensor(xt, dtype=torch.float32), lag
