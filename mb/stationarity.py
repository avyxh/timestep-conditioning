"""Is the data statistically stationary? Writes runs/stationarity.png and prints a summary.

python -m mb.stationarity
"""
import h5py
import matplotlib.pyplot as plt
import numpy as np

from mb.simulate import potential

KT_EFF = 15.0                                         # see BETA in simulate.py
MINIMA = np.array([[-0.558, 1.442], [0.623, 0.028], [-0.050, 0.467]])   # wells A, B, I

traj = h5py.File("data/mb.h5", "r")["train"][:]      # (n_traj, n_frames, 2)
n_traj, n_frames, _ = traj.shape

# 1. ensemble statistics: at every frame, mean and variance across the trajectories
ens_mean, ens_var = traj.mean(0), traj.var(0)         # (n_frames, 2)

# 2. per-trajectory statistics: time average of each trajectory, first vs second half
half = n_frames // 2
traj_mean = traj.mean(1)                              # (n_traj, 2)
first, second = traj[:, :half].mean(1), traj[:, half:].mean(1)

# 3. fraction of time in each well, per trajectory and vs exact Boltzmann
def well_fractions(points):
    d = np.linalg.norm(points[..., None, :] - MINIMA, axis=-1)
    return np.stack([((d.argmin(-1) == i) & (d.min(-1) < 0.35)).mean(-1) for i in range(3)], -1)

X, Y = np.meshgrid(np.linspace(-2.5, 1.5, 800), np.linspace(-1, 2.5, 800), indexing="ij")
w = np.exp(-(potential(X, Y) - potential(X, Y).min()) / KT_EFF)
grid = np.stack([X, Y], -1)
d = np.linalg.norm(grid[..., None, :] - MINIMA, axis=-1)
boltz = [w[(d.argmin(-1) == i) & (d.min(-1) < 0.35)].sum() / w.sum() for i in range(3)]

print("Boltzmann well fractions A,B,I:", np.round(boltz, 3))
print("data (all)    well fractions:", np.round(well_fractions(traj.reshape(-1, 2)), 3))
print("data, first half / second half:", np.round(well_fractions(traj[:, :half].reshape(-1, 2)), 3),
      np.round(well_fractions(traj[:, half:].reshape(-1, 2)), 3))
print("spread of per-trajectory means (std over trajectories):", np.round(traj_mean.std(0), 3))

fig, ax = plt.subplots(2, 2, figsize=(11, 7))
for k, name in enumerate("xy"):
    ax[0, 0].plot(ens_mean[:, k], lw=0.5, label=f"mean {name}")
    ax[0, 1].plot(ens_var[:, k], lw=0.5, label=f"var {name}")
ax[0, 0].set_title(f"mean across {n_traj} trajectories, per frame"); ax[0, 0].legend()
ax[0, 1].set_title("variance across trajectories, per frame"); ax[0, 1].legend()
ax[1, 0].scatter(first[:, 0], second[:, 0], s=12)
ax[1, 0].plot([-1, 1], [-1, 1], "k--", lw=0.5)
ax[1, 0].set_title("per-trajectory mean x: first half vs second half")
ax[1, 0].set_xlabel("first half"); ax[1, 0].set_ylabel("second half")
frac = well_fractions(traj)                           # (n_traj, 3)
ax[1, 1].bar(np.arange(n_traj), frac[:, 0], label="A")
ax[1, 1].bar(np.arange(n_traj), frac[:, 1], bottom=frac[:, 0], label="B")
ax[1, 1].axhline(boltz[0], color="k", lw=0.8, ls="--")
ax[1, 1].set_title("time in well A / B per trajectory (dashed: Boltzmann A)"); ax[1, 1].legend()
ax[1, 1].set_xlabel("trajectory")
plt.tight_layout()
plt.savefig("runs/stationarity.png", dpi=120)
