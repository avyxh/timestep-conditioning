import os

import h5py
import matplotlib.pyplot as plt

traj = h5py.File("data/mb.h5", "r")["train"][:]   # (32, 9900, 2)

# statistics across trajectories at every frame
mean_t, var_t = traj.mean(0), traj.var(0)

# statistics of each trajectory over time, and its two halves
half = traj.shape[1] // 2
mean_traj = traj.mean(1)
first, second = traj[:, :half].mean(1), traj[:, half:].mean(1)

print("mean of each trajectory (x, y):\n", mean_traj.round(2))
print("variance of each trajectory (x, y):\n", traj.var(1).round(2))

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(mean_t, lw=0.5)
ax[0].set_title("mean across trajectories")
ax[1].plot(var_t, lw=0.5)
ax[1].set_title("variance across trajectories")
ax[2].scatter(first[:, 0], second[:, 0])
ax[2].plot([-1, 0], [-1, 0], "k--")
ax[2].set_title("mean x of each trajectory: first vs second half")

os.makedirs("runs", exist_ok=True)
plt.savefig("runs/stationarity.png", dpi=120)