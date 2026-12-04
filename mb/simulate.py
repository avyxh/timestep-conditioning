"""Müller-Brown data generation (ITO, Appendix B.1). Writes data/mb.h5.

python -m mb.simulate
"""
import h5py
import numpy as np

# from the paper (Appendix B.1, Eqs. 18-20)
A    = np.array([-200., -100., -170., 15.])
a    = np.array([-1., -1., -6.5, 0.7])
b    = np.array([0., 0., 11., 0.6])
c    = np.array([-10., -10., -6.5, 0.7])
XBAR = np.array([1., 0., -0.5, -1.])
YBAR = np.array([0., 0.5, 1.5, 1.])

N_TRAJ     = 32
N_STEPS    = 100_000
BURN_IN    = 1_000
SAVE_EVERY = 10
X_RANGE    = (-1.5, 1.2)
Y_RANGE    = (-0.2, 2.0)

# not given in the paper
GAMMA = 1.0          # friction
H     = 1e-4         # Euler-Maruyama step (tau in Eq. 2)
BETA  = 1 / 450      # per-step noise variance = 30 H, i.e. effective kT = 15
D     = 1.0 / (GAMMA * BETA)


def potential(x, y):
    dx = x[..., None] - XBAR
    dy = y[..., None] - YBAR
    return (A * np.exp(a * dx**2 + b * dx * dy + c * dy**2)).sum(-1)


def grad_potential(x, y):
    dx = x[..., None] - XBAR
    dy = y[..., None] - YBAR
    e = A * np.exp(a * dx**2 + b * dx * dy + c * dy**2)
    return (e * (2 * a * dx + b * dy)).sum(-1), (e * (b * dx + 2 * c * dy)).sum(-1)


def simulate(n_traj, seed):
    """Eq. (2): x_{t+tau} ~ N(x_t - tau grad U / gamma, tau sqrt(2D) I). Returns (n_traj, n_frames, 2)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(*X_RANGE, size=n_traj)
    y = rng.uniform(*Y_RANGE, size=n_traj)
    noise_std = np.sqrt(H * np.sqrt(2.0 * D))
    frames = []
    for step in range(N_STEPS):
        gx, gy = grad_potential(x, y)
        x = x - (H / GAMMA) * gx + noise_std * rng.standard_normal(n_traj)
        y = y - (H / GAMMA) * gy + noise_std * rng.standard_normal(n_traj)
        if step >= BURN_IN and (step - BURN_IN) % SAVE_EVERY == 0:
            frames.append(np.stack([x, y], axis=-1))
    return np.stack(frames, axis=1)


if __name__ == "__main__":
    with h5py.File("data/mb.h5", "w") as f:
        for split, seed in [("train", 0), ("test", 1)]:
            traj = simulate(N_TRAJ, seed)
            assert np.isfinite(traj).all()
            f.create_dataset(split, data=traj)
            print(split, traj.shape)
        f.attrs.update(gamma=GAMMA, h=H, beta=BETA, save_every=SAVE_EVERY,
                       burn_in=BURN_IN, n_steps=N_STEPS)
