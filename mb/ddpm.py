"""DDPM as in ITO (ito/model/ddpm.py, beta_schedule.py), including its indexing conventions."""
import torch


class DDPM:
    def __init__(self, steps=1000, device="cpu"):
        self.steps = steps
        self.betas = torch.sigmoid(torch.linspace(-8, -4, steps)).to(device)   # SigmoidalBetaScheduler
        self.alphas = 1 - self.betas
        # ITO: alpha_bars[t] = prod_{j < t} alphas[j], so alpha_bars[0] = 1
        self.alpha_bars = torch.cat([torch.ones(1, device=device), self.alphas.cumprod(0)[:-1]])

    def loss(self, model, x0, xt, lag):
        k = torch.randint(1, self.steps, (len(xt),), device=xt.device)        # t_diff in 1..T-1
        eps = torch.randn_like(xt)
        ab = self.alpha_bars[k][:, None]
        x_noisy = ab.sqrt() * xt + (1 - ab).sqrt() * eps
        return ((model(x_noisy, x0, lag, k) - eps) ** 2).sum(-1).mean()

    @torch.no_grad()
    def sample(self, model, x0, lag):
        """One sample of x_{t+N tau} per row of x0, all at the same lag."""
        x = torch.randn_like(x0)
        lag = torch.full((len(x0),), lag, device=x0.device)
        for t in range(self.steps - 1, 0, -1):
            k = torch.full((len(x0),), t, device=x0.device)
            eps_hat = model(x, x0, lag, k)
            x = (x - (1 - self.alphas[t]) / (1 - self.alpha_bars[t]).sqrt() * eps_hat) / self.alphas[t].sqrt()
            x = x + self.betas[t].sqrt() * torch.randn_like(x)
        return x
