"""Regression heads that sit on the frozen ViT's output. Each takes (z, facts, boost) and predicts the outcome.

z is the image representation, facts are the encoded side facts without the boost, and t is the boost (0 or 1).
"""

import torch
from torch import nn

HIDDEN = 128


def mlp(sizes: list[int]) -> nn.Sequential:
    """Linear layers with GELU between them, and no activation after the last one."""
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(nn.GELU())
    return nn.Sequential(*layers)


class SLearner(nn.Module):
    """One MLP on [z, facts, t]. The boost is just another input."""

    def __init__(self, z_dim: int, f_dim: int) -> None:
        super().__init__()
        self.net = mlp([z_dim + f_dim + 1, HIDDEN, HIDDEN, 1])

    def forward(self, z: torch.Tensor, f: torch.Tensor, t: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"y": self.net(torch.cat([z, f, t[:, None]], dim=1)).squeeze(1)}


class TARNet(nn.Module):
    """A shared trunk on [z, facts], then one output head for t = 0 and one for t = 1 (Shalit et al., 2017)."""

    def __init__(self, z_dim: int, f_dim: int) -> None:
        super().__init__()
        self.trunk = nn.Sequential(mlp([z_dim + f_dim, HIDDEN, HIDDEN]), nn.GELU())
        self.head0 = mlp([HIDDEN, HIDDEN // 2, 1])
        self.head1 = mlp([HIDDEN, HIDDEN // 2, 1])

    def represent(self, z: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        return self.trunk(torch.cat([z, f], dim=1))

    def outcome(self, rep: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.where(t > 0.5, self.head1(rep).squeeze(1), self.head0(rep).squeeze(1))

    def forward(self, z: torch.Tensor, f: torch.Tensor, t: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"y": self.outcome(self.represent(z, f), t)}


class DragonNet(TARNet):
    """TARNet plus a head that predicts P(t = 1) and a targeted-regularization term (Shi et al., 2019)."""

    def __init__(self, z_dim: int, f_dim: int) -> None:
        super().__init__(z_dim, f_dim)
        self.propensity = nn.Linear(HIDDEN, 1)
        self.epsilon = nn.Parameter(torch.zeros(1))

    def forward(self, z: torch.Tensor, f: torch.Tensor, t: torch.Tensor) -> dict[str, torch.Tensor]:
        rep = self.represent(z, f)
        return {"y": self.outcome(rep, t), "propensity_logit": self.propensity(rep).squeeze(1)}


class FiLMHead(nn.Module):
    """An MLP on [facts, t] whose hidden units are scaled and shifted by the image (Perez et al., 2018).

    This builds in the idea of the post: the image decides how much each side fact matters.
    """

    def __init__(self, z_dim: int, f_dim: int) -> None:
        super().__init__()
        self.inp = nn.Linear(f_dim + 1, HIDDEN)
        self.mid = nn.Linear(HIDDEN, HIDDEN)
        self.out = nn.Linear(HIDDEN, 1)
        self.film = mlp([max(z_dim, 1), HIDDEN, 4 * HIDDEN])
        self.z_dim = z_dim
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

    def forward(self, z: torch.Tensor, f: torch.Tensor, t: torch.Tensor) -> dict[str, torch.Tensor]:
        z = z if self.z_dim else torch.zeros(len(f), 1, device=f.device)
        g1, b1, g2, b2 = self.film(z).chunk(4, dim=1)
        h = nn.functional.gelu(self.inp(torch.cat([f, t[:, None]], dim=1)) * (1 + g1) + b1)
        h = nn.functional.gelu(self.mid(h) * (1 + g2) + b2)
        return {"y": self.out(h).squeeze(1)}


HEADS = {"slearner": SLearner, "tarnet": TARNet, "dragonnet": DragonNet, "film": FiLMHead}
