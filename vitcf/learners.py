"""Learners with one interface: fit on rows, then predict the outcome of each row under any side facts.

predict_members returns one prediction per ensemble member, shape (members, n), so the caller can
compute effects per member and get an uncertainty band from their spread.
"""

import copy
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn

from vitcf import scm
from vitcf.dataset import Rows, encode_facts
from vitcf.errors import ConfigError
from vitcf.heads import HEADS


@dataclass(frozen=True)
class TrainSettings:
    """Optimizer and stopping rule for the neural heads."""

    members: int = 5
    max_epochs: int = 150
    patience: int = 15
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-4
    dragon_alpha: float = 1.0  # weight of the propensity loss
    dragon_beta: float = 1.0  # weight of the targeted-regularization loss

    def smoke(self) -> "TrainSettings":
        return TrainSettings(members=2, max_epochs=3, patience=2)


class NeuralLearner:
    """A deep ensemble of one head type. Each member has its own seed for init and batch order."""

    def __init__(self, kind: str, settings: TrainSettings, device: torch.device, seed: int = 0) -> None:
        if kind not in HEADS:
            raise ConfigError(f"unknown head '{kind}', choose from {list(HEADS)}")
        self.kind, self.settings, self.device, self.seed = kind, settings, device, seed
        self.models: list[nn.Module] = []
        self.epochs_trained: list[int] = []

    def _tensors(self, rows: Rows, facts: scm.SideFacts | None = None) -> tuple[torch.Tensor, ...]:
        facts = rows.facts if facts is None else facts
        to = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=self.device)  # noqa: E731
        return to(rows.z), to(encode_facts(facts)), to(facts.boost)

    def _loss(self, model: nn.Module, z, f, t, y) -> torch.Tensor:
        out = model(z, f, t)
        loss = nn.functional.mse_loss(out["y"], y)
        if "propensity_logit" in out:
            logit = out["propensity_logit"]
            loss = loss + self.settings.dragon_alpha * nn.functional.binary_cross_entropy_with_logits(logit, t)
            g = torch.sigmoid(logit).clamp(0.01, 0.99)
            perturbed = out["y"] + model.epsilon * (t / g - (1 - t) / (1 - g))
            loss = loss + self.settings.dragon_beta * nn.functional.mse_loss(perturbed, y)
        return loss

    def fit(self, train: Rows, val: Rows) -> "NeuralLearner":
        z, f, t = self._tensors(train)
        y = torch.as_tensor(train.y, dtype=torch.float32, device=self.device)
        vz, vf, vt = self._tensors(val)
        vy = torch.as_tensor(val.y, dtype=torch.float32, device=self.device)
        s = self.settings
        for member in range(s.members):
            torch.manual_seed(self.seed * 1000 + member)
            model = HEADS[self.kind](z.shape[1], f.shape[1]).to(self.device)
            opt = torch.optim.AdamW(model.parameters(), lr=s.lr, weight_decay=s.weight_decay)
            best, best_state, stale, epoch = float("inf"), None, 0, 0
            for epoch in range(s.max_epochs):
                model.train()
                for idx in torch.randperm(len(y), device=self.device).split(s.batch_size):
                    opt.zero_grad(set_to_none=True)
                    self._loss(model, z[idx], f[idx], t[idx], y[idx]).backward()
                    opt.step()
                model.eval()
                with torch.no_grad():
                    val_mse = nn.functional.mse_loss(model(vz, vf, vt)["y"], vy).item()
                if val_mse < best - 1e-5:
                    best, best_state, stale = val_mse, copy.deepcopy(model.state_dict()), 0
                else:
                    stale += 1
                    if stale >= s.patience:
                        break
            model.load_state_dict(best_state)
            self.models.append(model.eval())
            self.epochs_trained.append(epoch + 1)
        return self

    @torch.no_grad()
    def predict_members(self, rows: Rows, facts: scm.SideFacts | None = None) -> np.ndarray:
        z, f, t = self._tensors(rows, facts)
        return np.stack([m(z, f, t)["y"].cpu().numpy() for m in self.models])


class BoostingLearner:
    """Gradient-boosted trees on [z, facts, boost] (an S-learner). With use_image=False it ignores the image."""

    def __init__(self, use_image: bool = True, seed: int = 0, smoke: bool = False) -> None:
        self.use_image, self.seed = use_image, seed
        self.model = HistGradientBoostingRegressor(
            max_iter=30 if smoke else 1000, learning_rate=0.05, max_leaf_nodes=31,
            early_stopping=True, validation_fraction=0.15, n_iter_no_change=30, random_state=seed,
        )

    def _inputs(self, rows: Rows, facts: scm.SideFacts | None = None) -> np.ndarray:
        facts = rows.facts if facts is None else facts
        parts = [rows.z] if self.use_image else []
        return np.column_stack(parts + [encode_facts(facts), facts.boost])

    def fit(self, train: Rows, val: Rows) -> "BoostingLearner":  # pylint: disable=unused-argument
        self.model.fit(self._inputs(train), train.y)
        return self

    def predict_members(self, rows: Rows, facts: scm.SideFacts | None = None) -> np.ndarray:
        return self.model.predict(self._inputs(rows, facts))[None, :]
