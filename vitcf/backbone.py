"""The frozen ViT: loads a checkpoint and returns its logits and its final CLS vector."""

from pathlib import Path

import torch
from torch import nn

from vitcf import constants as C
from vitcf.errors import CheckpointError
from vitcf.models.vit import VisionTransformer, ViTConfig


class FrozenViT(nn.Module):
    """A ViT whose weights never change. Gradients are off and the model stays in eval mode."""

    def __init__(self, model: VisionTransformer) -> None:
        super().__init__()
        self.model = model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

    def train(self, mode: bool = True) -> "FrozenViT":
        """Keep the backbone in eval mode, whatever the caller asks."""
        super().train(False)
        return self

    @torch.inference_mode()
    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits (B, classes), cls (B, dim)) for normalized images."""
        x = self.model._embed(images)  # pylint: disable=protected-access
        for block in self.model.blocks:
            x, _ = block(x)
        cls = self.model.norm(x[:, 0])
        return self.model.head(cls), cls


def checkpoint_path(name: str, folder: Path = C.CHECKPOINT_DIR) -> Path:
    """Return where the checkpoint of one backbone is expected."""
    return folder / f"{name}.pt"


def load_backbone(path: Path, device: torch.device) -> FrozenViT:
    """Rebuild a frozen ViT from a checkpoint written by vit-cifar10-from-scratch.

    Raises:
        CheckpointError: if the file is missing or has the wrong keys.
    """
    if not path.exists():
        raise CheckpointError(f"no checkpoint at {path}; see the README for where to get it")
    payload = torch.load(path, map_location=device, weights_only=True)
    if not {"config", "state_dict"} <= payload.keys():
        raise CheckpointError(f"{path} is not a ViT checkpoint from vit-cifar10-from-scratch")
    model = VisionTransformer(ViTConfig(**payload["config"]))
    model.load_state_dict(payload["state_dict"])
    return FrozenViT(model.to(device))
