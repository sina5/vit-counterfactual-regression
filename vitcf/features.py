"""Image features: what the frozen ViT outputs, plus two pixel statistics that do not come from the ViT.

Everything in this module comes from the real CIFAR-10 test images. Nothing here is simulated.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets

from vitcf import constants as C
from vitcf.backbone import FrozenViT
from vitcf.errors import ConfigError

# ITU-R BT.601 luma weights.
LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def load_cifar10(data_dir: Path, train: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return CIFAR-10 images as uint8 (N, 32, 32, 3) and their labels (N,). The test set unless train=True."""
    data = datasets.CIFAR10(root=str(data_dir), train=train, download=True)
    return np.asarray(data.data, dtype=np.uint8), np.asarray(data.targets, dtype=np.int64)


def load_cifar10_test(data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return the CIFAR-10 test images as uint8 (N, 32, 32, 3) and their labels (N,)."""
    return load_cifar10(data_dir, train=False)


def pixel_stats(images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return mean luminance and colorfulness (Hasler and Suesstrunk, 2003) per image, both unscaled.

    Args:
        images: uint8 array of shape (N, H, W, 3).
    """
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ConfigError("images must have shape (N, H, W, 3)")
    rgb = images.astype(np.float32) / 255.0
    luminance = (rgb @ LUMA).mean(axis=(1, 2))
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rg, yb = r - g, 0.5 * (r + g) - b
    std = np.sqrt(rg.var(axis=(1, 2)) + yb.var(axis=(1, 2)))
    mean = np.sqrt(rg.mean(axis=(1, 2)) ** 2 + yb.mean(axis=(1, 2)) ** 2)
    return luminance, std + 0.3 * mean


def standardize(values: np.ndarray) -> np.ndarray:
    """Return values with mean 0 and standard deviation 1."""
    return (values - values.mean()) / values.std()


def split_indices(num_images: int, sizes: dict[str, int], seed: int) -> dict[str, np.ndarray]:
    """Shuffle image indices once and cut them into named splits, so no image is in two splits."""
    if sum(sizes.values()) != num_images:
        raise ConfigError(f"split sizes add up to {sum(sizes.values())}, not {num_images}")
    order = np.random.default_rng(seed).permutation(num_images)
    out, start = {}, 0
    for name, size in sizes.items():
        out[name] = np.sort(order[start : start + size])
        start += size
    return out


@torch.inference_mode()
def run_backbone(backbone: FrozenViT, images: np.ndarray, device: torch.device, batch_size: int) -> dict[str, np.ndarray]:
    """Run the frozen ViT over uint8 (N, H, W, 3) images. Returns logits (N, 10) and cls (N, dim)."""
    mean = torch.tensor(C.CIFAR10_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(C.CIFAR10_STD, device=device).view(1, 3, 1, 1)
    logits, cls = [], []
    for start in range(0, len(images), batch_size):
        batch = torch.from_numpy(images[start : start + batch_size]).to(device)
        batch = (batch.permute(0, 3, 1, 2).float() / 255.0 - mean) / std
        out_logits, out_cls = backbone(batch)
        logits.append(out_logits.float().cpu())
        cls.append(out_cls.float().cpu())
    return {"logits": torch.cat(logits).numpy(), "cls": torch.cat(cls).numpy()}


@dataclass(frozen=True)
class ImageFeatures:
    """All per-image features of one backbone, as saved in runs/features/<backbone>.npz."""

    logits: np.ndarray  # (N, 10)
    cls: np.ndarray  # (N, dim)
    labels: np.ndarray  # (N,)
    brightness: np.ndarray  # (N,), standardized
    colorfulness: np.ndarray  # (N,), standardized
    split: np.ndarray  # (N,), 0 train, 1 val, 2 test, 3 unused

    @property
    def probs(self) -> np.ndarray:
        """Softmax of the logits."""
        shifted = self.logits - self.logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        return exp / exp.sum(axis=1, keepdims=True)

    @property
    def accuracy(self) -> float:
        """Share of images where the ViT's top class is the true label."""
        return float((self.logits.argmax(axis=1) == self.labels).mean())

    def save(self, path: Path) -> None:
        """Write the features to a compressed .npz file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.__dict__)

    @classmethod
    def load(cls, path: Path) -> "ImageFeatures":
        """Read features written by save()."""
        with np.load(path) as data:
            return cls(**{key: data[key] for key in data.files})

    def with_split(self, split: np.ndarray) -> "ImageFeatures":
        """Return the same features with other split codes."""
        return ImageFeatures(**{**self.__dict__, "split": split})


def train_on_seen_images(test_set: ImageFeatures, train_set: ImageFeatures) -> ImageFeatures:
    """E7: head train and val rows from images the ViT trained on, test rows from the usual test split.

    train_set holds features of the CIFAR-10 training images with split codes 0 (head train), 1 (head val)
    and 3 (unused). Only split 2 of test_set is kept.
    """
    test_split = np.where(test_set.split == 2, 2, 3)
    parts = [train_set, test_set.with_split(test_split)]
    return ImageFeatures(**{k: np.concatenate([getattr(p, k) for p in parts]) for k in test_set.__dict__})
