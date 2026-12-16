"""Rows for the regression heads: one image representation plus one set of side facts per row.

The outcome in these rows is SIMULATED (see vitcf/scm.py). The images and image features are real.
"""

from dataclasses import dataclass

import numpy as np

from vitcf import scm
from vitcf.errors import ConfigError
from vitcf.features import ImageFeatures

REPRESENTATIONS = ("none", "argmax", "probs", "logits", "cls", "oracle")
SPLITS = {"train": 0, "val": 1, "test": 2}
FACT_NAMES = ("hour_sin", "hour_cos", "caption", "followers", "weekend")


def image_representation(features: ImageFeatures, name: str) -> np.ndarray:
    """What the head gets to see of the image, before standardization. Shape (N, d)."""
    n = len(features.labels)
    if name == "none":
        return np.zeros((n, 0), dtype=np.float32)
    if name == "argmax":
        return np.eye(10, dtype=np.float32)[features.logits.argmax(axis=1)]
    if name == "probs":
        return features.probs.astype(np.float32)
    if name == "logits":
        return features.logits.astype(np.float32)
    if name == "cls":
        return features.cls.astype(np.float32)
    if name == "oracle":
        onehot = np.eye(10, dtype=np.float32)[features.labels]
        return np.column_stack([onehot, features.brightness, features.colorfulness]).astype(np.float32)
    raise ConfigError(f"unknown representation '{name}', choose from {REPRESENTATIONS}")


def encode_facts(facts: scm.SideFacts) -> np.ndarray:
    """Side facts as head inputs, without the boost. The hour is cyclic, so it becomes sin and cos."""
    angle = 2 * np.pi * facts.hour / 24.0
    return np.column_stack(
        [np.sin(angle), np.cos(angle), facts.caption / 30.0, facts.followers - 4.0, facts.weekend]
    ).astype(np.float32)


@dataclass(frozen=True)
class Rows:
    """Posts of one split. Each image appears in several rows, each with its own side facts."""

    z: np.ndarray  # (n, d) standardized image representation
    facts: scm.SideFacts
    y: np.ndarray  # (n,) observed (simulated) outcome
    image: np.ndarray  # (n,) index into the CIFAR-10 test set
    labels: np.ndarray  # (n,) true class
    brightness: np.ndarray
    colorfulness: np.ndarray
    vit_correct: np.ndarray  # (n,) True where the ViT's top class is the label

    def __len__(self) -> int:
        return len(self.y)

    def truth(self, facts: scm.SideFacts) -> np.ndarray:
        """The true expected outcome of these posts under other facts."""
        return scm.expected_outcome(self.labels, self.brightness, self.colorfulness, facts)

    def take(self, index: np.ndarray) -> "Rows":
        """Return a subset of rows."""
        values = {k: (v.take(index) if k == "facts" else v[index]) for k, v in self.__dict__.items()}
        return Rows(**values)


@dataclass(frozen=True)
class RowSettings:
    """How to build the rows of one experiment."""

    representation: str = "logits"
    draws_per_image: int = 4
    gamma: float = scm.DEFAULT_GAMMA
    seed: int = 0
    train_images: int | None = None  # None uses all 6,000 training images


def representation_scale(features: ImageFeatures, representation: str) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation of a representation over the train images. A zero std becomes 1."""
    raw = image_representation(features, representation)
    train = raw[features.split == SPLITS["train"]]
    std = train.std(axis=0)
    return train.mean(axis=0), np.where(std > 1e-6, std, 1.0)


def build_rows(features: ImageFeatures, settings: RowSettings) -> dict[str, Rows]:
    """Build train, val and test rows. The representation is standardized with train-image statistics."""
    mean, std = representation_scale(features, settings.representation)
    z_all = (image_representation(features, settings.representation) - mean) / std
    train_images = np.flatnonzero(features.split == SPLITS["train"])
    rng = np.random.default_rng(settings.seed)
    if settings.train_images is not None:
        train_images = np.sort(rng.choice(train_images, settings.train_images, replace=False))

    out = {}
    for name, code in SPLITS.items():
        images = train_images if name == "train" else np.flatnonzero(features.split == code)
        images = np.repeat(images, settings.draws_per_image)
        labels = features.labels[images]
        facts = scm.draw_facts(labels, rng, settings.gamma)
        b, s = features.brightness[images], features.colorfulness[images]
        out[name] = Rows(
            z=z_all[images].astype(np.float32),
            facts=facts,
            y=scm.observed_outcome(labels, b, s, facts, rng),
            image=images,
            labels=labels,
            brightness=b,
            colorfulness=s,
            vit_correct=features.logits[images].argmax(axis=1) == labels,
        )
    return out


def counterfactual_queries(rows: Rows, seed: int) -> dict[str, tuple[scm.SideFacts, scm.SideFacts]]:
    """'What if' questions for each row, as (before, after) facts. The effect is outcome(after) - outcome(before).

    'caption' asks about any length from 0 to 60 words, most of them outside the training range.
    'caption_in' draws the new length from the same habits as the training rows, so it stays in range.
    """
    rng = np.random.default_rng(seed + 10_000)
    f, n = rows.facts, len(rows)
    zeros, ones = np.zeros(n), np.ones(n)
    return {
        "boost": (f.with_(boost=zeros), f.with_(boost=ones)),
        "hour": (f, f.with_(hour=rng.uniform(0, 24, n))),
        "caption": (f, f.with_(caption=rng.integers(0, scm.MAX_CAPTION + 1, n).astype(float))),
        "caption_in": (f, f.with_(caption=np.minimum(rng.poisson(scm.CAPTION_RATE[rows.labels]), scm.MAX_CAPTION).astype(float))),
        "followers": (f, f.with_(followers=np.clip(f.followers + rng.uniform(-1.5, 1.5, n), 2.0, 6.0))),
        "joint": (
            f,
            scm.SideFacts(
                boost=1.0 - f.boost,
                hour=rng.uniform(0, 24, n),
                caption=rng.integers(0, scm.MAX_CAPTION + 1, n).astype(float),
                followers=np.clip(f.followers + rng.uniform(-1.5, 1.5, n), 2.0, 6.0),
                weekend=1.0 - f.weekend,
            ),
        ),
    }
