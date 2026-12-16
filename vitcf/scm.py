"""The simulated world: side facts for each photo and the outcome they cause.

SIMULATED DATA. The images and their labels are real CIFAR-10 test images. Everything in this module,
the side facts and the outcome, is drawn from the structural causal model (SCM) below. Because the model
is known, every counterfactual has an exact true value, which is what the experiments score against.

Story: each photo is a post on a social feed, and the outcome y is the log of its engagement.

    y   = mu0 + T * tau + noise,  noise ~ N(0, NOISE_STD^2)
    mu0 = alpha_c + 0.9 (F - 4) + 0.15 b + 0.25 s + A_c cos(2 pi (h - phi_c) / 24)
          + beta_c (ln(1 + L) - L / 20) + 0.2 W pet_c
    tau = tau_c + 0.3 (1 - (F - 4) / 2) + 0.2 cos(2 pi (h - 20) / 24) animal_c + 0.1 s

c is the true class, b and s are the standardized brightness and colorfulness of the pixels, T is a paid
boost, h the posting hour, L the caption length in words, F the log10 follower count and W a weekend flag.
"""

from dataclasses import dataclass, replace

import numpy as np

from vitcf.errors import ConfigError

NOISE_STD = 0.3
DEFAULT_GAMMA = 1.5
MAX_CAPTION = 60

# Per-class parameters, in CIFAR-10 order:
#              airplane automobile bird  cat   deer  dog   frog  horse ship  truck
ALPHA = np.array([0.2, 0.0, 0.3, 0.9, 0.1, 1.0, -0.3, 0.4, -0.1, -0.4])  # base engagement
AMPLITUDE = np.array([0.3, 0.6, 0.5, 0.4, 0.6, 0.4, 0.3, 0.3, 0.3, 0.6])  # how much the hour matters
BEST_HOUR = np.array([14, 8, 6, 21, 6, 19, 22, 16, 12, 8], dtype=float)  # hour with the most engagement
BETA = np.array([0.4, 0.6, 0.0, -0.4, 0.1, -0.3, 0.2, 0.0, 0.4, 0.6])  # effect of a longer caption
TAU = np.array([0.2, 0.5, 0.3, 0.9, 0.1, 0.8, 0.0, 0.4, 0.1, 0.3])  # base effect of a boost
BOOST_TILT = np.array([1, 1, -1, 0, -1, 0, -1, -1, 1, 1], dtype=float)  # +1 vehicles, 0 pets, -1 wild animals
PET = np.array([0, 0, 0, 1, 0, 1, 0, 0, 0, 0], dtype=float)
ANIMAL = np.array([0, 0, 1, 1, 1, 1, 1, 1, 0, 0], dtype=float)
POST_HOUR = np.array([10, 12, 7, 20, 7, 18, 21, 15, 11, 12], dtype=float)  # when people usually post each class
CAPTION_RATE = np.array([22, 25, 12, 8, 12, 8, 12, 12, 22, 25], dtype=float)  # mean caption length


@dataclass(frozen=True)
class SideFacts:
    """Facts about each post that the ViT never saw. All arrays have shape (N,)."""

    boost: np.ndarray  # 0 or 1
    hour: np.ndarray  # [0, 24)
    caption: np.ndarray  # words, 0 to MAX_CAPTION
    followers: np.ndarray  # log10 followers, 2 to 6
    weekend: np.ndarray  # 0 or 1

    def __post_init__(self) -> None:
        sizes = {len(v) for v in self.__dict__.values()}
        if len(sizes) != 1:
            raise ConfigError("every side fact needs one value per post")

    def __len__(self) -> int:
        return len(self.boost)

    def with_(self, **changes: np.ndarray) -> "SideFacts":
        """Return a copy with some facts replaced: the counterfactual post."""
        return replace(self, **changes)

    def take(self, index: np.ndarray) -> "SideFacts":
        """Return the facts of a subset of posts."""
        return SideFacts(**{k: v[index] for k, v in self.__dict__.items()})


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def boost_probability(labels: np.ndarray, followers: np.ndarray, gamma: float) -> np.ndarray:
    """P(T = 1): vehicles get boosted more, wild animals less, big accounts more. gamma sets how strongly."""
    return sigmoid(gamma * BOOST_TILT[labels] + 0.8 * (followers - 4.0) - 0.5)


def draw_facts(labels: np.ndarray, rng: np.random.Generator, gamma: float = DEFAULT_GAMMA) -> SideFacts:
    """Draw one set of side facts per photo. Hour and caption habits depend on the class."""
    n = len(labels)
    usual = rng.random(n) < 0.6
    hour = np.where(usual, rng.normal(POST_HOUR[labels], 3.0), rng.uniform(0, 24, n)) % 24.0
    caption = np.minimum(rng.poisson(CAPTION_RATE[labels]), MAX_CAPTION).astype(float)
    followers = np.clip(rng.normal(4.0, 0.8, n), 2.0, 6.0)
    weekend = (rng.random(n) < 2 / 7).astype(float)
    boost = (rng.random(n) < boost_probability(labels, followers, gamma)).astype(float)
    return SideFacts(boost=boost, hour=hour, caption=caption, followers=followers, weekend=weekend)


def caption_curve(caption: np.ndarray) -> np.ndarray:
    """ln(1 + L) - L / 20: rises to a peak at 19 words, then falls."""
    return np.log1p(caption) - caption / 20.0


def mu0(labels: np.ndarray, brightness: np.ndarray, colorfulness: np.ndarray, facts: SideFacts) -> np.ndarray:
    """Expected outcome without a boost."""
    hour_term = AMPLITUDE[labels] * np.cos(2 * np.pi * (facts.hour - BEST_HOUR[labels]) / 24.0)
    return (
        ALPHA[labels]
        + 0.9 * (facts.followers - 4.0)
        + 0.15 * brightness
        + 0.25 * colorfulness
        + hour_term
        + BETA[labels] * caption_curve(facts.caption)
        + 0.2 * facts.weekend * PET[labels]
    )


def boost_effect(labels: np.ndarray, colorfulness: np.ndarray, facts: SideFacts) -> np.ndarray:
    """tau: how much a boost adds for this photo with these facts (the true individual effect)."""
    return (
        TAU[labels]
        + 0.3 * (1.0 - (facts.followers - 4.0) / 2.0)
        + 0.2 * np.cos(2 * np.pi * (facts.hour - 20.0) / 24.0) * ANIMAL[labels]
        + 0.1 * colorfulness
    )


def expected_outcome(labels: np.ndarray, brightness: np.ndarray, colorfulness: np.ndarray, facts: SideFacts) -> np.ndarray:
    """mu0 + T * tau: the outcome without noise."""
    return mu0(labels, brightness, colorfulness, facts) + facts.boost * boost_effect(labels, colorfulness, facts)


def observed_outcome(
    labels: np.ndarray, brightness: np.ndarray, colorfulness: np.ndarray, facts: SideFacts, rng: np.random.Generator
) -> np.ndarray:
    """The outcome a dataset would record: the expected outcome plus noise."""
    return expected_outcome(labels, brightness, colorfulness, facts) + rng.normal(0.0, NOISE_STD, len(labels))
