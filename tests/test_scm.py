import numpy as np
import pytest

from vitcf import scm
from vitcf.dataset import RowSettings, build_rows, counterfactual_queries, encode_facts
from vitcf.features import ImageFeatures


def facts(n=1, **overrides):
    base = dict(boost=np.zeros(n), hour=np.full(n, 12.0), caption=np.zeros(n), followers=np.full(n, 4.0), weekend=np.zeros(n))
    base.update(overrides)
    return scm.SideFacts(**base)


def test_known_value_for_a_cat():
    cat = np.array([3])
    zero = np.zeros(1)
    # cat at its best hour, no caption, 10^4 followers, weekday, average pixels
    value = scm.mu0(cat, zero, zero, facts(hour=np.array([21.0])))
    assert value[0] == pytest.approx(scm.ALPHA[3] + scm.AMPLITUDE[3])
    # boost effect at hour 20 for an animal with 10^4 followers
    tau = scm.boost_effect(cat, zero, facts(hour=np.array([20.0])))
    assert tau[0] == pytest.approx(scm.TAU[3] + 0.3 + 0.2)


def test_boost_changes_the_outcome_by_exactly_tau():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 10, 500)
    b, s = rng.normal(size=500), rng.normal(size=500)
    f = scm.draw_facts(labels, rng)
    on = scm.expected_outcome(labels, b, s, f.with_(boost=np.ones(500)))
    off = scm.expected_outcome(labels, b, s, f.with_(boost=np.zeros(500)))
    np.testing.assert_allclose(on - off, scm.boost_effect(labels, s, f))


def test_confounding_tilts_boost_rates_by_class():
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(10), 2000)
    f = scm.draw_facts(labels, rng, gamma=2.0)
    rate = np.array([f.boost[labels == c].mean() for c in range(10)])
    assert rate[1] > rate[3] > rate[4]  # vehicle > pet > wild animal
    flat = scm.draw_facts(labels, rng, gamma=0.0)
    flat_rate = np.array([flat.boost[labels == c].mean() for c in range(10)])
    assert flat_rate.max() - flat_rate.min() < 0.05


def test_facts_stay_in_range_and_draws_are_reproducible():
    labels = np.arange(10).repeat(100)
    a = scm.draw_facts(labels, np.random.default_rng(1))
    b = scm.draw_facts(labels, np.random.default_rng(1))
    np.testing.assert_array_equal(a.hour, b.hour)
    assert a.hour.min() >= 0 and a.hour.max() < 24
    assert a.caption.max() <= scm.MAX_CAPTION
    assert encode_facts(a).shape == (1000, 5)


def fake_features(n=200):
    rng = np.random.default_rng(0)
    split = np.repeat([0, 1, 2], [n // 2, n // 4, n - n // 2 - n // 4])
    return ImageFeatures(
        logits=rng.normal(size=(n, 10)).astype(np.float32),
        cls=rng.normal(size=(n, 16)).astype(np.float32),
        labels=rng.integers(0, 10, n),
        brightness=rng.normal(size=n),
        colorfulness=rng.normal(size=n),
        split=split,
    )


def test_rows_keep_images_in_one_split_and_queries_are_consistent():
    rows = build_rows(fake_features(), RowSettings(draws_per_image=3))
    assert len(rows["train"]) == 300
    assert not set(rows["train"].image) & set(rows["test"].image)
    queries = counterfactual_queries(rows["test"], seed=0)
    before, after = queries["boost"]
    effect = rows["test"].truth(after) - rows["test"].truth(before)
    t = rows["test"]
    np.testing.assert_allclose(effect, scm.boost_effect(t.labels, t.colorfulness, t.facts))
    small = build_rows(fake_features(), RowSettings(draws_per_image=1, train_images=20))
    assert len(small["train"]) == 20
