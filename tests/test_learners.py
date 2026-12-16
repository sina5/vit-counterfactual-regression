import numpy as np
import pytest
import torch

from vitcf.dataset import RowSettings, build_rows
from vitcf.experiments import EXPERIMENTS, drop_boosted_pets, experiment_cases
from vitcf.heads import HEADS
from vitcf.learners import BoostingLearner, NeuralLearner, TrainSettings
from vitcf.metrics import evaluate
from tests.test_scm import fake_features


@pytest.mark.parametrize("kind", list(HEADS))
def test_heads_output_one_value_per_row(kind):
    head = HEADS[kind](z_dim=10, f_dim=5)
    out = head(torch.randn(8, 10), torch.randn(8, 5), torch.randint(0, 2, (8,)).float())
    assert out["y"].shape == (8,)


def test_film_without_image_input_works():
    out = HEADS["film"](z_dim=0, f_dim=5)(torch.zeros(4, 0), torch.randn(4, 5), torch.ones(4))
    assert out["y"].shape == (4,)


@pytest.mark.parametrize("kind", ["slearner", "dragonnet"])
def test_neural_learner_fits_and_scores(kind):
    rows = build_rows(fake_features(), RowSettings(draws_per_image=2))
    settings = TrainSettings(members=2, max_epochs=2, patience=1, batch_size=64)
    learner = NeuralLearner(kind, settings, torch.device("cpu")).fit(rows["train"], rows["val"])
    assert learner.predict_members(rows["test"]).shape == (2, len(rows["test"]))
    result = evaluate(learner, rows["test"], seed=0)
    assert {"factual_rmse", "pehe_boost", "pehe_joint", "coverage90_boost"} <= result.keys()
    assert len(result["class_effect_pred"]) == 10


def test_boosting_learner_without_image_ignores_z():
    rows = build_rows(fake_features(), RowSettings(draws_per_image=2))
    learner = BoostingLearner(use_image=False, smoke=True).fit(rows["train"], rows["val"])
    shuffled = rows["test"].take(np.arange(len(rows["test"])))
    shuffled = type(shuffled)(**{**shuffled.__dict__, "z": shuffled.z[::-1].copy()})
    np.testing.assert_allclose(learner.predict_members(rows["test"]), learner.predict_members(shuffled))


def test_drop_boosted_pets_and_every_experiment_has_cases():
    rows = build_rows(fake_features(), RowSettings(draws_per_image=4))["train"]
    kept = drop_boosted_pets(rows)
    assert not np.any(np.isin(kept.labels, [3, 5]) & (kept.facts.boost == 1))
    for name in EXPERIMENTS:
        cases = experiment_cases(name)
        assert cases and len({c.name for c in cases}) == len(cases)


def test_scaled_band_and_in_range_caption_are_reported():
    rows = build_rows(fake_features(), RowSettings(draws_per_image=2))
    settings = TrainSettings(members=3, max_epochs=2, patience=1, batch_size=64)
    learner = NeuralLearner("slearner", settings, torch.device("cpu")).fit(rows["train"], rows["val"])
    result = evaluate(learner, rows["test"], seed=0, val=rows["val"])
    assert result["band_scale90_boost"] > 0
    assert 0.0 <= result["coverage90_boost_scaled"] <= 1.0
    assert "pehe_caption_in" in result


def test_seen_image_features_keep_only_the_test_split():
    from vitcf.features import train_on_seen_images

    test_set, train_set = fake_features(), fake_features()
    train_set = train_set.with_split(np.where(train_set.split == 2, 3, train_set.split))
    combined = train_on_seen_images(test_set, train_set)
    assert len(combined.labels) == 2 * len(test_set.labels)
    assert np.sum(combined.split == 2) == np.sum(test_set.split == 2)
    assert np.sum(combined.split == 0) == np.sum(train_set.split == 0)
