import numpy as np
import pytest
import torch

from vitcf.backbone import FrozenViT
from vitcf.errors import ConfigError
from vitcf.features import ImageFeatures, pixel_stats, run_backbone, split_indices
from vitcf.models.vit import VisionTransformer, ViTConfig


def tiny_vit() -> VisionTransformer:
    return VisionTransformer(ViTConfig(image_size=32, patch_size=8, num_classes=10, dim=32, depth=2, num_heads=2))


def test_frozen_vit_matches_model_and_has_no_gradients():
    model = tiny_vit()
    frozen = FrozenViT(model)
    frozen.train()
    images = torch.randn(4, 3, 32, 32)
    logits, cls = frozen(images)
    assert not frozen.model.training
    assert all(not p.requires_grad for p in frozen.parameters())
    assert cls.shape == (4, 32)
    torch.testing.assert_close(logits, model(images))


def test_run_backbone_batches_give_the_same_result():
    frozen = FrozenViT(tiny_vit())
    images = np.random.default_rng(0).integers(0, 256, size=(7, 32, 32, 3), dtype=np.uint8)
    one = run_backbone(frozen, images, torch.device("cpu"), batch_size=7)
    many = run_backbone(frozen, images, torch.device("cpu"), batch_size=3)
    np.testing.assert_allclose(one["logits"], many["logits"], atol=1e-5)


def test_pixel_stats_gray_has_no_color_and_white_is_bright():
    gray = np.full((1, 4, 4, 3), 128, dtype=np.uint8)
    white = np.full((1, 4, 4, 3), 255, dtype=np.uint8)
    red = np.zeros((1, 4, 4, 3), dtype=np.uint8)
    red[..., 0] = 255
    lum, color = pixel_stats(np.concatenate([gray, white, red]))
    assert color[0] == pytest.approx(0.0, abs=1e-6)
    assert lum[1] == pytest.approx(1.0, abs=1e-6)
    assert color[2] > 0.2


def test_splits_are_disjoint_and_cover_everything():
    splits = split_indices(100, {"train": 60, "val": 20, "test": 20}, seed=0)
    merged = np.concatenate(list(splits.values()))
    assert len(np.unique(merged)) == 100
    with pytest.raises(ConfigError):
        split_indices(100, {"train": 60}, seed=0)


def test_features_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    features = ImageFeatures(
        logits=rng.normal(size=(5, 10)).astype(np.float32),
        cls=rng.normal(size=(5, 8)).astype(np.float32),
        labels=np.arange(5),
        brightness=rng.normal(size=5),
        colorfulness=rng.normal(size=5),
        split=np.array([0, 0, 1, 2, 2]),
    )
    features.save(tmp_path / "f.npz")
    loaded = ImageFeatures.load(tmp_path / "f.npz")
    np.testing.assert_array_equal(loaded.logits, features.logits)
    np.testing.assert_allclose(loaded.probs.sum(axis=1), 1.0, rtol=1e-6)
