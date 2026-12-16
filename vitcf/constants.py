"""Default values shared by the scripts. Paths are relative to the repository root."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"
FEATURES_DIR = RUNS_DIR / "features"
CHECKPOINT_DIR = ROOT / "checkpoints"

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
CIFAR10_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck",
)

# Checkpoints from the ablation ladder of vit-cifar10-from-scratch, with their mean test accuracy there.
BACKBONES = {
    "vit_p8_naive": 57.34,
    "vit_p4_aug": 77.73,
    "vit_p4_aug_warmup": 88.60,
    "vit_p4_long": 92.94,
}
DEFAULT_BACKBONE = "vit_p4_long"

# Split of the 10,000 CIFAR-10 test images (the ViT never trained on them), by image.
SPLIT_SIZES = {"train": 6000, "val": 2000, "test": 2000}
SPLIT_SEED = 0

EXTRACT_BATCH_SIZE = 500
