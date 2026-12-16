"""Step 1: run each frozen ViT once over the CIFAR-10 test images and cache its features.

Examples:
    uv run python projects/01_counterfactual_heads/run_extract.py
    uv run python projects/01_counterfactual_heads/run_extract.py --backbones vit_p4_long
    uv run python projects/01_counterfactual_heads/run_extract.py --checkpoint-dir ../vit-cifar10-from-scratch/runs/01_vit_from_scratch
    uv run python projects/01_counterfactual_heads/run_extract.py --backbones vit_p4_long --cifar-train

--cifar-train runs the ViT over the 50,000 CIFAR-10 training images instead, which the ViT trained on (E7).
It picks 6,000 of them for head training and 2,000 for head validation, and saves <backbone>_cifar_train.npz.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from vitcf import constants as C
from vitcf.backbone import checkpoint_path, load_backbone
from vitcf.features import ImageFeatures, load_cifar10, pixel_stats, run_backbone, split_indices

SPLIT_CODES = {"train": 0, "val": 1, "test": 2}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backbones", nargs="+", choices=list(C.BACKBONES), default=list(C.BACKBONES))
    parser.add_argument("--checkpoint-dir", type=Path, default=C.CHECKPOINT_DIR)
    parser.add_argument("--data-dir", type=Path, default=C.DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=C.FEATURES_DIR)
    parser.add_argument("--batch-size", type=int, default=C.EXTRACT_BATCH_SIZE)
    parser.add_argument("--cifar-train", action="store_true", help="use the CIFAR-10 training images (E7)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_images, _ = load_cifar10(args.data_dir, train=False)
    test_luminance, test_colorfulness = pixel_stats(test_images)
    images, labels = load_cifar10(args.data_dir, train=args.cifar_train)
    luminance, colorfulness = pixel_stats(images)
    # Pixel statistics use the test-set scale in both cases, so the simulated world stays the same.
    brightness = (luminance - test_luminance.mean()) / test_luminance.std()
    colorful = (colorfulness - test_colorfulness.mean()) / test_colorfulness.std()
    if args.cifar_train:
        sizes = {"train": C.SPLIT_SIZES["train"], "val": C.SPLIT_SIZES["val"]}
        sizes["unused"] = len(images) - sum(sizes.values())
        codes, suffix = {**SPLIT_CODES, "unused": 3}, "_cifar_train"
    else:
        sizes, codes, suffix = C.SPLIT_SIZES, SPLIT_CODES, ""
    split = np.zeros(len(images), dtype=np.int64)
    for name, indices in split_indices(len(images), sizes, C.SPLIT_SEED).items():
        split[indices] = codes[name]

    for name in args.backbones:
        backbone = load_backbone(checkpoint_path(name, args.checkpoint_dir), device)
        out = run_backbone(backbone, images, device, args.batch_size)
        features = ImageFeatures(
            logits=out["logits"],
            cls=out["cls"],
            labels=labels,
            brightness=brightness,
            colorfulness=colorful,
            split=split,
        )
        features.save(args.out_dir / f"{name}{suffix}.npz")
        confidence = features.probs.max(axis=1).mean()
        print(f"{name}{suffix}: accuracy {features.accuracy:.2%}, mean top probability {confidence:.3f} "
              f"(reported test accuracy {C.BACKBONES[name]:.2f}%, mean of 3 seeds)")


if __name__ == "__main__":
    main()
