"""Step 3: export what the browser demos need: head weights, demo images, precomputed results and a parity fixture.

The outcome is SIMULATED from the causal model in vitcf/scm.py. The images and ViT logits are real.

Writes to runs/web/:
    head.json     5-member S-learner ensemble on logits (float16, base64), logit scaling, SCM constants
    demo.json     48 demo images with logits and pixel stats, E2 confounding results, E8 ladder results
    sprite.png    the 48 demo images in an 8 x 6 grid of 32 x 32 tiles
    parity.json   200 random queries with Python answers, for web/parity_test.cjs

Examples:
    uv run python projects/01_counterfactual_heads/export_web.py --data-dir ../vit-cifar10-from-scratch/data
    node web/parity_test.cjs
"""

import argparse
import base64
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.special import erf

from vitcf import constants as C
from vitcf import scm
from vitcf.dataset import SPLITS, RowSettings, build_rows, encode_facts, representation_scale
from vitcf.experiments import GAMMAS, load_results, summarize
from vitcf.features import ImageFeatures, load_cifar10_test
from vitcf.learners import NeuralLearner, TrainSettings
from vitcf.metrics import band_scale

DEMO_CORRECT_PER_CLASS = 4
DEMO_WRONG = 8
SPRITE_COLUMNS = 8
PARITY_QUERIES = 200
WEB_DIR = Path(__file__).resolve().parent.parent.parent / "web"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features-dir", type=Path, default=C.FEATURES_DIR)
    parser.add_argument("--results-dir", type=Path, default=C.RUNS_DIR / "results")
    parser.add_argument("--data-dir", type=Path, default=C.DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=C.RUNS_DIR / "web")
    parser.add_argument("--copy-to", type=Path, help="also copy the browser files to this folder (the post's assets)")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def f16_base64(array: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(array, dtype="<f2").tobytes()).decode("ascii")


def member_layers(model: torch.nn.Module) -> list[tuple[np.ndarray, np.ndarray]]:
    """(weight, bias) of each Linear layer of an S-learner, rounded to float16 like the export."""
    linears = [m for m in model.net if isinstance(m, torch.nn.Linear)]
    return [
        (m.weight.detach().cpu().numpy().astype(np.float16).astype(np.float64),
         m.bias.detach().cpu().numpy().astype(np.float16).astype(np.float64))
        for m in linears
    ]


def numpy_forward(layers: list[tuple[np.ndarray, np.ndarray]], x: np.ndarray) -> np.ndarray:
    """The S-learner in numpy: Linear, exact GELU, Linear, exact GELU, Linear."""
    for i, (w, b) in enumerate(layers):
        x = x @ w.T + b
        if i < len(layers) - 1:
            x = 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))
    return x[:, 0]


def head_inputs(z: np.ndarray, facts: scm.SideFacts) -> np.ndarray:
    return np.column_stack([z, encode_facts(facts), facts.boost]).astype(np.float64)


def pick_demo_images(features: ImageFeatures, rng: np.random.Generator) -> np.ndarray:
    """Four images per class that the ViT gets right, plus eight it gets wrong, all from the test split."""
    test = features.split == SPLITS["test"]
    correct = features.logits.argmax(axis=1) == features.labels
    chosen = [rng.choice(np.flatnonzero(test & correct & (features.labels == c)), DEMO_CORRECT_PER_CLASS, replace=False)
              for c in range(10)]
    chosen.append(rng.choice(np.flatnonzero(test & ~correct), DEMO_WRONG, replace=False))
    return np.concatenate(chosen)


def write_sprite(images: np.ndarray, path: Path) -> None:
    rows = int(np.ceil(len(images) / SPRITE_COLUMNS))
    sheet = np.zeros((rows * 32, SPRITE_COLUMNS * 32, 3), dtype=np.uint8)
    for i, image in enumerate(images):
        r, c = divmod(i, SPRITE_COLUMNS)
        sheet[r * 32:(r + 1) * 32, c * 32:(c + 1) * 32] = image
    Image.fromarray(sheet).save(path, optimize=True)


def confounding_results(features: ImageFeatures, results_dir: Path) -> dict:
    """E2 per gamma: boost rate per class, the naive treated-minus-untreated gap, and each model's ATE."""
    results = load_results(results_dir, "e2")
    keys = ["ate_true_boost", "ate_pred_boost"]
    table = summarize(results, keys)
    rng = np.random.default_rng(0)
    followers = np.clip(rng.normal(4.0, 0.8, 200_000), 2.0, 6.0)
    out = []
    for gamma in GAMMAS:
        rates = [float(scm.boost_probability(np.full(len(followers), c), followers, gamma).mean()) for c in range(10)]
        naive = []
        for seed in range(3):
            test = build_rows(features, RowSettings(representation="none", gamma=gamma, seed=seed))["test"]
            treated = test.facts.boost == 1
            naive.append(float(test.y[treated].mean() - test.y[~treated].mean()))
        models = {}
        for model in ("M0_gbm_facts_only", "M1_oracle", "M2_slearner", "M4_dragonnet"):
            stats = table[f"{model}_g{gamma}"]
            models[model] = {"ate": round(stats["ate_pred_boost"][0], 4), "std": round(stats["ate_pred_boost"][1], 4)}
        truth = table[f"M2_slearner_g{gamma}"]["ate_true_boost"][0]
        out.append({"gamma": gamma, "boost_rate": [round(r, 4) for r in rates], "naive": round(float(np.mean(naive)), 4),
                    "truth": round(truth, 4), "models": models})
    return {"gammas": out}


def ladder_results(features_dir: Path, results_dir: Path) -> list[dict]:
    table = summarize(load_results(results_dir, "e8"), ["pehe_boost", "pehe_hour", "factual_rmse"])
    out = []
    for backbone in C.BACKBONES:
        accuracy = ImageFeatures.load(features_dir / f"{backbone}.npz").accuracy
        stats = table[f"slearner_{backbone}"]
        out.append({"backbone": backbone, "accuracy": round(100 * accuracy, 2),
                    **{k: [round(v[0], 4), round(v[1], 4)] for k, v in stats.items()}})
    return out


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features = ImageFeatures.load(args.features_dir / f"{C.DEFAULT_BACKBONE}.npz")

    # Head
    rows = build_rows(features, RowSettings(representation="logits", seed=args.seed))
    learner = NeuralLearner("slearner", TrainSettings(), device, args.seed).fit(rows["train"], rows["val"])
    scale90 = band_scale(learner, rows["val"], args.seed)
    mean, std = representation_scale(features, "logits")
    members = [member_layers(m) for m in learner.models]
    head = {
        "note": "SIMULATED outcome. S-learner ensemble on standardized ViT logits, side facts and boost.",
        "backbone": C.DEFAULT_BACKBONE,
        "inputs": ["logits (10, standardized)", "hour_sin", "hour_cos", "caption/30", "followers-4", "weekend", "boost"],
        "logit_mean": mean.round(6).tolist(),
        "logit_std": std.round(6).tolist(),
        "band_scale90": round(scale90, 4),
        "members": [[{"shape": list(w.shape), "w": f16_base64(w), "b": f16_base64(b)} for w, b in m] for m in members],
        "scm": {
            "classes": list(C.CIFAR10_CLASSES),
            **{k.lower(): getattr(scm, k).tolist() for k in
               ("ALPHA", "AMPLITUDE", "BEST_HOUR", "BETA", "TAU", "BOOST_TILT", "PET", "ANIMAL")},
            "noise_std": scm.NOISE_STD,
            "max_caption": scm.MAX_CAPTION,
        },
    }
    (args.out_dir / "head.json").write_text(json.dumps(head, separators=(",", ":")), encoding="utf-8")

    # Demo images
    rng = np.random.default_rng(args.seed + 500)
    index = pick_demo_images(features, rng)
    images, _ = load_cifar10_test(args.data_dir)
    write_sprite(images[index], args.out_dir / "sprite.png")
    labels = features.labels[index]
    facts = scm.draw_facts(labels, rng)
    observed = scm.observed_outcome(labels, features.brightness[index], features.colorfulness[index], facts, rng)
    demo_images = [
        {"test_index": int(i), "label": int(features.labels[i]), "logits": features.logits[i].round(4).tolist(),
         "brightness": round(float(features.brightness[i]), 4), "colorfulness": round(float(features.colorfulness[i]), 4),
         "post": {k: round(float(getattr(facts, k)[j]), 3) for k in ("boost", "hour", "caption", "followers", "weekend")},
         "y": round(float(observed[j]), 3)}
        for j, i in enumerate(index)
    ]
    demo = {
        "note": "SIMULATED outcome. Images are real CIFAR-10 test images the ViT and the head never trained on.",
        "sprite_columns": SPRITE_COLUMNS,
        "images": demo_images,
        "confounding": confounding_results(features, args.results_dir),
        "ladder": ladder_results(args.features_dir, args.results_dir),
    }
    (args.out_dir / "demo.json").write_text(json.dumps(demo, separators=(",", ":")), encoding="utf-8")

    # Parity fixture: the JS model must give these answers from demo.json and head.json
    pick = rng.integers(0, len(index), PARITY_QUERIES)
    q = scm.SideFacts(
        boost=rng.integers(0, 2, PARITY_QUERIES).astype(float), hour=rng.uniform(0, 24, PARITY_QUERIES),
        caption=rng.integers(0, scm.MAX_CAPTION + 1, PARITY_QUERIES).astype(float),
        followers=rng.uniform(2, 6, PARITY_QUERIES), weekend=rng.integers(0, 2, PARITY_QUERIES).astype(float),
    )
    logits = np.array([demo_images[p]["logits"] for p in pick])
    x = head_inputs((logits - np.array(head["logit_mean"])) / np.array(head["logit_std"]), q)
    per_member = np.stack([numpy_forward(m, x) for m in members])
    z_torch = torch.as_tensor(x, dtype=torch.float32, device=device)
    with torch.no_grad():
        torch_pred = np.stack([m.net(z_torch).squeeze(1).cpu().numpy() for m in learner.models]).mean(axis=0)
    lab = np.array([demo_images[p]["label"] for p in pick])
    bri = np.array([demo_images[p]["brightness"] for p in pick])
    col = np.array([demo_images[p]["colorfulness"] for p in pick])
    parity = {
        "queries": [{"image": int(p), **{k: float(getattr(q, k)[i]) for k in ("boost", "hour", "caption", "followers", "weekend")}}
                    for i, p in enumerate(pick)],
        "pred_mean": per_member.mean(axis=0).tolist(),
        "pred_std": per_member.std(axis=0, ddof=1).tolist(),
        "truth": scm.expected_outcome(lab, bri, col, q).tolist(),
        "true_boost_effect": scm.boost_effect(lab, col, q).tolist(),
    }
    (args.out_dir / "parity.json").write_text(json.dumps(parity), encoding="utf-8")

    gap = float(np.abs(torch_pred - per_member.mean(axis=0)).max())
    sizes = {p.name: p.stat().st_size // 1024 for p in args.out_dir.iterdir()}
    print(f"band scale for 90% on val: {scale90:.2f}; float16 export changes predictions by at most {gap:.5f}")
    print("files (KB):", sizes)

    if args.copy_to:
        args.copy_to.mkdir(parents=True, exist_ok=True)
        for name in ("head.json", "demo.json", "sprite.png"):
            shutil.copy2(args.out_dir / name, args.copy_to / name)
        for name in ("cfmodel.js", "demos.js"):
            shutil.copy2(WEB_DIR / name, args.copy_to / name)
        print(f"copied the browser files to {args.copy_to.name}/")


if __name__ == "__main__":
    main()
