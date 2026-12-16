"""Step 4: draw the charts of the post from the saved results (PNG, 16:9, 160 dpi).

The outcome is SIMULATED from the causal model in vitcf/scm.py, and every chart says so.

Examples:
    uv run python projects/01_counterfactual_heads/make_charts.py
    uv run python projects/01_counterfactual_heads/make_charts.py --copy-to ../sina5.github.io/docs/assets/<post>
"""

import argparse
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from vitcf import constants as C  # noqa: E402
from vitcf.experiments import GAMMAS, TRAIN_IMAGES, load_results, summarize  # noqa: E402
from vitcf.features import ImageFeatures  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SIZE, DPI = (10, 5.625), 160
SIMULATED = "Simulated outcome on real CIFAR-10 test images · mean of 3 seeds"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=C.RUNS_DIR / "results")
    parser.add_argument("--features-dir", type=Path, default=C.FEATURES_DIR)
    parser.add_argument("--out-dir", type=Path, default=C.RUNS_DIR / "charts")
    parser.add_argument("--copy-to", type=Path, help="also copy the charts to this folder (the post's assets)")
    return parser.parse_args()


def style() -> None:
    plt.rcParams.update({
        "font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GRID, "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white",
        "legend.frameon": False,
    })


def figure(title: str):
    fig, ax = plt.subplots(figsize=SIZE)
    fig.suptitle(title, x=0.06, y=0.97, ha="left", fontsize=15, fontweight="bold", color=TEXT)
    fig.text(0.06, 0.91, SIMULATED, ha="left", fontsize=10.5, color=MUTED)
    return fig, ax


def legend_above(ax, ncol: int) -> None:
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=ncol, fontsize=11, handlelength=1.6)


def save(fig, path: Path) -> None:
    fig.subplots_adjust(left=0.09, right=0.98, top=0.79, bottom=0.15)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def grouped_bars(ax, groups: list[str], series: dict[str, list[float]], errors: dict[str, list[float]] | None = None) -> None:
    width = 0.8 / len(series)
    x = np.arange(len(groups))
    for i, (name, values) in enumerate(series.items()):
        err = errors[name] if errors else None
        ax.bar(x + (i - (len(series) - 1) / 2) * width, values, width * 0.92, label=name, color=SERIES[i],
               yerr=err, error_kw={"ecolor": TEXT, "elinewidth": 1, "capsize": 0})
    ax.set_xticks(x, groups)
    ax.tick_params(axis="x", length=0)


def solid_bars(container) -> None:
    """Draw the error bars of a dashed line as solid lines."""
    for bars in container.lines[2]:
        bars.set_linestyle("-")


def table(results_dir: Path, experiment: str, keys: list[str]) -> dict:
    return summarize(load_results(results_dir, experiment), keys)


def chart_e1(results_dir: Path, out: Path) -> None:
    keys = ["pehe_boost", "pehe_hour", "pehe_caption_in"]
    t = table(results_dir, "e1", keys)
    models = {"M0_gbm_facts_only": "Trees,\nfacts only", "M0b_mlp_facts_only": "MLP,\nfacts only", "M6_gbm": "Trees,\nlogits",
              "M2_slearner": "MLP,\nlogits", "M3_tarnet": "TARNet,\nlogits", "M4_dragonnet": "DragonNet,\nlogits",
              "M5_film": "FiLM,\nlogits", "M1_oracle": "MLP,\ntrue class"}
    names = {"pehe_boost": "Boost on or off", "pehe_hour": "New posting hour", "pehe_caption_in": "New caption length"}
    fig, ax = figure("Adding the ViT's logits halves the error of 'what if' answers")
    grouped_bars(ax, list(models.values()), {names[k]: [t[m][k][0] for m in models] for k in keys},
                 {names[k]: [t[m][k][1] for m in models] for k in keys})
    ax.set_ylabel("Error of the predicted change (PEHE)")
    legend_above(ax, 3)
    save(fig, out / "e1_pehe.png")


def chart_class_effects(results_dir: Path, out: Path) -> None:
    results = load_results(results_dir, "e1")
    def mean_effect(case: str, key: str) -> np.ndarray:
        return np.mean([r[key] for r in results if r["case"] == case], axis=0)
    truth = mean_effect("M2_slearner", "class_effect_true")
    fig, ax = figure("The head finds which classes gain most from a boost")
    grouped_bars(ax, list(C.CIFAR10_CLASSES), {
        "Trees, facts only": mean_effect("M0_gbm_facts_only", "class_effect_pred"),
        "MLP on ViT logits": mean_effect("M2_slearner", "class_effect_pred"),
        "MLP on true class": mean_effect("M1_oracle", "class_effect_pred"),
    })
    ax.tick_params(axis="x", labelsize=11)
    x = np.arange(10)
    ax.hlines(truth, x - 0.42, x + 0.42, colors=TEXT, linewidth=2.2, label="True effect")
    ax.set_ylabel("Average boost effect (log engagement)")
    legend_above(ax, 4)
    save(fig, out / "class_effects.png")


def chart_e2(results_dir: Path, out: Path) -> None:
    t = table(results_dir, "e2", ["ate_error_boost"])
    fig, ax = figure("When content decides who gets boosted, the facts-only model drifts")
    for i, (model, name) in enumerate({"M0_gbm_facts_only": "Trees, facts only", "M2_slearner": "MLP on ViT logits",
                                       "M4_dragonnet": "DragonNet on ViT logits"}.items()):
        mean = [t[f"{model}_g{g}"]["ate_error_boost"][0] for g in GAMMAS]
        std = [t[f"{model}_g{g}"]["ate_error_boost"][1] for g in GAMMAS]
        solid_bars(ax.errorbar(GAMMAS, mean, yerr=std, color=SERIES[i], linewidth=2, marker="o", markersize=7, capsize=0,
                    markeredgecolor="white", markeredgewidth=1.5, label=name, linestyle="--" if i == 2 else "-"))
    ax.set_xlabel("Confounding strength γ (0 = the class has no say in the boost)")
    ax.set_ylabel("Error of the average boost effect")
    legend_above(ax, 3)
    save(fig, out / "e2_confounding.png")


def chart_representations(results_dir: Path, out: Path) -> None:
    keys = ["pehe_boost", "pehe_boost_vit_right", "pehe_boost_vit_wrong"]
    t = table(results_dir, "e3", keys)
    reps = {"none": "Nothing", "argmax": "Top class", "probs": "Probabilities", "logits": "Logits", "cls": "CLS vector\n(384 numbers)",
            "oracle": "True class"}
    names = {"pehe_boost": "All test images", "pehe_boost_vit_right": "ViT right", "pehe_boost_vit_wrong": "ViT wrong"}
    fig, ax = figure("Soft outputs help most on the images the ViT gets wrong")
    grouped_bars(ax, list(reps.values()), {names[k]: [t[f"slearner_{r}"][k][0] for r in reps] for k in keys},
                 {names[k]: [t[f"slearner_{r}"][k][1] for r in reps] for k in keys})
    ax.set_ylabel("Error of the boost effect (PEHE)")
    legend_above(ax, 3)
    save(fig, out / "e3_representations.png")


def chart_e4(results_dir: Path, out: Path) -> None:
    t = table(results_dir, "e4", ["pehe_boost"])
    fig, ax = figure("More labeled posts help, but the head flattens out early")
    for i, (model, name) in enumerate({"M6_gbm": "Trees on ViT logits", "M2_slearner": "MLP on ViT logits",
                                       "M1_oracle": "MLP on true class"}.items()):
        mean = [t[f"{model}_n{n}"]["pehe_boost"][0] for n in TRAIN_IMAGES]
        std = [t[f"{model}_n{n}"]["pehe_boost"][1] for n in TRAIN_IMAGES]
        solid_bars(ax.errorbar(TRAIN_IMAGES, mean, yerr=std, color=SERIES[i], linewidth=2, marker="o", markersize=7, capsize=0,
                    markeredgecolor="white", markeredgewidth=1.5, label=name, linestyle="--" if i == 2 else "-"))
    ax.set_xscale("log")
    ax.set_xticks(TRAIN_IMAGES, [f"{n:,}" for n in TRAIN_IMAGES])
    ax.minorticks_off()
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Training images (4 posts each)")
    ax.set_ylabel("Error of the boost effect (PEHE)")
    legend_above(ax, 3)
    save(fig, out / "e4_data_size.png")


def chart_e6(results_dir: Path, out: Path) -> None:
    normal = table(results_dir, "e1", ["pehe_boost_pets"])
    dropped = table(results_dir, "e6", ["pehe_boost_pets"])
    models = {"M2_slearner": "MLP on ViT logits", "M4_dragonnet": "DragonNet on ViT logits", "M1_oracle": "MLP on true class"}
    fig, ax = figure("No boosted pets in training, no answer for boosted pets")
    grouped_bars(ax, list(models.values()), {
        "All posts in training": [normal[m]["pehe_boost_pets"][0] for m in models],
        "No boosted cats or dogs": [dropped[m]["pehe_boost_pets"][0] for m in models],
    }, {
        "All posts in training": [normal[m]["pehe_boost_pets"][1] for m in models],
        "No boosted cats or dogs": [dropped[m]["pehe_boost_pets"][1] for m in models],
    })
    ax.set_ylabel("Error of the boost effect on pets (PEHE)")
    legend_above(ax, 2)
    save(fig, out / "e6_overlap.png")


def chart_e8(results_dir: Path, features_dir: Path, out: Path) -> None:
    t = table(results_dir, "e8", ["pehe_boost", "pehe_hour"])
    acc = [100 * ImageFeatures.load(features_dir / f"{b}.npz").accuracy for b in C.BACKBONES]
    fig, ax = figure("A better ViT gives better counterfactuals")
    for i, (key, name) in enumerate({"pehe_boost": "Boost question", "pehe_hour": "Hour question"}.items()):
        mean = [t[f"slearner_{b}"][key][0] for b in C.BACKBONES]
        std = [t[f"slearner_{b}"][key][1] for b in C.BACKBONES]
        solid_bars(ax.errorbar(acc, mean, yerr=std, color=SERIES[i], linewidth=2, marker="o", markersize=7, capsize=0,
                    markeredgecolor="white", markeredgewidth=1.5, label=name, linestyle="--" if i else "-"))
    top = max(t[f"slearner_{b}"][k][0] for b in C.BACKBONES for k in ("pehe_boost", "pehe_hour"))
    for a, b in zip(acc, C.BACKBONES):
        ax.annotate(b.removeprefix("vit_"), (a, top * 1.08), ha="center", fontsize=10, color=MUTED)
    ax.set_ylim(0, top * 1.18)
    ax.set_xlabel("ViT test accuracy (%)")
    ax.set_ylabel("Error of the predicted change (PEHE)")
    legend_above(ax, 2)
    save(fig, out / "e8_ladder.png")


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    style()
    chart_e1(args.results_dir, args.out_dir)
    chart_class_effects(args.results_dir, args.out_dir)
    chart_e2(args.results_dir, args.out_dir)
    chart_representations(args.results_dir, args.out_dir)
    chart_e4(args.results_dir, args.out_dir)
    chart_e6(args.results_dir, args.out_dir)
    chart_e8(args.results_dir, args.features_dir, args.out_dir)
    charts = sorted(args.out_dir.glob("*.png"))
    print("charts:", ", ".join(p.name for p in charts))
    if args.copy_to:
        args.copy_to.mkdir(parents=True, exist_ok=True)
        for p in charts:
            shutil.copy2(p, args.copy_to / p.name)


if __name__ == "__main__":
    main()
