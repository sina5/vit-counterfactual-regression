"""Step 2: train the regression heads on the cached features and score their counterfactuals.

The outcome is SIMULATED from the causal model in vitcf/scm.py. The images and ViT features are real.

Examples:
    uv run python projects/01_counterfactual_heads/run_experiments.py --smoke
    uv run python projects/01_counterfactual_heads/run_experiments.py --exp e1
    uv run python projects/01_counterfactual_heads/run_experiments.py --exp e1 e2 e3 --seeds 0 1 2
    uv run python projects/01_counterfactual_heads/run_experiments.py --exp e1 --summary-only
"""

import argparse
from pathlib import Path

from vitcf import constants as C
from vitcf.experiments import EXPERIMENTS, Runner, load_results, summarize

TABLE_KEYS = ["factual_rmse", "pehe_boost", "ate_error_boost", "pehe_hour", "pehe_caption", "pehe_caption_in",
              "pehe_followers", "pehe_joint", "coverage90_boost", "coverage90_boost_scaled", "band_scale90_boost"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", nargs="+", choices=EXPERIMENTS, default=["e1"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--features-dir", type=Path, default=C.FEATURES_DIR)
    parser.add_argument("--force", action="store_true", help="rerun cases that already have results")
    parser.add_argument("--smoke", action="store_true", help="tiny settings, to a separate folder")
    parser.add_argument("--summary-only", action="store_true", help="print the tables from saved results")
    return parser.parse_args()


def print_table(experiment: str, results_dir: Path) -> None:
    table = summarize(load_results(results_dir, experiment), TABLE_KEYS)
    header = "case".ljust(30) + "".join(k.removeprefix("pehe_")[:12].rjust(14) for k in TABLE_KEYS)
    print(f"\n{experiment}\n{header}")
    for case, metrics in table.items():
        cells = "".join(
            (f"{metrics[k][0]:.3f}+-{metrics[k][1]:.3f}" if k in metrics else "-").rjust(14) for k in TABLE_KEYS
        )
        print(case.ljust(30) + cells)


def main() -> None:
    args = parse_args()
    results_dir = C.RUNS_DIR / ("smoke" if args.smoke else "results")
    runner = Runner(args.features_dir, results_dir, smoke=args.smoke, force=args.force)
    for experiment in args.exp:
        if not args.summary_only:
            runner.run(experiment, args.seeds)
        print_table(experiment, results_dir)


if __name__ == "__main__":
    main()
