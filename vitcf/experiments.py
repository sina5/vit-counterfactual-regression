"""The experiments of the plan as lists of cases. Each case is one model on one kind of rows, for one seed.

Results go to runs/results/<experiment>/<case>_s<seed>.json. Finished cases are skipped, so a run can stop and restart.
"""

import json
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch

from vitcf import constants as C
from vitcf import scm
from vitcf.dataset import RowSettings, Rows, build_rows
from vitcf.features import ImageFeatures, train_on_seen_images
from vitcf.learners import BoostingLearner, NeuralLearner, TrainSettings
from vitcf.metrics import evaluate


@dataclass(frozen=True)
class Case:
    """One model, one representation, one set of row settings."""

    name: str
    model: str  # a head name from vitcf.heads, or "gbm" / "gbm_facts_only"
    rows: RowSettings = field(default_factory=RowSettings)
    backbone: str = C.DEFAULT_BACKBONE
    drop_boosted_pets: bool = False  # E6: no boosted cats or dogs in the training rows
    seen_images: bool = False  # E7: head train and val rows from images the ViT trained on


def model_cases(models: dict[str, tuple[str, str]], **row_overrides) -> list[Case]:
    """Cases from {case name: (model, representation)}."""
    return [Case(name, model, RowSettings(representation=rep, **row_overrides)) for name, (model, rep) in models.items()]


MAIN_MODELS = {
    "M0_gbm_facts_only": ("gbm_facts_only", "none"),
    "M0b_mlp_facts_only": ("slearner", "none"),
    "M1_oracle": ("slearner", "oracle"),
    "M2_slearner": ("slearner", "logits"),
    "M3_tarnet": ("tarnet", "logits"),
    "M4_dragonnet": ("dragonnet", "logits"),
    "M5_film": ("film", "logits"),
    "M6_gbm": ("gbm", "logits"),
}
GAMMAS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
TRAIN_IMAGES = (500, 1000, 3000, 6000)


def experiment_cases(name: str) -> list[Case]:
    """Return the cases of one experiment."""
    if name == "e1":
        return model_cases(MAIN_MODELS)
    if name == "e2":
        models = {k: MAIN_MODELS[k] for k in ("M0_gbm_facts_only", "M1_oracle", "M2_slearner", "M4_dragonnet")}
        return [c for g in GAMMAS for c in model_cases({f"{k}_g{g}": v for k, v in models.items()}, gamma=g)]
    if name == "e3":
        reps = ("none", "argmax", "probs", "logits", "cls", "oracle")
        return model_cases({f"slearner_{rep}": ("slearner", rep) for rep in reps})
    if name == "e4":
        models = {k: MAIN_MODELS[k] for k in ("M1_oracle", "M2_slearner", "M6_gbm")}
        return [c for n in TRAIN_IMAGES for c in model_cases({f"{k}_n{n}": v for k, v in models.items()}, train_images=n)]
    if name == "e6":
        models = {k: MAIN_MODELS[k] for k in ("M1_oracle", "M2_slearner", "M4_dragonnet")}
        return [replace(c, drop_boosted_pets=True) for c in model_cases(models)]
    if name == "e8":
        return [
            Case(f"slearner_{b}", "slearner", RowSettings(representation="logits"), backbone=b) for b in C.BACKBONES
        ]
    if name == "e7":
        cases = model_cases({f"slearner_{rep}_unseen": ("slearner", rep) for rep in ("logits", "probs")})
        cases += [replace(c, name=c.name.replace("unseen", "seen"), seen_images=True) for c in cases]
        return cases
    raise KeyError(f"unknown experiment '{name}'")


EXPERIMENTS = ("e1", "e2", "e3", "e4", "e6", "e7", "e8")


def make_learner(case: Case, train: TrainSettings, device: torch.device, seed: int, smoke: bool):
    if case.model == "gbm":
        return BoostingLearner(use_image=True, seed=seed, smoke=smoke)
    if case.model == "gbm_facts_only":
        return BoostingLearner(use_image=False, seed=seed, smoke=smoke)
    return NeuralLearner(case.model, train, device, seed)


def drop_boosted_pets(rows: Rows) -> Rows:
    keep = ~((scm.PET[rows.labels] == 1) & (rows.facts.boost == 1))
    return rows.take(np.flatnonzero(keep))


class Runner:
    """Runs the cases of an experiment over seeds and saves one JSON file per case and seed."""

    def __init__(self, features_dir: Path, results_dir: Path, smoke: bool = False, force: bool = False) -> None:
        self.features_dir, self.results_dir = features_dir, results_dir
        self.smoke, self.force = smoke, force
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.train = TrainSettings().smoke() if smoke else TrainSettings()
        self._features: dict[str, ImageFeatures] = {}

    def features(self, backbone: str, seen_images: bool = False) -> ImageFeatures:
        key = backbone + ("_cifar_train" if seen_images else "")
        if key not in self._features:
            test_set = ImageFeatures.load(self.features_dir / f"{backbone}.npz")
            if seen_images:
                test_set = train_on_seen_images(test_set, ImageFeatures.load(self.features_dir / f"{key}.npz"))
            self._features[key] = test_set
        return self._features[key]

    def run(self, experiment: str, seeds: list[int]) -> None:
        folder = self.results_dir / experiment
        folder.mkdir(parents=True, exist_ok=True)
        for case in experiment_cases(experiment):
            for seed in seeds:
                path = folder / f"{case.name}_s{seed}.json"
                if path.exists() and not self.force:
                    continue
                path.write_text(json.dumps(self.run_case(case, seed), indent=1), encoding="utf-8")

    def run_case(self, case: Case, seed: int) -> dict:
        settings = replace(case.rows, seed=seed)
        if self.smoke:
            settings = replace(settings, draws_per_image=1, train_images=min(settings.train_images or 500, 500))
        rows = build_rows(self.features(case.backbone, case.seen_images), settings)
        train = drop_boosted_pets(rows["train"]) if case.drop_boosted_pets else rows["train"]
        start = time.perf_counter()
        learner = make_learner(case, self.train, self.device, seed, self.smoke).fit(train, rows["val"])
        seconds = time.perf_counter() - start
        result = evaluate(learner, rows["test"], seed, val=rows["val"])
        result.update(
            case=case.name, model=case.model, backbone=case.backbone, seed=seed, train_rows=len(train),
            train_seconds=seconds, rows=asdict(settings), drop_boosted_pets=case.drop_boosted_pets,
            seen_images=case.seen_images,
            epochs=getattr(learner, "epochs_trained", None),
        )
        print(f"{case.name:28s} s{seed}  PEHE boost {result['pehe_boost']:.3f}  hour {result['pehe_hour']:.3f}  "
              f"ATE err {result['ate_error_boost']:.3f}  ({seconds:.0f} s)")
        return result


def load_results(results_dir: Path, experiment: str) -> list[dict]:
    """Read every result file of one experiment."""
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((results_dir / experiment).glob("*.json"))]


def summarize(results: list[dict], keys: list[str]) -> dict[str, dict[str, tuple[float, float, int]]]:
    """Mean, standard deviation and seed count of some metrics, per case."""
    by_case: dict[str, list[dict]] = {}
    for r in results:
        by_case.setdefault(r["case"], []).append(r)
    return {
        case: {k: (float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs])), len(rs)) for k in keys if k in rs[0]}
        for case, rs in by_case.items()
    }
