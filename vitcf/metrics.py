"""Scores for factual and counterfactual predictions against the known simulated truth."""

from typing import Protocol

import numpy as np

from vitcf import scm
from vitcf.dataset import Rows, counterfactual_queries

Z90 = 1.645


class Learner(Protocol):
    def predict_members(self, rows: Rows, facts: scm.SideFacts | None = None) -> np.ndarray: ...


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def band_scale(learner: Learner, rows: Rows, seed: int, level: float = 0.9) -> float:
    """How many ensemble standard deviations a band needs to cover the true boost effect at this level.

    This uses the true effect, so it is only possible with a simulated outcome. Run it on the val rows.
    """
    before, after = counterfactual_queries(rows, seed)["boost"]
    members = learner.predict_members(rows, after) - learner.predict_members(rows, before)
    truth = rows.truth(after) - rows.truth(before)
    ratio = np.abs(truth - members.mean(axis=0)) / np.maximum(members.std(axis=0, ddof=1), 1e-6)
    return float(np.quantile(ratio, level))


def evaluate(learner: Learner, rows: Rows, seed: int, val: Rows | None = None) -> dict:
    """Score one fitted learner on test rows.

    Returns factual RMSE, and for each 'what if' query: PEHE (the root mean squared error of the
    predicted change for each row) and the error of the average change. For the boost query it also
    returns per-class effects, PEHE on images the ViT gets right and wrong, and 90% band coverage.
    With val rows, it also scales the band on val (see band_scale) and reports its coverage on these rows.
    """
    factual = learner.predict_members(rows).mean(axis=0)
    out: dict = {
        "factual_rmse": rmse(factual, rows.y),
        "factual_rmse_noise_free": rmse(factual, rows.truth(rows.facts)),
        "noise_std": scm.NOISE_STD,
    }
    for name, (before, after) in counterfactual_queries(rows, seed).items():
        members = learner.predict_members(rows, after) - learner.predict_members(rows, before)
        pred, truth = members.mean(axis=0), rows.truth(after) - rows.truth(before)
        out[f"pehe_{name}"] = rmse(pred, truth)
        out[f"ate_error_{name}"] = float(abs(pred.mean() - truth.mean()))
        if name != "boost":
            continue
        out["ate_true_boost"] = float(truth.mean())
        out["ate_pred_boost"] = float(pred.mean())
        out["pehe_boost_vit_right"] = rmse(pred[rows.vit_correct], truth[rows.vit_correct])
        out["pehe_boost_vit_wrong"] = rmse(pred[~rows.vit_correct], truth[~rows.vit_correct])
        for group, mask in {"pets": scm.PET, "vehicles": scm.BOOST_TILT == 1, "wild": scm.BOOST_TILT == -1}.items():
            rows_in = np.asarray(mask, dtype=bool)[rows.labels]
            out[f"pehe_boost_{group}"] = rmse(pred[rows_in], truth[rows_in])
        out["class_effect_true"] = [float(truth[rows.labels == c].mean()) for c in range(10)]
        out["class_effect_pred"] = [float(pred[rows.labels == c].mean()) for c in range(10)]
        if len(members) > 1:
            half = Z90 * members.std(axis=0, ddof=1)
            out["coverage90_boost"] = float(np.mean(np.abs(truth - pred) <= half))
            if val is not None:
                std = members.std(axis=0, ddof=1)
                scale = band_scale(learner, val, seed)
                out["band_scale90_boost"] = scale
                out["coverage90_boost_scaled"] = float(np.mean(np.abs(truth - pred) <= scale * std))
                out["band_halfwidth_boost_scaled"] = float(np.mean(scale * std))
    return out
