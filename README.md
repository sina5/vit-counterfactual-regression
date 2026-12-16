# vit-counterfactual-regression

Counterfactual outcome regression on top of a frozen Vision Transformer (ViT).

The ViT is the CIFAR-10 model from [vit-cifar10-from-scratch](https://github.com/sina5/vit-cifar10-from-scratch). Its weights do not change. A small regression head takes the ViT's 10 output logits plus facts about the photo that the ViT never saw, such as the posting hour or a paid boost. The head predicts an outcome. Then the head answers "what if" questions: the same photo with a different fact. The project measures how well the head finds the change in the outcome, and how that change depends on the image content.

NOTE: The images are real CIFAR-10 test images. The side facts and the outcome are simulated from a known causal model. A real dataset has only one outcome per photo, so it cannot score a counterfactual. With a known model, every counterfactual has an exact true value.

## Status

| Part | State |
|------|-------|
| Frozen backbone and feature extraction | Done |
| Simulated outcome model (`vitcf/scm.py`) | Done |
| Regression heads, training and metrics | Done |
| Experiments E1 to E8 | Done, 3 seeds; E5 reads the E1 and E3 results |
| Export for the browser demos, with a JS and Python parity test | Done |
| Charts | Done |

## Setup

You need [uv](https://docs.astral.sh/uv/) and an NVIDIA driver that supports CUDA 12.8. A CPU also works for the feature extraction, but it is slower.

```bash
uv sync --group dev
uv run pytest
```

## Checkpoints

The scripts read the ViT checkpoints from `checkpoints/<name>.pt`. Git ignores this folder.

1. Train the ablation ladder in `vit-cifar10-from-scratch`, or download the checkpoints from the releases page of this repo.
2. Copy `vit_p8_naive.pt`, `vit_p4_aug.pt`, `vit_p4_aug_warmup.pt` and `vit_p4_long.pt` to `checkpoints/`.

You can also give another folder with `--checkpoint-dir`.

## Run

```bash
# Cache the logits, the CLS vector and two pixel statistics for every backbone
uv run python projects/01_counterfactual_heads/run_extract.py
```

The script downloads CIFAR-10 to `data/` on first use. It writes `runs/features/<backbone>.npz`. Git ignores `data/` and `runs/`. To use a CIFAR-10 copy that you already have, give its folder with `--data-dir`.

```bash
# E7 also needs the features of the 50,000 CIFAR-10 training images, which the ViT trained on
uv run python projects/01_counterfactual_heads/run_extract.py --backbones vit_p4_long --cifar-train
```

```bash
# Check the pipeline (a few epochs on 500 images, to runs/smoke/)
uv run python projects/01_counterfactual_heads/run_experiments.py --smoke

# The main comparison, then the other studies, each with 3 seeds
uv run python projects/01_counterfactual_heads/run_experiments.py --exp e1
uv run python projects/01_counterfactual_heads/run_experiments.py --exp e2 e3 e4 e6 e7 e8

# Print the tables again from the saved results
uv run python projects/01_counterfactual_heads/run_experiments.py --exp e1 --summary-only
```

The experiments write one JSON file per case and seed to `runs/results/<experiment>/`. Finished cases are skipped, so you can stop a run and start it again.

```bash
# Files for the browser demos (to runs/web/), then check that the JS model gives the Python answers
uv run python projects/01_counterfactual_heads/export_web.py
node web/parity_test.cjs

# Charts (to runs/charts/)
uv run python projects/01_counterfactual_heads/make_charts.py
```

`export_web.py` trains one 5-member S-learner on seed 0 and writes its weights as float16. The parity test needs Node.js 18 or later.

## The simulated world

Each photo becomes a post on a social feed. The outcome is the log of its engagement. These side facts are simulated for each post:

- The boost is a paid promotion (0 or 1). Vehicles get boosted more often, wild animals less often, and big accounts more often. The `gamma` value sets how strongly the class decides the boost.
- The posting hour is a number from 0 to 24.
- The caption length is a number of words from 0 to 60.
- The follower count is a log10 value from 2 to 6.
- The weekend flag is 0 or 1.

The effect of every fact depends on the class: each class has its own best hour, its own response to a long caption and its own gain from a boost. The full formula and the per-class table are in `vitcf/scm.py`. The heads see only the ViT output and the facts. They never see the true class.

## Models

| Id | Model | Image input |
|----|-------|-------------|
| M0 | Gradient-boosted trees on the facts only | none |
| M0b | MLP on the facts only | none |
| M1 | MLP on the true class and pixel statistics (upper bound) | perfect |
| M2 | S-learner MLP on logits and facts | logits |
| M3 | TARNet | logits |
| M4 | DragonNet | logits |
| M5 | FiLM head: the logits scale and shift the hidden units of an MLP on the facts | logits |
| M6 | Gradient-boosted trees on logits and facts | logits |

Each neural model is an ensemble of 5 heads with different seeds. The spread of the ensemble is far too narrow to be a 90% band: it covers the true boost effect for only 30% to 50% of the test posts. The metrics also report how much wider the band must be to cover 90% of the validation posts. This needs the true effect, so you can compute it only with a simulated outcome.

## Metrics

- Factual RMSE compares the prediction with the recorded (noisy) outcome. The noise has a standard deviation of 0.3, so no model can get below 0.3.
- PEHE is the root mean squared error of the predicted change for each post, for one "what if" question. The questions are: add or remove the boost, move the posting hour, change the caption length, change the follower count, and change all facts at once.
- The caption question has two versions. `caption` asks about any length from 0 to 60 words, so most questions are outside the training range. `caption_in` draws the new length from the same habits as the training posts.
- ATE error is the error of the average predicted change of the boost.

## Layout

```
vitcf/
  constants.py     every default value (paths, splits, backbone names)
  models/vit.py    the ViT definition, copied from vit-cifar10-from-scratch
  backbone.py      loads a checkpoint as a frozen model
  features.py      logits, CLS vector, pixel statistics, image splits
  scm.py           the simulated side facts and outcome
  dataset.py       rows (image representation plus facts) and the "what if" questions
  heads.py         S-learner, TARNet, DragonNet and FiLM heads
  learners.py      deep ensembles and gradient-boosted trees with one interface
  metrics.py       factual RMSE, PEHE, ATE error, band coverage
  experiments.py   the experiments as lists of cases
projects/01_counterfactual_heads/
  run_extract.py      step 1: cache the features of each backbone
  run_experiments.py  step 2: train the heads and score them
  export_web.py       step 3: files for the browser demos and the parity fixture
  make_charts.py      step 4: the charts of the blog post
web/
  cfmodel.js       the head and the simulated world in JavaScript
  demos.js         the four interactive demos of the blog post
  parity_test.cjs  checks cfmodel.js against the Python answers
tests/             pytest suite (CPU only, no downloads)
```

## License

The code is licensed under the [Apache License 2.0](LICENSE).
