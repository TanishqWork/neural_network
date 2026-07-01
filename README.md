# The Self-Pruning Network

A small neural-network library written **from scratch in pure NumPy** — a
reverse-mode autodiff engine, layers, an Adam optimizer, and a training loop —
used to train a classifier that **prunes away its own least-important
connections while it trains**, under a hard sparsity budget, and then **proves**
(with committed numbers) that the result is both sparse and accurate.

Everything is implemented by hand. No PyTorch / TensorFlow / JAX / Keras, and no
autodiff, pruning, or neural-network library is used anywhere in the core.

## Dataset & scikit-learn

The task is the classic **two-dimensional spirals** classification problem. It
is **generated from scratch with NumPy** (see [train/data.py](train/data.py)) —
no download, no dataset library.

**scikit-learn is not used at all** in this project (not for data, models,
training, gradients, or metrics). It is therefore not a dependency.

## Install

Using [uv](https://docs.astral.sh/uv/) (preferred):

```bash
uv sync
```

Or with pip:

```bash
pip install -r requirements.txt
```

## Reproduce everything

All randomness is seeded, so a clean clone reproduces the reported numbers.

| Goal | Command |
|------|---------|
| **Gradient-check tests** (Part 1) | `uv run pytest -q` |
| **Part 2 — dense training** (learning curve) | `uv run python -m train.train_baseline` |
| **Part 3 — self-pruning to 90%** | `uv run python -m train.train_pruned` |
| **Part 4 — Pareto sweep + claim** | `uv run python -m train.experiments` |
| Bonus — pruning **with regrowth** | `uv run python -m train.train_regrow` |

(Replace `uv run` with `python` if you installed via pip.)

## Layout

```
engine/      Part 1: Tensor, ops, backward(), stable softmax-CE
nn/          Part 2: Linear (with prune mask), ReLU/Tanh, Sequential
optim/       Part 2: Adam & SGD, with a state-reset hook for pruning
prune/       Part 3/4: importance criteria, cubic schedule, Pruner, cost report
train/       data, training loop, and the runnable scripts above
tests/       gradient checks, the masked-weight correctness tests, more
results/      committed plots and raw numbers for Part 4
DESIGN.md    derivations and the four required design questions
```

## Results

**Part 2 (dense baseline, 2-64-64-3 MLP):** ~99.2% test accuracy on spirals,
smooth learning curve, no NaNs — see `results/baseline_learning_curve.png`.

**Part 3 (self-pruning, same net to 90% sparsity):** ~99.2% test accuracy with
only **442 / 4416** weights active (10× smaller, no accuracy loss) — see
`results/pruned_curves.png`.

**Part 4 (controlled comparison, 2-24-24-3 MLP, 16 seeds):** saliency `|w·g|`
pruning vs pure magnitude pruning. We use a *smaller* network here on purpose:
the large network is so over-parameterised that any criterion works until ~99%,
which hides the effect. The falsifiable claim (`results/claim.txt`):

> At ~97% achieved sparsity, saliency `|w·g|` pruning retains **72.7% ± 13.2%**
> test accuracy vs **53.3% ± 13.9%** for magnitude pruning (16 seeds).
> Gap = +19.3%, standard error 4.8%, **t = 4.0 → real at ~95% confidence.**

Below ~90% sparsity the two methods are statistically tied — the difference only
appears past the accuracy knee. See `results/pareto.png`.

## Honesty note on cost

Pruned weights are stored as real zeros in dense NumPy arrays, so the forward
pass still multiplies by them. Our cost numbers (active parameters, non-zero
MACs) are therefore a **theoretical** work reduction, **not** a measured
wall-clock speedup. A real speedup needs a sparse kernel or structured pruning —
we do not claim one. See [DESIGN.md](DESIGN.md).

## The math

The importance criterion is derived (first-order Taylor expansion), the
masked-weight gradient is justified, and the serving-at-scale question is
answered in [DESIGN.md](DESIGN.md).
