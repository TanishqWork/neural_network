"""Part 2 baseline: train a dense MLP on spirals, save the learning curve.

Run:  uv run python -m train.train_baseline
Outputs:  results/baseline_history.json  and  results/baseline_learning_curve.png
"""

import json
import os

import matplotlib
matplotlib.use("Agg")           # headless backend, no display needed
import matplotlib.pyplot as plt
import numpy as np

from nn import Linear, ReLU, Sequential
from optim import Adam
from train.data import make_spirals, train_test_split
from train.loop import train

SEED = 0
RESULTS_DIR = "results"


def build_net(rng):
    return Sequential(
        Linear(2, 64, rng=rng),
        ReLU(),
        Linear(64, 64, rng=rng),
        ReLU(),
        Linear(64, 3, rng=rng),
    )


def main():
    X, y = make_spirals(points_per_class=200, n_classes=3, noise=0.2, seed=SEED)
    Xtr, ytr, Xte, yte = train_test_split(X, y, test_frac=0.2, seed=SEED)

    rng = np.random.default_rng(SEED)
    net = build_net(rng)
    opt = Adam(net.parameters(), lr=1e-2)

    history = train(net, opt, Xtr, ytr, Xte, yte,
                    epochs=150, batch_size=32, seed=SEED, verbose=True)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "baseline_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(history["epoch"], history["train_loss"])
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].set_title("Training loss")
    ax[1].plot(history["epoch"], history["train_acc"], label="train")
    ax[1].plot(history["epoch"], history["test_acc"], label="test")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy"); ax[1].set_title("Accuracy")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "baseline_learning_curve.png"), dpi=120)

    print(f"\nfinal train_acc={history['train_acc'][-1]:.3f}  "
          f"test_acc={history['test_acc'][-1]:.3f}")


if __name__ == "__main__":
    main()
