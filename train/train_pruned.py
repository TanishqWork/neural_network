"""Part 3 self-pruning run: train while pruning to 90% sparsity, save curves.

Run:  uv run python -m train.train_pruned
Outputs:  results/pruned_history.json  and  results/pruned_curves.png
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from nn import Linear, ReLU, Sequential
from optim import Adam
from prune import Pruner
from train.data import make_spirals, train_test_split
from train.loop import train

SEED = 0
FINAL_SPARSITY = 0.9
EPOCHS = 150
BATCH = 32
RESULTS_DIR = "results"


def main():
    X, y = make_spirals(points_per_class=200, n_classes=3, noise=0.2, seed=SEED)
    Xtr, ytr, Xte, yte = train_test_split(X, y, test_frac=0.2, seed=SEED)

    rng = np.random.default_rng(SEED)
    net = Sequential(Linear(2, 64, rng=rng), ReLU(),
                     Linear(64, 64, rng=rng), ReLU(),
                     Linear(64, 3, rng=rng))
    opt = Adam(net.parameters(), lr=1e-2)

    steps_per_epoch = int(np.ceil(len(ytr) / BATCH))
    total_steps = EPOCHS * steps_per_epoch
    pruner = Pruner(net, opt, final_sparsity=FINAL_SPARSITY,
                    start_step=int(0.1 * total_steps),
                    end_step=int(0.8 * total_steps),
                    prune_every=steps_per_epoch, criterion="saliency")

    history = train(net, opt, Xtr, ytr, Xte, yte, epochs=EPOCHS,
                    batch_size=BATCH, seed=SEED, pruner=pruner, verbose=True)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "pruned_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(history["epoch"], history["sparsity"], color="crimson")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("sparsity")
    ax[0].set_title("Sparsity (cubic ramp)")
    ax[1].plot(history["epoch"], history["train_acc"], label="train")
    ax[1].plot(history["epoch"], history["test_acc"], label="test")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy")
    ax[1].set_title("Accuracy while pruning"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "pruned_curves.png"), dpi=120)

    print(f"\nfinal sparsity={pruner.current_sparsity():.3f}  "
          f"active_params={pruner.active_params()}/{pruner.total}  "
          f"test_acc={history['test_acc'][-1]:.3f}")


if __name__ == "__main__":
    main()
