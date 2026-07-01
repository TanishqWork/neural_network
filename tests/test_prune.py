"""Tests for the self-pruning mechanism."""

import numpy as np

from nn import Linear, ReLU, Sequential
from optim import Adam
from prune import cubic_sparsity, Pruner
from train.data import make_spirals, train_test_split
from train.loop import train


def test_cubic_schedule_shape():
    # before start -> initial; after end -> final; monotone in between
    assert cubic_sparsity(0, 10, 100, 0.9) == 0.0
    assert cubic_sparsity(100, 10, 100, 0.9) == 0.9
    mid = cubic_sparsity(55, 10, 100, 0.9)
    assert 0.0 < mid < 0.9
    # cubic ramps fast early: past the halfway step it's already > half target
    assert cubic_sparsity(55, 10, 100, 0.9) > 0.45


def test_pruning_hits_budget_and_is_honest():
    X, y = make_spirals(points_per_class=150, n_classes=3, noise=0.2, seed=0)
    Xtr, ytr, Xte, yte = train_test_split(X, y, test_frac=0.2, seed=0)

    rng = np.random.default_rng(0)
    net = Sequential(Linear(2, 64, rng=rng), ReLU(),
                     Linear(64, 64, rng=rng), ReLU(),
                     Linear(64, 3, rng=rng))
    opt = Adam(net.parameters(), lr=1e-2)

    steps_per_epoch = int(np.ceil(len(ytr) / 32))
    total_steps = 80 * steps_per_epoch
    pruner = Pruner(net, opt, final_sparsity=0.8,
                    start_step=int(0.1 * total_steps),
                    end_step=int(0.8 * total_steps),
                    prune_every=steps_per_epoch, criterion="saliency")

    history = train(net, opt, Xtr, ytr, Xte, yte,
                    epochs=80, batch_size=32, seed=0, pruner=pruner)

    # 1. hit the budget (within a small tolerance)
    assert pruner.current_sparsity() >= 0.78
    # 2. honest masking: every pruned weight is a REAL zero
    for l in net.linear_layers():
        assert np.all(l.W.data[l.mask == 0] == 0.0)
    # 3. still accurate despite removing 80% of connections
    assert history["test_acc"][-1] > 0.7
