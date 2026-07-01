"""A fast smoke test that training actually learns (loss drops, accuracy rises)
and never produces NaNs."""

import numpy as np

from nn import Linear, ReLU, Sequential
from optim import Adam
from train.data import make_spirals, train_test_split
from train.loop import train


def test_training_learns_without_nans():
    X, y = make_spirals(points_per_class=100, n_classes=3, noise=0.2, seed=0)
    Xtr, ytr, Xte, yte = train_test_split(X, y, test_frac=0.2, seed=0)

    rng = np.random.default_rng(0)
    net = Sequential(Linear(2, 32, rng=rng), ReLU(), Linear(32, 3, rng=rng))
    opt = Adam(net.parameters(), lr=1e-2)

    history = train(net, opt, Xtr, ytr, Xte, yte,
                    epochs=40, batch_size=32, seed=0)

    assert not np.isnan(history["train_loss"]).any()
    assert history["train_loss"][-1] < history["train_loss"][0]   # loss dropped
    assert history["train_acc"][-1] > 0.7                         # >> chance (0.33)
