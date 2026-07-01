"""The spirals dataset, generated from scratch with NumPy (no downloads).

Each class is an interleaved spiral arm. The arms wrap around each other, so a
linear model cannot separate them -- you need a real non-linear network, which
makes it a good, small, fast classification task to show off training and
pruning.
"""

import numpy as np


def make_spirals(points_per_class=200, n_classes=3, noise=0.2, seed=0):
    """Return X of shape (points_per_class*n_classes, 2) and integer labels y."""
    rng = np.random.default_rng(seed)
    X = np.zeros((points_per_class * n_classes, 2))
    y = np.zeros(points_per_class * n_classes, dtype=np.int64)
    for c in range(n_classes):
        ix = range(points_per_class * c, points_per_class * (c + 1))
        r = np.linspace(0.0, 1.0, points_per_class)                 # radius
        t = (np.linspace(c * 4, (c + 1) * 4, points_per_class)      # angle
             + rng.standard_normal(points_per_class) * noise)
        X[ix] = np.c_[r * np.sin(t), r * np.cos(t)]
        y[ix] = c
    # shuffle so batches are mixed
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def train_test_split(X, y, test_frac=0.2, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    n_test = int(len(y) * test_frac)
    te, tr = idx[:n_test], idx[n_test:]
    return X[tr], y[tr], X[te], y[te]
