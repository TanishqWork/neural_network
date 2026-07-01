"""The mini-batched training loop, written from scratch.

A `pruner` can be passed in (used from Step 6 on); it exposes a step() called
once per optimizer step to update masks on schedule. For plain Part 2 training
it is simply None.
"""

import numpy as np

from engine.tensor import Tensor, softmax_cross_entropy


def accuracy(net, X, y):
    logits = net(Tensor(X))
    preds = np.argmax(logits.data, axis=1)
    return float((preds == y).mean())


def train(net, opt, Xtr, ytr, Xte, yte, epochs=150, batch_size=32,
          seed=0, pruner=None, verbose=False):
    rng = np.random.default_rng(seed)
    n = len(ytr)
    history = {"epoch": [], "train_loss": [], "train_acc": [],
               "test_acc": [], "sparsity": []}

    for ep in range(epochs):
        idx = rng.permutation(n)
        batch_losses = []
        for start in range(0, n, batch_size):
            b = idx[start:start + batch_size]
            xb, yb = Tensor(Xtr[b]), ytr[b]

            opt.zero_grad()
            loss = softmax_cross_entropy(net(xb), yb)
            loss.backward()
            opt.step()
            if pruner is not None:
                pruner.step()            # update masks on schedule
            batch_losses.append(float(loss.data))

        history["epoch"].append(ep)
        history["train_loss"].append(float(np.mean(batch_losses)))
        history["train_acc"].append(accuracy(net, Xtr, ytr))
        history["test_acc"].append(accuracy(net, Xte, yte))
        history["sparsity"].append(pruner.current_sparsity() if pruner else 0.0)
        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            print(f"epoch {ep:3d}  loss {history['train_loss'][-1]:.4f}  "
                  f"train_acc {history['train_acc'][-1]:.3f}  "
                  f"test_acc {history['test_acc'][-1]:.3f}  "
                  f"sparsity {history['sparsity'][-1]:.2f}")
    return history
