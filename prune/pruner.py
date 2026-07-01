"""The Pruner: removes least-important connections gradually during training.

It is driven from the training loop via step(), called once per optimizer step.
On a pruning event it:
  1. reads the cubic schedule for the target sparsity at this step,
  2. scores currently-active weights with the chosen criterion,
  3. sets the lowest-scoring ones to a REAL zero (mask=0, weight=0), and
  4. resets those weights' optimizer state so stale momentum can't revive them.

Sparsity is global (weights from all Linear layers are ranked together), so the
network decides for itself which layers to thin out.
"""

import numpy as np

from .criteria import CRITERIA
from .schedule import cubic_sparsity


class Pruner:
    def __init__(self, net, optimizer, final_sparsity, start_step, end_step,
                 prune_every, criterion="saliency",
                 allow_regrow=False, regrow_fraction=0.3):
        self.layers = net.linear_layers()
        self.opt = optimizer
        self.final_sparsity = final_sparsity
        self.start_step = start_step
        self.end_step = end_step
        self.prune_every = prune_every
        self.criterion = CRITERIA[criterion]
        self.criterion_name = criterion
        self.allow_regrow = allow_regrow
        self.regrow_fraction = regrow_fraction
        self.step_count = 0
        self.total = sum(l.W.data.size for l in self.layers)
        # A single minibatch gradient is noisy. We keep an exponential moving
        # average of the gradient per weight so the saliency estimate |w * g|
        # approximates |w * E[g]| -- a far more stable importance signal.
        self.grad_beta = 0.9
        self.grad_ema = [np.zeros_like(l.W.data) for l in self.layers]

    def _update_ema(self):
        b = self.grad_beta
        for i, l in enumerate(self.layers):
            self.grad_ema[i] = b * self.grad_ema[i] + (1.0 - b) * l.W.grad

    # ---- reporting ---------------------------------------------------------
    def active_params(self):
        return sum(int(l.mask.sum()) for l in self.layers)

    def current_sparsity(self):
        return 1.0 - self.active_params() / self.total

    # ---- schedule driver ---------------------------------------------------
    def step(self):
        self.step_count += 1
        self._update_ema()               # accumulate the smoothed gradient
        if self.step_count < self.start_step:
            return
        if (self.step_count - self.start_step) % self.prune_every != 0:
            return
        target = cubic_sparsity(self.step_count, self.start_step,
                                self.end_step, self.final_sparsity)
        self._prune_to(target)

        # RigL-style regrowth: swap some weak survivors for promising dead
        # connections, keeping sparsity constant. We stop regrowing near the
        # end (step >= end_step) so the final structure can settle -- a revived
        # connection perturbs the loss, so we want quiet time before finishing.
        if self.allow_regrow and self.step_count < self.end_step:
            k = int(self.regrow_fraction * self.active_params())
            if k > 0:
                dropped = self._drop_lowest(k)   # weak survivors -> pruned
                self._grow_highest(dropped)      # promising dead -> revived

    # ---- the actual cut ----------------------------------------------------
    def _prune_to(self, target_sparsity):
        n_target_pruned = int(round(target_sparsity * self.total))
        n_already_pruned = self.total - self.active_params()
        n_new = n_target_pruned - n_already_pruned
        if n_new <= 0:
            return

        # gather saliency scores of currently-active connections
        active_scores = [
            self.criterion(l.W.data, self.grad_ema[i])[l.mask.astype(bool)]
            for i, l in enumerate(self.layers)]
        concat = np.concatenate(active_scores)
        if n_new >= concat.size:
            threshold = np.inf                         # prune everything left
        else:
            # the n_new-th smallest score becomes the cut threshold
            threshold = np.partition(concat, n_new - 1)[n_new - 1]

        # apply: prune active weights scoring at/below the threshold
        for i, l in enumerate(self.layers):
            s = self.criterion(l.W.data, self.grad_ema[i])
            to_prune = l.mask.astype(bool) & (s <= threshold)
            l.mask[to_prune] = 0.0          # remove from forward pass
            l.W.data[to_prune] = 0.0        # a REAL zero, not a small weight
            self.opt.reset_state(l.W, to_prune)   # wipe stale momentum

    # ---- regrowth helpers (Step 7 bonus) -----------------------------------
    def _collect(self, value_fn, want_active):
        """List (value, layer_index, flat_index) over positions whose mask
        matches want_active (True = live connections, False = dead ones)."""
        entries = []
        for li, l in enumerate(self.layers):
            vals = value_fn(li, l).ravel()
            sel = l.mask.astype(bool) if want_active else ~l.mask.astype(bool)
            for fi in np.flatnonzero(sel):
                entries.append((vals[fi], li, fi))
        return entries

    def _drop_lowest(self, k):
        """Prune the k lowest-saliency LIVE connections. Returns count dropped."""
        entries = self._collect(
            lambda i, l: self.criterion(l.W.data, self.grad_ema[i]),
            want_active=True)
        entries.sort(key=lambda e: e[0])
        for _, li, fi in entries[:k]:
            l = self.layers[li]
            idx = np.unravel_index(fi, l.mask.shape)
            l.mask[idx] = 0.0
            l.W.data[idx] = 0.0
            self.opt.reset_state(l.W, idx)
        return min(k, len(entries))

    def _grow_highest(self, k):
        """Revive the k DEAD connections with the largest dense-gradient
        magnitude. Revived weights start at zero (gentle entry) with fresh
        optimizer state, so they don't jolt the loss."""
        entries = self._collect(
            lambda i, l: np.abs(l.dense_grad()), want_active=False)
        entries.sort(key=lambda e: -e[0])
        for _, li, fi in entries[:k]:
            l = self.layers[li]
            idx = np.unravel_index(fi, l.mask.shape)
            l.mask[idx] = 1.0
            l.W.data[idx] = 0.0                 # zero-init: enters gently
            self.opt.reset_state(l.W, idx)      # fresh moments, no wild step
