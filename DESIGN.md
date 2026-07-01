# DESIGN.md

This document answers the four required design questions and records the key
derivations behind the implementation.

---

## 1. Derive the importance criterion and why it approximates the loss change

We want to remove the connections whose removal hurts the loss least. So for
each weight $w_i$ we estimate $\Delta L_i$, the increase in loss if that weight
is set to zero.

Setting $w_i \to 0$ is a perturbation $\delta w_i = -w_i$. Taylor-expand the
loss around the current weights:

$$\Delta L_i = L(w + \delta w) - L(w) \approx g_i\,\delta w_i + \tfrac{1}{2} H_{ii}\,\delta w_i^2 + \dots$$

where $g_i = \partial L / \partial w_i$ and $H_{ii}$ is the Hessian diagonal.

**First-order term**, substituting $\delta w_i = -w_i$:

$$\Delta L_i \approx -g_i\,w_i \quad\Longrightarrow\quad \text{saliency}_i = |g_i\,w_i| = |\text{weight} \times \text{gradient}|.$$

So `|w · g|` is the first-order estimate of the loss increase from removing a
connection. This is [prune/criteria.py](prune/criteria.py) `weight_times_grad`.

**Why this term is the right one *during* training.** The first-order term
vanishes only at a converged minimum ($g_i \approx 0$), where you would need the
second-order Optimal-Brain-Damage term $\tfrac{1}{2}H_{ii}w_i^2$. But we prune
*while training*, where $g_i \neq 0$, so the first-order term is both meaningful
and cheap (the gradient is already computed by `backward()`).

**Why it beats magnitude.** Magnitude pruning (`|w|`) is the special case that
assumes every gradient is equal; it ignores that a small weight on a sensitive
path can matter more than a large idle one. Magnitude is nonetheless a *strong*
baseline because well-trained weights tend to grow in proportion to importance.

**A practical correction we made.** A single-minibatch gradient is noisy, and
raw `|w·g|` measured on one batch actually *loses* to magnitude on our task.
We therefore score with an exponential moving average of the gradient, so the
criterion approximates $|w \cdot \mathbb{E}[g]|$. This denoised estimate beats
magnitude with statistical significance at high sparsity (Part 4: +19.3 points
at 97% sparsity, $t = 4.0$ over 16 seeds). See
[prune/pruner.py](prune/pruner.py) `_update_ema`.

### Schedule

We prune gradually on a **cubic sparsity ramp** (Zhu & Gupta, 2017),
[prune/schedule.py](prune/schedule.py):

$$s_t = s_f + (s_i - s_f)\left(1 - \frac{t - t_0}{t_1 - t_0}\right)^3.$$

Cubic prunes aggressively early (the network is redundant, removals are cheap)
and gently late (survivors are load-bearing; leave training steps between cuts
so the network re-adapts). One-shot pruning at the end is the weaker answer: it
gives the network no chance to recover from the removals.

---

## 2. What does the engine compute as "the gradient of a masked weight," and why is that right?

A masked layer computes an **effective weight** $W_{\text{eff}} = W \odot M$,
where $M$ is a binary mask (0 = pruned). Because that multiply is a node in the
graph, the chain rule gives

$$\frac{\partial L}{\partial W} = \frac{\partial L}{\partial W_{\text{eff}}} \odot M.$$

So **the gradient of a masked weight is exactly zero**. This is the right
choice for *updates*: a pruned weight receives no gradient, so the optimizer
never moves it, and it stays a real zero. We verify this both analytically and
by finite differences in [tests/test_masked.py](tests/test_masked.py)
(perturbing a masked weight cannot change the loss).

**The subtlety — two different gradients.** There is a *second* gradient,
$\partial L / \partial W_{\text{eff}}$, which is **non-zero even at pruned
positions** (it is the gradient before the mask multiply). We expose it as
`Linear.dense_grad()`. It answers a different question — "how much would the loss
change if this dead connection came back?" — and it is exactly the signal RigL
regrowth needs. So:

- **update gradient** = $\partial L/\partial W$ = masked → drives weight updates,
- **dense gradient** = $\partial L/\partial W_{\text{eff}}$ = unmasked → drives regrowth decisions.

Conflating them is a classic bug. See [tests/test_regrow.py](tests/test_regrow.py).

**Optimizer state.** Zeroing the gradient is not enough. Leftover Adam moments
($m$, $v$) will keep nudging a pruned weight off zero, and a revived connection
would then inherit stale, decayed moments and take a wild step — "silently
corrupting training." So on prune/revive we reset the optimizer state for those
positions ([optim/optimizers.py](optim/optimizers.py) `reset_state`). Revived
weights re-enter at zero with fresh $m = v = 0$, so they grow gently.
[tests/test_optim.py](tests/test_optim.py) demonstrates both the correct
behavior *and* the bug it prevents (a weight that drifts off zero without the
reset).

---

## 3. Where does the autodiff engine bottleneck, and how would you optimize it?

The engine is **tensor-level**: each node wraps a whole NumPy array, so the
heavy arithmetic (matmul, exp, sums) runs in NumPy's C code. This is a
deliberate choice over a *scalar* engine (one node per number, micrograd-style),
which would spend almost all its time in Python object and closure overhead.

Given that, the remaining bottlenecks are Python-level, not math-level:

1. **Graph construction & traversal per step.** Every forward builds a fresh
   graph and every `backward()` re-runs a DFS topological sort. For a static
   architecture this is redundant.
2. **Grad allocations.** Each op allocates new gradient arrays; `_unbroadcast`
   allocates intermediates. This churns memory.
3. **The Python prune loop.** `_drop_lowest` / `_grow_highest` iterate positions
   in Python; the scheduled `_prune_to` is already vectorised and cheap.

How I would optimize, in order:
- **Cache the topological order** for the (static) graph and reuse it across
  steps instead of re-sorting.
- **Pre-allocate and reuse grad buffers**; operate in place where safe.
- **Fuse ops** (e.g. linear + activation) to cut node count and allocations.
- Vectorise the regrowth top-k with `np.argpartition` instead of a Python sort.
- For very large models, move to a batched-graph / operator-fusion design, which
  is essentially what production frameworks do.

---

## 4. How would you serve a self-pruned model in a multi-tenant inference service at scale (thousands of req/s)?

**First, the honest part — unstructured sparsity does not speed up a dense
matmul.** Our zeros still get multiplied on a standard CPU/GPU dense kernel.
Real serving speedups need one of:

- **Structured pruning** — remove whole neurons/channels so the weight matrices
  physically shrink. This gives genuine, portable wall-clock and memory wins on
  standard hardware, at some accuracy cost vs unstructured sparsity.
- **Sparse kernels / hardware sparsity** — CSR/blocked-sparse matmul, or
  hardware-supported patterns (e.g. 2:4 structured sparsity on recent NVIDIA).

For a real AQUA-style service I would therefore prune **structurally** for
deployment (or distill the unstructured-sparse model into a smaller dense one),
and stack **quantization** on top for further, orthogonal cost reduction.

**Multi-tenant concerns beyond the kernel:**
- **Memory footprint** — a 4× smaller model means 4× more tenant models resident
  or larger batches; pruning directly buys serving density.
- **Batching** — batch requests across tenants to keep the matmuls efficient;
  watch tail latency / SLOs.
- **Model management** — versioning, hot-swap, and cold-start for many
  per-tenant models.
- **Consistency** — the served (sparse/quantized) model must reproduce the
  offline accuracy we validated; hence the reproducible, seeded evaluation here.

The through-line: the same honesty we apply to Part 4's cost numbers is what
keeps a production claim ("this model is 4× cheaper") from being wrong.

---

## Weight initialization (Part 2 justification)

Linear layers use **He/Kaiming normal**, $\text{std} = \sqrt{2/\text{fan\_in}}$
([nn/layers.py](nn/layers.py)). The factor 2 compensates for ReLU zeroing about
half the activations, keeping activation variance roughly constant across layers
— which prevents the vanishing/exploding signals that cause NaNs. Biases start
at zero. Combined with the numerically stable softmax-cross-entropy, training is
stable with no NaNs (`results/baseline_history.json`).
