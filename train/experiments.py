"""Part 4: the evidence.

Sweeps sparsity x method x seed, then writes:
  - results/pareto_runs.json      every individual run
  - results/pareto_summary.csv    mean +/- std accuracy per (method, sparsity)
  - results/pareto.png            accuracy vs achieved sparsity (with error bars)
  - results/cost.csv              theoretical cost at each sparsity
  - results/claim.txt             the falsifiable claim, computed from the data

Run:  uv run python -m train.experiments
"""

import csv
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from nn import Linear, ReLU, Sequential
from optim import Adam
from prune import Pruner, flop_report
from train.data import make_spirals, train_test_split
from train.loop import train

SEEDS = list(range(16))
SPARSITIES = [0.0, 0.5, 0.75, 0.9, 0.95, 0.97, 0.99]
METHODS = ["saliency", "magnitude"]
EPOCHS = 120
BATCH = 32
DATA_SEED = 0
NOISE = 0.3
RESULTS_DIR = "results"


def build_net(rng):
    # A modestly-sized net: big enough to solve spirals, small enough that at
    # high sparsity every connection matters -- so the criterion choice shows.
    return Sequential(Linear(2, 24, rng=rng), ReLU(),
                      Linear(24, 24, rng=rng), ReLU(),
                      Linear(24, 3, rng=rng))


def run_one(method, sparsity, seed):
    # data is fixed across runs; the seed varies init + batch order
    X, y = make_spirals(points_per_class=200, n_classes=3, noise=NOISE,
                        seed=DATA_SEED)
    Xtr, ytr, Xte, yte = train_test_split(X, y, test_frac=0.2, seed=DATA_SEED)

    rng = np.random.default_rng(seed)
    net = build_net(rng)
    opt = Adam(net.parameters(), lr=1e-2)

    pruner = None
    if sparsity > 0.0:
        spe = int(math.ceil(len(ytr) / BATCH))
        total_steps = EPOCHS * spe
        pruner = Pruner(net, opt, final_sparsity=sparsity,
                        start_step=int(0.1 * total_steps),
                        end_step=int(0.8 * total_steps),
                        prune_every=spe, criterion=method)

    hist = train(net, opt, Xtr, ytr, Xte, yte, epochs=EPOCHS,
                 batch_size=BATCH, seed=seed, pruner=pruner)

    cost = flop_report(net)
    return {
        "method": method,
        "target_sparsity": sparsity,
        "seed": seed,
        "test_acc": hist["test_acc"][-1],
        "achieved_sparsity": (pruner.current_sparsity() if pruner else 0.0),
        "params_active": cost["params_active"],
        "params_total": cost["params_total"],
        "mac_reduction": cost["mac_reduction"],
    }


def summarize(runs):
    """mean/std test_acc and mean achieved sparsity per (method, target)."""
    summary = {}
    for m in METHODS:
        for s in SPARSITIES:
            accs = [r["test_acc"] for r in runs
                    if r["method"] == m and r["target_sparsity"] == s]
            achieved = [r["achieved_sparsity"] for r in runs
                        if r["method"] == m and r["target_sparsity"] == s]
            summary[(m, s)] = {
                "acc_mean": float(np.mean(accs)),
                "acc_std": float(np.std(accs, ddof=1)),   # sample std
                "achieved_mean": float(np.mean(achieved)),
                "n": len(accs),
            }
    return summary


def make_claim(summary):
    """Pick the sparsity with the strongest saliency-vs-magnitude effect and
    decide if it is real with a two-sample t-test.

    "Real or noise?" is a question about the difference in MEANS, so we compare
    the gap to the standard ERROR of the difference (std / sqrt(n)), not the raw
    run-to-run std. |t| > 2 is roughly 95% confidence.
    """
    best = None
    for s in SPARSITIES:
        if s == 0.0:
            continue
        sal = summary[("saliency", s)]
        mag = summary[("magnitude", s)]
        gap = sal["acc_mean"] - mag["acc_mean"]
        se = math.sqrt(sal["acc_std"] ** 2 / sal["n"]
                       + mag["acc_std"] ** 2 / mag["n"])
        t = gap / se if se > 0 else 0.0
        if best is None or abs(t) > abs(best["t"]):
            best = {"s": s, "gap": gap, "se": se, "t": t, "sal": sal, "mag": mag}

    s, gap, se, t = best["s"], best["gap"], best["se"], best["t"]
    sal, mag = best["sal"], best["mag"]
    real = abs(t) > 2.0
    verdict = (f"REAL (|t|={abs(t):.1f} > 2, ~95% confidence)" if real
               else f"WITHIN NOISE (|t|={abs(t):.1f} <= 2)")
    return (
        f"Falsifiable claim (data-backed, {len(SEEDS)} seeds):\n"
        f"At an achieved sparsity of ~{sal['achieved_mean']:.0%} "
        f"(target {s:.0%}), saliency (|w*g|) pruning retains "
        f"{sal['acc_mean']:.1%} +/- {sal['acc_std']:.1%} test accuracy "
        f"vs {mag['acc_mean']:.1%} +/- {mag['acc_std']:.1%} for magnitude "
        f"pruning.\n"
        f"Gap = {gap:+.1%}, standard error = {se:.1%}, t = {t:.1f}  ->  "
        f"{verdict}.\n"
    )


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    runs = []
    for method in METHODS:
        for sparsity in SPARSITIES:
            for seed in SEEDS:
                r = run_one(method, sparsity, seed)
                runs.append(r)
                print(f"{method:9s} target={sparsity:.2f} seed={seed} "
                      f"acc={r['test_acc']:.3f} "
                      f"achieved={r['achieved_sparsity']:.3f}")

    with open(os.path.join(RESULTS_DIR, "pareto_runs.json"), "w") as f:
        json.dump(runs, f, indent=2)

    summary = summarize(runs)

    # summary CSV
    with open(os.path.join(RESULTS_DIR, "pareto_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "target_sparsity", "achieved_sparsity_mean",
                    "acc_mean", "acc_std"])
        for m in METHODS:
            for s in SPARSITIES:
                d = summary[(m, s)]
                w.writerow([m, s, f"{d['achieved_mean']:.4f}",
                            f"{d['acc_mean']:.4f}", f"{d['acc_std']:.4f}"])

    # cost CSV (theoretical) -- same for both methods, use saliency runs
    with open(os.path.join(RESULTS_DIR, "cost.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target_sparsity", "params_active", "params_total",
                    "mac_reduction"])
        for s in SPARSITIES:
            rr = [r for r in runs
                  if r["method"] == "saliency" and r["target_sparsity"] == s]
            w.writerow([s, int(np.mean([r["params_active"] for r in rr])),
                        rr[0]["params_total"],
                        f"{np.mean([r['mac_reduction'] for r in rr]):.4f}"])

    # Pareto plot
    fig, ax = plt.subplots(figsize=(7, 5))
    for m, color in zip(METHODS, ["C0", "C1"]):
        xs = [summary[(m, s)]["achieved_mean"] for s in SPARSITIES]
        ys = [summary[(m, s)]["acc_mean"] for s in SPARSITIES]
        es = [summary[(m, s)]["acc_std"] for s in SPARSITIES]
        ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=m, color=color)
    ax.set_xlabel("achieved sparsity")
    ax.set_ylabel("test accuracy")
    ax.set_title(f"Sparsity-accuracy Pareto ({len(SEEDS)} seeds, mean +/- std)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "pareto.png"), dpi=120)

    claim = make_claim(summary)
    with open(os.path.join(RESULTS_DIR, "claim.txt"), "w") as f:
        f.write(claim)
    print("\n" + claim)


if __name__ == "__main__":
    main()
