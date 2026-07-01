"""Entry point / signpost. The real work runs via the scripts in train/.

    uv run pytest -q                      # Part 1: gradient-check + masked tests
    uv run python -m train.train_baseline # Part 2: dense training + learning curve
    uv run python -m train.train_pruned   # Part 3: self-pruning to 90% sparsity
    uv run python -m train.experiments    # Part 4: Pareto sweep + falsifiable claim
    uv run python -m train.train_regrow   # Bonus: pruning with RigL-style regrowth

See README.md and DESIGN.md for details and derivations.
"""


def main():
    print(__doc__)


if __name__ == "__main__":
    main()
