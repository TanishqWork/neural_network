"""Pruning schedule.

Cubic sparsity ramp (Zhu & Gupta, 2017). Sparsity grows from `initial` at
`start` to `final` at `end`, fast at first and gently later:

    s_t = s_f + (s_i - s_f) * (1 - (t - t0) / (t1 - t0))^3

Why cubic: early on the over-parameterised network is very redundant, so we can
remove a lot cheaply. Later, the survivors are load-bearing, so we prune slowly
and leave training steps between cuts for the network to recover. One-shot
pruning at the end gives the network no chance to adapt -- the weaker answer.
"""


def cubic_sparsity(step, start, end, final, initial=0.0):
    if step <= start:
        return initial
    if step >= end:
        return final
    p = (step - start) / (end - start)
    return final + (initial - final) * (1.0 - p) ** 3
