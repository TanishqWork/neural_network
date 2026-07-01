"""Honest cost accounting for a (possibly pruned) network.

We count multiply-accumulates (MACs) in the Linear layers. Each weight is one
MAC per input sample, so:
    dense MACs  = total number of weights
    active MACs = number of surviving (mask==1) weights

IMPORTANT HONESTY NOTE (see DESIGN.md): our forward pass stores weights as dense
NumPy arrays and multiplies by zeros for pruned connections, so this is a
*theoretical* work reduction (fewer non-zero MACs / fewer real parameters), NOT
a measured wall-clock speedup. A real speedup needs a sparse kernel or
structured pruning; we do not claim one.
"""


def flop_report(net):
    total = 0
    active = 0
    for l in net.linear_layers():
        total += l.W.data.size
        active += int(l.mask.sum())
    return {
        "params_total": total,
        "params_active": active,
        "dense_macs_per_sample": total,
        "active_macs_per_sample": active,
        "mac_reduction": 1.0 - active / total if total else 0.0,
    }
