"""Empirical Pareto dominance for pairs of quantities to minimize."""

import numpy as np


def dominates(ca, ra, cb, rb):
    """True iff point A = (ca, ra) dominates B = (cb, rb)."""
    return ca <= cb and ra <= rb and (ca < cb or ra < rb)


def nondominated_mask(compute, risk):
    """Boolean mask of nondominated points among (compute, risk) pairs."""
    compute = np.asarray(compute, dtype=float)
    risk = np.asarray(risk, dtype=float)
    n = len(compute)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if j != i and dominates(compute[j], risk[j],
                                    compute[i], risk[i]):
                keep[i] = False
                break
    return keep
