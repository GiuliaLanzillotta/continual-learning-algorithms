"""Common learner interface.

A learner's output after task t may depend only on the task datasets
D_1, ..., D_t it has received, its retained state, and internal randomness.
It is never given alpha, the rank schedule, task coefficients, the horizon,
future observations, or the generator seed.
"""

from abc import ABC, abstractmethod

import numpy as np

# Common optimization recipe: every gradient-based
# method performs exactly M_UPDATES parameter updates per task, never
# depending on buffer occupancy, capacity, alpha, regime, horizon, task
# index, or seed. BASE_BATCH is the fixed current-minibatch size b0 of the
# non-replay gradient methods; M_UPDATES * BASE_BATCH >= L so the current
# task can be covered completely.
M_UPDATES = 200
BASE_BATCH = 32

# Learner-seed namespace. The runner records the replicate seed as the
# environment seed and passes each stochastic learner ONLY a derived seed:
#     derive_learner_seed(seed, method_tag, *knobs)
#       = SeedSequence((LEARNER_NAMESPACE, seed, method_tag, *knobs))
#         .generate_state(1, uint64)[0]
# This is explicit and stable (no Python hash), distinct from the
# environment streams (entropy (seed, tag in {1,2,3}, t)), and varies
# across replicates, methods, and resource configurations. Inside a
# learner, independent substreams are drawn per role via
# SeedSequence((internal_seed, role)).
LEARNER_NAMESPACE = 9001
ROLE_MINIBATCH = 1
ROLE_REPLAY_PERM = 2
ROLE_RESERVOIR = 3
ROLE_SUBSPACE = 4
ROLE_TASK_SELECT = 5


def derive_learner_seed(seed, method_tag, *knobs):
    """Derived learner seed: deterministic, namespaced, never the raw
    environment seed."""
    ss = np.random.SeedSequence(
        entropy=(LEARNER_NAMESPACE, int(seed), int(method_tag),
                 *(int(k) for k in knobs)))
    return int(ss.generate_state(1, dtype=np.uint64)[0])


def role_rng(internal_seed, role):
    """Deterministic substream of a learner's internal seed for one role."""
    return np.random.default_rng(
        np.random.SeedSequence(entropy=(int(internal_seed), int(role))))


class MinibatchCycler:
    """Cycles through independently shuffled complete passes of n indices.

    Each new pass draws one fresh random permutation, charged at n ops (one
    random draw per element; index bookkeeping is uncharged). A requested
    batch may span a pass boundary, in which case the next pass starts with
    a fresh, independent shuffle -- repeated visits therefore occur only
    through complete shuffled passes, and any prefix of k*n draws visits
    every index exactly k times."""

    def __init__(self, n, rng, counter):
        self.n = int(n)
        self.rng = rng
        self.counter = counter
        self._perm = None
        self._pos = self.n  # forces a shuffle on the first draw

    def next(self, b):
        out = []
        need = int(b)
        while need > 0:
            if self._pos >= self.n:
                self._perm = self.rng.permutation(self.n)
                self.counter.add(self.n)
                self._pos = 0
            take = min(need, self.n - self._pos)
            out.append(self._perm[self._pos:self._pos + take])
            self._pos += take
            need -= take
        return np.concatenate(out)


def scan_current_active(X, counter):
    """Zero-test every entry of the current task's inputs and return the
    boolean column-activity mask. Charges L*D comparisons (convention v2)."""
    counter.add(X.shape[0] * X.shape[1])
    return np.any(X != 0.0, axis=0)


class HistoricalActiveSet:
    """Retained activity mask over ambient coordinates, discovered from
    observed data only. Comparing a task's activity against the mask charges
    D ops; activating Delta new coordinates charges 2*Delta standalone
    writes (mask update + index appends)."""

    def __init__(self, dim):
        self.dim = dim
        self.mask = np.zeros(dim, dtype=bool)
        self.idx = []  # ambient indices in activation order

    def update(self, seen_mask, counter):
        """Fold the current task's activity in; return newly active indices."""
        new = np.flatnonzero(seen_mask & ~self.mask)  # D comparisons
        counter.add(self.dim)
        if new.size:
            self.mask[new] = True
            self.idx.extend(int(j) for j in new)
            counter.add(2 * int(new.size))
        return new

    def cols(self):
        return np.asarray(self.idx, dtype=int)


class ContinualLearner(ABC):
    @abstractmethod
    def update(self, X, y):
        """Process one task dataset (exactly one update per task)."""

    @abstractmethod
    def predict(self, X):
        """Predictions on inputs X (ambient dimension 128)."""

    @property
    @abstractmethod
    def theta(self):
        """Current 128-dim parameter vector (zeros on dormant coordinates)."""

    @abstractmethod
    def cost_state(self):
        """Return (task_ops, cumulative_ops) under the costs.py convention."""

    def log_state(self):
        """Method-specific result-schema fields for the last update (e.g.,
        gradient_steps, inner_updates, replay and projection fields).
        Fields not returned here stay null in the result row."""
        return {}
