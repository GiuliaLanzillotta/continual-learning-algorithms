"""Current-task fine-tuning with a dense fixed-width predictor.

All methods share the same linear predictor f_theta(x) = x^T theta.
Fine-tuning maintains a DENSE 128-dimensional parameter vector from the
start and performs conventional dense D-dimensional arithmetic: no
active-coordinate discovery, no restriction of gradients, gathers, or
updates to active coordinates, and no rank or rank-schedule information.
Multiplications involving zero-valued inactive coordinates are paid for,
as a standard dense implementation would. (Adaptivity to the discovered
effective dimension is an algorithmic capability reserved to the RLS
reference.) Its task-update compute is therefore constant in t and
identical across alpha.

Recipe: exactly m = M_UPDATES minibatch SGD updates per task on shuffled
current-task minibatches of size b0 = BASE_BATCH.

Per-task operation count (costs.py convention v2), with D = 128, L the
task size, m = M_UPDATES, b0 = BASE_BATCH, P = shuffle passes started
(= ceil(m*b0 / L) on a fresh task):

    ops(task) = 2                   constant c = 2*lr/b0 (mult + div)
              + 2*D                 theta working-copy gather + scatter
              + P*L                 shuffle draws
              + m * ( b0*(D+1)      minibatch gathers (x rows + y)
                    + 2*b0*D        forward residual + gradient
                    + D )           fused parameter update
"""

import numpy as np

from costs import OpCounter
from environment import AMBIENT_DIM
from .base import (BASE_BATCH, M_UPDATES, ROLE_MINIBATCH, ContinualLearner,
                   MinibatchCycler, role_rng)

DEFAULT_LR = 1.0


class CurrentTaskFineTune(ContinualLearner):
    def __init__(self, lr=DEFAULT_LR, steps=M_UPDATES, batch=BASE_BATCH,
                 internal_seed=0, dim=AMBIENT_DIM):
        self.lr = lr
        self.steps = steps
        self.batch = batch
        self.dim = dim
        self.rng_minibatch = role_rng(internal_seed, ROLE_MINIBATCH)
        self._theta = np.zeros(dim)
        self.counter = OpCounter()
        self._last_task_ops = 0

    def update(self, X, y):
        self.counter.start_task()
        L = X.shape[0]
        b0 = self.batch
        D = self.dim

        th = self._theta.copy()                       # D gather
        self.counter.add(D)
        c = 2.0 * self.lr / b0                        # mult + div
        self.counter.add(2)

        cycler = MinibatchCycler(L, self.rng_minibatch, self.counter)
        for _ in range(self.steps):
            ids = cycler.next(b0)
            Xb = X[ids]                               # b0*D gather
            yb = y[ids]                               # b0 gather
            self.counter.add(b0 * D + b0)
            resid = Xb @ th - yb                      # b0*D
            g = Xb.T @ resid                          # b0*D
            th = th - c * g                           # D fused
            self.counter.add(2 * b0 * D + D)

        self._theta = th                              # D scatter
        self.counter.add(D)
        self._last_task_ops = self.counter.task_ops()

    def predict(self, X):
        return X @ self._theta

    @property
    def theta(self):
        return self._theta.copy()

    def cost_state(self):
        return self._last_task_ops, self.counter.cumulative

    def log_state(self):
        return {"gradient_steps": self.steps,
                "current_minibatch_size": self.batch,
                "total_minibatch_size": self.batch}
