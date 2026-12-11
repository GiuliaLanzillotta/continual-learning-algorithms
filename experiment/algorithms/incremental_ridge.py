"""Fit prefix ridge regression by incorporating one task at a time."""

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.linalg.blas import dgemv, dsyrk

from costs import OpCounter
from environment import AMBIENT_DIM
from environment import LAMBDA
from .base import ContinualLearner, HistoricalActiveSet, scan_current_active


class IncrementalRidge(ContinualLearner):
    """Maintain the lower Gram triangle and input--target product."""

    def __init__(self, lam=LAMBDA, dim=AMBIENT_DIM):
        self.lam = lam
        self._theta = np.zeros(dim)
        self._active = HistoricalActiveSet(dim)
        self._gram = np.zeros((0, 0), order="F")
        self._rhs = np.zeros(0)
        self.counter = OpCounter()

    def update(self, X, y):
        self.counter.start_task()
        task_size = X.shape[0]
        previous_rank = len(self._active.idx)
        seen = scan_current_active(X, self.counter)
        new = self._active.update(seen, self.counter)
        cols = self._active.cols()
        rank = len(cols)

        if new.size:
            gram = np.zeros((rank, rank), order="F")
            gram[:previous_rank, :previous_rank] = self._gram
            new_diagonal = np.arange(previous_rank, rank)
            gram[new_diagonal, new_diagonal] = self.lam
            rhs = np.zeros(rank)
            rhs[:previous_rank] = self._rhs
            self._gram, self._rhs = gram, rhs
            # One write per element of the logically expanded state.
            self.counter.add(rank * rank + rank)

        if not rank:
            return

        active_inputs = np.asfortranarray(X[:, cols])
        self.counter.add(task_size * rank)
        self._gram = dsyrk(1.0, active_inputs, trans=1, lower=1, beta=1.0,
                           c=self._gram, overwrite_c=True)
        self._rhs = dgemv(1.0, active_inputs, y, trans=1, beta=1.0,
                          y=self._rhs, overwrite_y=True)
        self.counter.add(task_size * (rank * (rank + 1) // 2 + rank))

        factor = cholesky(self._gram.copy(order="F"), lower=True,
                          overwrite_a=True, check_finite=False)
        theta = solve_triangular(factor, self._rhs.copy(), lower=True,
                                 overwrite_b=True, check_finite=False)
        theta = solve_triangular(factor, theta, trans="T", lower=True,
                                 overwrite_b=True, check_finite=False)
        factorization = rank * (rank + 1) * (rank + 2) // 6
        triangular_solves = rank * (rank + 1)
        self.counter.add(rank * rank + rank + factorization + triangular_solves)
        self._theta[cols] = theta
        self.counter.add(rank)

    def predict(self, X):
        return X @ self._theta

    @property
    def theta(self):
        return self._theta.copy()

    def cost_state(self):
        return self.counter.task_ops(), self.counter.cumulative

    def log_state(self):
        return {"gradient_steps": 0, "inner_updates": int(bool(self._active.idx))}
