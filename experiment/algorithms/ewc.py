"""Diagonal and full-GGN online EWC for the controlled regression experiment."""

import numpy as np

from costs import OpCounter
from environment import AMBIENT_DIM, TASK_SIZE
from environment import LAMBDA as RIDGE_LAMBDA
from .base import (BASE_BATCH, M_UPDATES, ROLE_MINIBATCH, ROLE_SUBSPACE,
                   ContinualLearner, MinibatchCycler, role_rng)

class DiagonalEWC(ContinualLearner):
    """Online diagonal EWC with ridge-initialized importance."""

    def __init__(self, lam_ewc, lr, steps=M_UPDATES, batch=BASE_BATCH,
                 sample_size=1024, internal_seed=0, dim=AMBIENT_DIM,
                 lam_ridge=RIDGE_LAMBDA, task_size=TASK_SIZE,
                 normalized=False):
        self.lam_ewc = float(lam_ewc)
        self.lr = float(lr)
        self.normalized = bool(normalized)
        self.t = 0
        self.steps = int(steps)
        self.batch = batch
        self.sample_size = int(sample_size)
        self.dim = dim
        self.rng_minibatch = role_rng(internal_seed, ROLE_MINIBATCH)
        self.rng_sample = role_rng(internal_seed, ROLE_SUBSPACE)
        self.omega = np.full(dim, lam_ridge / task_size)  # H_0 diag
        self._ridge_init_uncharged = True
        self.anchor = np.zeros(dim)
        self._theta = np.zeros(dim)
        self.counter = OpCounter()
        self._last_task_ops = 0

    def update(self, X, y):
        self.counter.start_task()
        L = X.shape[0]
        b0 = self.batch
        D = self.dim
        if self._ridge_init_uncharged:        # D one-time diag writes
            self.counter.add(D)
            self._ridge_init_uncharged = False

        self.t += 1
        if self.normalized:
            lr_eff = self.lr / self.t                 # 1 divide
            self.counter.add(1)
        else:
            lr_eff = self.lr
        th = self._theta.copy()                       # D gather
        self.counter.add(D)
        c1 = 2.0 * lr_eff / b0                        # mult + div
        c2 = lr_eff * self.lam_ewc                    # mult
        self.counter.add(3)

        cycler = MinibatchCycler(L, self.rng_minibatch, self.counter)
        for _ in range(self.steps):
            ids = cycler.next(b0)
            Xb = X[ids]                               # b0*D gather
            yb = y[ids]                               # b0 gather
            self.counter.add(b0 * D + b0)
            resid = Xb @ th - yb                      # b0*D
            g = Xb.T @ resid                          # b0*D
            p = self.omega * (th - self.anchor)       # D (subtract free)
            th = th - c1 * g - c2 * p                 # 2*D fused
            self.counter.add(2 * b0 * D + 3 * D)

        self._theta = th                              # D scatter
        self.counter.add(D)

        # Importance estimation + consolidation, AFTER training
        # (standard anchor update: the approximate theta_t becomes the
        # anchor, so finite-m error propagates).
        sp = min(self.sample_size, L)
        if sp < L:
            ids = self.rng_sample.choice(L, size=sp, replace=False)
            Xs = X[ids]                               # sp draws + sp*D
            self.counter.add(sp + sp * D)
        else:
            Xs = X
        f_hat = np.sum(Xs * Xs, axis=0) / sp          # sp*D + D divides
        self.counter.add(sp * D + D)
        self.omega = self.omega + f_hat               # D state writes
        self.counter.add(D)
        self.anchor = self._theta.copy()              # D copies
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


class FullGGNEWC(ContinualLearner):
    """Online full-GGN EWC with ridge-initialized curvature."""

    def __init__(self, lam_ewc, lr, steps=M_UPDATES, batch=BASE_BATCH,
                 sample_size=1024, internal_seed=0, dim=AMBIENT_DIM,
                 lam_ridge=RIDGE_LAMBDA, task_size=TASK_SIZE,
                 normalized=False):
        self.lam_ewc = float(lam_ewc)
        self.lr = float(lr)
        self.normalized = bool(normalized)
        self.t = 0
        self.steps = int(steps)
        self.batch = batch
        self.sample_size = int(sample_size)
        self.dim = dim
        self.rng_minibatch = role_rng(internal_seed, ROLE_MINIBATCH)
        self.rng_sample = role_rng(internal_seed, ROLE_SUBSPACE)
        self.H = (lam_ridge / task_size) * np.eye(dim)  # H_0
        self._ridge_init_uncharged = True
        self.anchor = np.zeros(dim)
        self._theta = np.zeros(dim)
        self.counter = OpCounter()
        self._last_task_ops = 0

    def update(self, X, y):
        self.counter.start_task()
        L = X.shape[0]
        b0 = self.batch
        D = self.dim
        if self._ridge_init_uncharged:        # D one-time diag writes
            self.counter.add(D)
            self._ridge_init_uncharged = False

        self.t += 1
        if self.normalized:
            lr_eff = self.lr / self.t                 # 1 divide
            self.counter.add(1)
        else:
            lr_eff = self.lr
        th = self._theta.copy()                       # D gather
        self.counter.add(D)
        c1 = 2.0 * lr_eff / b0                        # mult + div
        c2 = lr_eff * self.lam_ewc                    # mult
        self.counter.add(3)

        cycler = MinibatchCycler(L, self.rng_minibatch, self.counter)
        for _ in range(self.steps):
            ids = cycler.next(b0)
            Xb = X[ids]                               # b0*D gather
            yb = y[ids]                               # b0 gather
            self.counter.add(b0 * (D + 1))
            resid = Xb @ th - yb                      # b0*D
            g = Xb.T @ resid                          # b0*D
            p = self.H @ (th - self.anchor)           # D*D (subtract free)
            th = th - c1 * g - c2 * p                 # 2*D fused
            self.counter.add(2 * b0 * D + D * D + 2 * D)

        self._theta = th                              # D scatter
        self.counter.add(D)

        sp = min(self.sample_size, L)
        if sp < L:
            ids = self.rng_sample.choice(L, size=sp, replace=False)
            Xs = X[ids]                               # sp draws + sp*D
            self.counter.add(sp + sp * D)
        else:
            Xs = X
        gram = (Xs.T @ Xs) / sp                       # sp*D*D + D*D divides
        self.counter.add(sp * D * D + D * D)
        self.H = self.H + gram                        # D*D state writes
        self.counter.add(D * D)
        self.anchor = self._theta.copy()              # D copies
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
