"""GPM-style protected-subspace projection for a dense fixed-width predictor.

All methods share the same linear predictor f_theta(x) = x^T theta. A
linear GPM-style method (not canonical OGD) on the DENSE D = 128 space:
no active-coordinate discovery, no restriction of gradients or basis
rows to active coordinates, no rank or rank-schedule information;
multiplications with zero-valued inactive coordinates are paid for. The
protected rank q_t may grow -- through the data the method itself
observes, never through generator metadata -- and its compute grows with
q_t accordingly.

Training: exactly m = M_UPDATES minibatch SGD updates per task
(b0 = BASE_BATCH, shuffled passes), every gradient projected onto the
complement of the retained basis, g_perp = (I - U U^T) g. AFTER all
updates, the basis is expanded from a sample of the current task:
s' = min(s, L) examples uniformly without replacement (deterministic
ROLE_SUBSPACE substream; no draws when s' = L), residual
R = (I - U U^T) X_s^T, dimension-aware decomposition of the smaller Gram
matrix (D x D when D <= s', else s' x s' with left-vector recovery
u = R v / sigma), leading residual directions added until

    ||U^T X_s^T||_F^2 + sum_{j<=k} sigma_j^2 >= eta ||X_s^T||_F^2,

with eta = 1 the full-protection endpoint; reorthogonalization and the
numerical safeguards are preserved (two-sided: negligible directions,
sigma_j^2 <= 1e-12 * total, are never added; reorthogonalized columns
below tol are dropped). Tested settings: eta in {0.5, 0.8, 0.9, 0.95, 0.99,
1.0} x s in {64, 256, 1024}, all at the common m = 200.

Per-task operation count (convention v2), with D = 128, L the task size,
m = M_UPDATES, b0 = BASE_BATCH, q the basis rank at the start of the
task, s' = min(s, L), P = shuffle passes started:

  training:
    2                       constant c = 2*lr/b0
    + 2*D                   theta working-copy gather + scatter
    + P*L                   shuffle draws
    + m * ( b0*(D+1)        minibatch gathers
          + 2*b0*D          residual + gradient
          + [q>0] 2*D*q     the two projection matvecs
          + D )             fused update
  consolidation (after all updates):
    + [s' < L] (s' + s'*D)  sample draws + gathers
    + s'*D                  ||X_s||_F^2 squares
    + [q>0] 2*D*q*s'        residual construction
      else D*s'             working copy of X_s^T
    + dimension-aware decomposition proxy:
        D <= s':  D^2*s' (Gram) + 10*D^3 (eigendecomposition)
        s' < D:   s'^2*D + 10*s'^3 + (D*s' + D + 1 per recovered left
                  singular vector)
    + 1 per candidate eigenvalue examined
    + per accepted column: 2*D per basis vector swept + (D + 1 + 1)
      + D normalization divides
    + k*D                   scatter of the new columns into U
"""

import numpy as np

from costs import OpCounter
from environment import AMBIENT_DIM
from .base import (BASE_BATCH, M_UPDATES, ROLE_MINIBATCH, ROLE_SUBSPACE,
                   ContinualLearner, MinibatchCycler, role_rng)

DEFAULT_LR = 1.0
TOLERANCE = 1e-8
NEGLIGIBLE = 1e-12


class GPMProjection(ContinualLearner):
    def __init__(self, energy, lr=DEFAULT_LR, steps=M_UPDATES,
                 batch=BASE_BATCH, sample_size=1024, internal_seed=0,
                 tol=TOLERANCE, dim=AMBIENT_DIM):
        assert 0.0 < energy <= 1.0
        self.energy = float(energy)
        self.lr = lr
        self.steps = steps
        self.batch = batch
        self.sample_size = int(sample_size)
        self.tol = tol
        self.dim = dim
        self.rng_minibatch = role_rng(internal_seed, ROLE_MINIBATCH)
        self.rng_subspace = role_rng(internal_seed, ROLE_SUBSPACE)
        self.U = np.zeros((dim, dim))
        self.q = 0
        self._theta = np.zeros(dim)
        self.counter = OpCounter()
        self._last_task_ops = 0

    def update(self, X, y):
        self.counter.start_task()
        L = X.shape[0]
        b0 = self.batch
        D = self.dim
        q = self.q
        Uq = self.U[:, :q]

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
            if q > 0:
                g = g - Uq @ (Uq.T @ g)               # 2*D*q
                self.counter.add(2 * D * q)
            th = th - c * g                           # D fused
            self.counter.add(2 * b0 * D + D)

        self._theta = th                              # D scatter
        self.counter.add(D)

        # ---- GPM consolidation, strictly AFTER all parameter updates ----
        sp = min(self.sample_size, L)
        self._last_sp = sp                            # test hook
        if sp < L:
            ids = self.rng_subspace.choice(L, size=sp, replace=False)
            self.counter.add(sp)                      # sp draws
            Xs = X[ids]                               # sp*D gather
            self.counter.add(sp * D)
        else:
            Xs = X
        total = float(np.sum(Xs * Xs))                # sp*D squares
        self.counter.add(sp * D)
        if q > 0:
            R = Xs.T - Uq @ (Uq.T @ Xs.T)             # 2*D*q*sp
            self.counter.add(2 * D * q * sp)
        else:
            R = Xs.T.copy()                           # D*sp working copy
            self.counter.add(D * sp)

        small = min(D, sp)
        if D <= sp:
            G = R @ R.T                               # D^2*sp
            self.counter.add(D * D * sp)
            evals, evecs = np.linalg.eigh(G)          # 10*D^3 proxy
            self.counter.add(10 * D ** 3)
            order = np.argsort(evals)[::-1]
            evals, lvecs = evals[order], evecs[:, order]
            recover = None
        else:
            G = R.T @ R                               # sp^2*D
            self.counter.add(sp * sp * D)
            evals, evecs = np.linalg.eigh(G)          # 10*sp^3 proxy
            self.counter.add(10 * sp ** 3)
            order = np.argsort(evals)[::-1]
            evals, rvecs = evals[order], evecs[:, order]
            lvecs = None

            def recover(j):
                sig = np.sqrt(max(float(evals[j]), 0.0))
                u = (R @ rvecs[:, j]) / sig           # D*sp + 1 + D
                self.counter.add(D * sp + D + 1)
                return u

        explained = total - float(np.sum(np.clip(evals, 0.0, None)))
        target = self.energy * total
        selected = []
        for j in range(min(len(evals), small)):
            self.counter.add(1)                       # threshold compare
            if explained >= target - 1e-12 * total:
                break
            if evals[j] <= NEGLIGIBLE * total:
                break
            selected.append(lvecs[:, j] if recover is None else recover(j))
            explained += float(evals[j])

        basis = [Uq[:, i] for i in range(q)]
        new_cols = []
        for v in selected:
            v = v.copy()
            for b in basis:                           # 2*D per vector
                v = v - (b @ v) * b
                self.counter.add(2 * D)
            nrm2 = v @ v                              # D
            nrm = np.sqrt(nrm2)                       # 1
            self.counter.add(D + 1 + 1)               # + tol compare
            if nrm > self.tol:
                v = v / nrm                           # D divides
                self.counter.add(D)
                basis.append(v)
                new_cols.append(v)
        for v in new_cols:
            self.U[:, self.q] = v                     # D scatter
            self.counter.add(D)
            self.q += 1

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
                "total_minibatch_size": self.batch,
                "protected_rank": self.q}

    @property
    def projector(self):
        # Ambient projector U U^T onto the protected span (for tests).
        U = self.U[:, :self.q]
        return U @ U.T
