"""Per-task stratified replay with linearly growing
per-task computation.

The historical archive is stored BY TASK so sampling can be
stratified. At task t, every one of the m = M_UPDATES updates samples
b = 32 current examples and, from EVERY previous task j < t,

    b_rho = max(1, round(rho * b))

examples -- so the total processed batch is b_t = b + (t-1) * b_rho
and the task-update compute is linear in t at fixed rho:

    C_t(rho) = Theta(m D [b + (t-1) b_rho]).

Within each task, sampling is without replacement until that task's
pass is exhausted, then reshuffled (one lazy pass sampler per stratum,
work proportional to the samples drawn). The current task enters the
archive only after its update completes; at t = 1 the update reduces
exactly to current-task training with the normalized ridge.

The update applies the unbiased TASK-BALANCED gradient: each task's
gradient is averaged over ITS OWN sampled examples first, and the task
gradients are then averaged,

    g_hat = (1/t) (g_current_mean + sum_{j<t} g_past_task_j_mean)
            + (2 lambda / (t L)) theta,

so rho changes gradient variance and compute, never the historical
objective. Because every stratum uses the same b_rho,
sum_j g_past_task_j_mean = (2 / b_rho) X_cat^T (X_cat theta - y_cat)
over the concatenated strata (one matmul per update).

Charged (convention v2): archive writes L*(D+1) per task (capacity and
reallocation uncharged), every sampling draw (one op per consumed
element), every gather of a processed example, and all learner
arithmetic. With D, L, m, b, p = t-1 past tasks, B = p * b_rho:

    ops(task) = 2*D                theta gather + scatter
              + 8                  constants: 2lr (1), c_c = 2lr/(t b)
                                   (2), c_p = 2lr/(t b_rho) (2),
                                   N_t = tL (1), c_r = 2lr lam/N_t (2)
              + m * ( b            current draws
                    + b*(D+1)      current gathers
                    + 2*b*D        current residual + gradient
                    + [t>1] ( B          stratified draws
                            + B*(D+1)    stratified gathers
                            + 2*B*D )    residual + gradient
                    + (3 if t>1 else 2)*D   fused update
                                   (c_c g_c [+ c_p g_cat] + c_r th) )
              + L*(D+1)            archive writes (logical)
"""

import numpy as np

from costs import OpCounter
from environment import AMBIENT_DIM
from environment import LAMBDA
from .base import (BASE_BATCH, M_UPDATES, ROLE_MINIBATCH,
                   ROLE_REPLAY_PERM, ROLE_TASK_SELECT, ContinualLearner,
                   role_rng)
from .sampling import LazyPassSampler

RHO_GRID_V73 = (1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1)
# Low-ratio extension (probabilistic task inclusion): expected per-task
# ratio rho_task below the b_rho >= 1 floor of the integer grid.
RHO_GRID_V73_LOW = (1 / 1024, 1 / 512, 1 / 256, 1 / 128, 1 / 64)


def b_rho_of(rho, b=BASE_BATCH):
    return max(1, int(round(rho * b)))


def kappa_of(rho, b=BASE_BATCH):
    """Expected examples drawn from EACH past task per update."""
    return float(rho) * b


class TaskStratifiedReplay(ContinualLearner):
    def __init__(self, rho, lr, steps=M_UPDATES, b_current=BASE_BATCH,
                 internal_seed=0, lam=LAMBDA, dim=AMBIENT_DIM):
        self.rho = float(rho)
        self.b = int(b_current)
        self.b_rho = b_rho_of(rho, b_current)
        self.lr = float(lr)
        self.steps = steps
        self.lam = lam
        self.dim = dim
        self.rng_minibatch = role_rng(internal_seed, ROLE_MINIBATCH)
        self.rng_history = role_rng(internal_seed, ROLE_REPLAY_PERM)
        self.Xa = np.zeros((0, dim))      # flat archive (storage)
        self.ya = np.zeros(0)
        self.offsets = []                 # start index of each task
        self.t = 0
        self._theta = np.zeros(dim)
        self.counter = OpCounter()
        self._last_task_ops = 0
        self._last_strata = (0, 0)
        self._last_sequences = []         # per-stratum ids (test hook)

    def update(self, X, y):
        self.counter.start_task()
        L = X.shape[0]
        D = self.dim
        self.t += 1
        t = self.t
        p = t - 1
        b, br = self.b, self.b_rho
        B = p * br
        self._last_strata = (p, br)

        th = self._theta.copy()                       # D gather
        self.counter.add(D)
        two_lr = 2.0 * self.lr                        # 1 mult
        c_c = two_lr / (t * b)                        # mult + div
        c_p = two_lr / (t * br)                       # mult + div
        N_t = t * L                                   # 1 mult
        c_r = two_lr * self.lam / N_t                 # mult + div
        self.counter.add(8)

        cur = LazyPassSampler(L, self.rng_minibatch, self.counter)
        strata = [LazyPassSampler(L, self.rng_history, self.counter)
                  for _ in range(p)]
        self._last_sequences = [[] for _ in range(p)]
        for _ in range(self.steps):
            ids_c = cur.next(b)                       # b draws
            Xc = X[ids_c]                             # b*D gather
            yc = y[ids_c]                             # b gather
            self.counter.add(b * (D + 1))
            g = c_c * (Xc.T @ (Xc @ th - yc))         # 2*b*D
            if p:
                parts = np.empty(B, dtype=int)
                for j in range(p):
                    ids = strata[j].next(br)          # br draws (charged)
                    self._last_sequences[j].append(ids)
                    parts[j * br:(j + 1) * br] = self.offsets[j] + ids
                Xp = self.Xa[parts]                   # B*D gather
                yp = self.ya[parts]                   # B gather
                self.counter.add(B * (D + 1))
                g = g + c_p * (Xp.T @ (Xp @ th - yp))  # 2*B*D
            th = th - g - c_r * th                    # fused 3D / 2D
            self.counter.add(2 * b * D + 2 * B * D
                             + (3 if p else 2) * D)

        self._theta = th                              # D scatter
        self.counter.add(D)
        # Archive insertion, strictly AFTER all updates; logical writes
        # charged, capacity/reallocation uncharged.
        self.offsets.append(self.Xa.shape[0])
        self.Xa = np.vstack([self.Xa, X])
        self.ya = np.concatenate([self.ya, y])
        self.counter.add(L * (D + 1))
        self._last_task_ops = self.counter.task_ops()

    def predict(self, X):
        return X @ self._theta

    @property
    def theta(self):
        return self._theta.copy()

    def cost_state(self):
        return self._last_task_ops, self.counter.cumulative

    def log_state(self):
        p, br = self._last_strata
        return {
            "gradient_steps": self.steps,
            "current_minibatch_size": self.b,
            "replay_minibatch_size": p * br,
            "total_minibatch_size": self.b + p * br,
            "replay_examples_processed": self.steps * p * br,
            "prefix_size": int(self.offsets[-1]) if self.offsets else 0,
        }


class ProbabilisticStratifiedReplay(ContinualLearner):
    """Generalized per-task stratified replay with PROBABILISTIC task
    inclusion, extending the grid below the b_rho >= 1 floor.

    With kappa = 32 * rho_task the EXPECTED number of examples drawn
    from each past task per update, every update draws floor(kappa)
    examples from every past task deterministically and one additional
    example from each of EXACTLY K_extra past tasks, where

        K_extra = stochastic_round((kappa - floor(kappa)) * (t-1))

    (floor plus a Bernoulli on the fractional part) and the K_extra
    tasks are selected uniformly WITHOUT replacement (fresh partial
    Fisher--Yates per update, work and charge proportional to K_extra).
    Every past task therefore has marginal inclusion probability
    kappa - floor(kappa) for the extra example, compute per update is
    predictable (S_u = (t-1) floor(kappa) + K_extra past examples), and
    empty past selections are allowed at very small rho_task.

    The update applies the unbiased estimator

        g_hat = (1/t) [ g_current_mean
                        + sum_{j<t} (1/kappa) sum_{l=1}^{N_j} g_{jl} ]
                + (2 lambda / (t L)) theta,

    with E[N_j] = kappa, so E[(1/kappa) sum_l g_{jl}] = g_task_j_mean
    over both the task-selection and within-task sampling randomness:
    the historical objective never changes. When kappa is an INTEGER,
    the fractional part is zero, no selection randomness is consumed,
    N_j = kappa = b_rho for every past task, and the update path,
    RNG consumption, arithmetic, and operation counts are bitwise
    those of TaskStratifiedReplay (unit-tested).

    Charged (convention v2), per task with p = t-1, m updates:
        2*D + 8 constants (as TaskStratifiedReplay)
      + [frac > 0] 1                 mu = frac * p, once per task
      + per update:
          b + b*(D+1) + 2*b*D        current half (as before)
        + [p>0 and frac>0] 2         stochastic rounding: one uniform
                                     draw + one comparison
        + [p>0 and frac>0] K_u       task-selection draws (one op per
                                     selected task, partial F--Y)
        + S_u + S_u*(D+1) + 2*S_u*D  past draws, gathers, arithmetic
        + (3 if S_u else 2) * D      fused parameter update
      + L*(D+1)                      archive writes (logical)
    Floor/index bookkeeping is uncharged, like all sampler bookkeeping.
    """

    def __init__(self, rho, lr, steps=M_UPDATES, b_current=BASE_BATCH,
                 internal_seed=0, lam=LAMBDA, dim=AMBIENT_DIM):
        self.rho = float(rho)
        self.b = int(b_current)
        self.kappa = kappa_of(rho, b_current)
        self.lr = float(lr)
        self.steps = steps
        self.lam = lam
        self.dim = dim
        self.rng_minibatch = role_rng(internal_seed, ROLE_MINIBATCH)
        self.rng_history = role_rng(internal_seed, ROLE_REPLAY_PERM)
        self.rng_select = role_rng(internal_seed, ROLE_TASK_SELECT)
        self.Xa = np.zeros((0, dim))      # flat archive (storage)
        self.ya = np.zeros(0)
        self.offsets = []                 # start index of each task
        self.t = 0
        self._theta = np.zeros(dim)
        self.counter = OpCounter()
        self._last_task_ops = 0
        self._last_strata = (0, 0.0)
        self._last_sequences = []         # per-stratum ids (test hook)
        self._last_K = []                 # K_extra per update (hook)
        self._last_S = []                 # past batch size per update
        self._last_represented = 0        # tasks drawn >= once this task

    def update(self, X, y):
        self.counter.start_task()
        L = X.shape[0]
        D = self.dim
        self.t += 1
        t = self.t
        p = t - 1
        b, kap = self.b, self.kappa
        floor_k = int(kap)                # floor (bookkeeping)
        frac = kap - floor_k
        self._last_strata = (p, kap)

        th = self._theta.copy()                       # D gather
        self.counter.add(D)
        two_lr = 2.0 * self.lr                        # 1 mult
        c_c = two_lr / (t * b)                        # mult + div
        c_p = two_lr / (t * kap)                      # mult + div
        N_t = t * L                                   # 1 mult
        c_r = two_lr * self.lam / N_t                 # mult + div
        self.counter.add(8)
        if frac > 0.0:
            mu = frac * p                             # 1 mult, per task
            mu_floor = int(mu)
            mu_frac = mu - mu_floor
            self.counter.add(1)

        cur = LazyPassSampler(L, self.rng_minibatch, self.counter)
        strata = [LazyPassSampler(L, self.rng_history, self.counter)
                  for _ in range(p)]
        self._last_sequences = [[] for _ in range(p)]
        self._last_K, self._last_S = [], []
        touched = np.zeros(p, dtype=bool)
        for _ in range(self.steps):
            ids_c = cur.next(b)                       # b draws
            Xc = X[ids_c]                             # b*D gather
            yc = y[ids_c]                             # b gather
            self.counter.add(b * (D + 1))
            g = c_c * (Xc.T @ (Xc @ th - yc))         # 2*b*D
            S = 0
            if p:
                n_extra = np.zeros(p, dtype=int)
                K = 0
                if frac > 0.0:
                    u = self.rng_select.random()      # 1 draw
                    K = mu_floor + (1 if u < mu_frac else 0)  # 1 cmp
                    self.counter.add(2)
                    if K:
                        sel = LazyPassSampler(
                            p, self.rng_select,
                            self.counter).next(K)     # K draws
                        n_extra[sel] = 1
                S = p * floor_k + K
                self._last_K.append(K)
                self._last_S.append(S)
                if S:
                    parts = np.empty(S, dtype=int)
                    pos = 0
                    for j in range(p):
                        nj = floor_k + n_extra[j]
                        if nj == 0:
                            continue
                        ids = strata[j].next(nj)      # nj draws
                        self._last_sequences[j].append(ids)
                        parts[pos:pos + nj] = self.offsets[j] + ids
                        pos += nj
                        touched[j] = True
                    Xp = self.Xa[parts]               # S*D gather
                    yp = self.ya[parts]               # S gather
                    self.counter.add(S * (D + 1))
                    g = g + c_p * (Xp.T @ (Xp @ th - yp))  # 2*S*D
            th = th - g - c_r * th                    # fused 3D / 2D
            self.counter.add(2 * b * D + 2 * S * D
                             + (3 if S else 2) * D)

        self._theta = th                              # D scatter
        self.counter.add(D)
        self._last_represented = int(touched.sum())
        # Archive insertion, strictly AFTER all updates; logical writes
        # charged, capacity/reallocation uncharged.
        self.offsets.append(self.Xa.shape[0])
        self.Xa = np.vstack([self.Xa, X])
        self.ya = np.concatenate([self.ya, y])
        self.counter.add(L * (D + 1))
        self._last_task_ops = self.counter.task_ops()

    def predict(self, X):
        return X @ self._theta

    @property
    def theta(self):
        return self._theta.copy()

    def cost_state(self):
        return self._last_task_ops, self.counter.cumulative

    def log_state(self):
        p, kap = self._last_strata
        realized = int(np.sum(self._last_S)) if p else 0
        sel_mean = (float(np.mean([p if int(kap) >= 1 else k
                                   for k in self._last_K]))
                    if p else 0.0)
        return {
            "gradient_steps": self.steps,
            "current_minibatch_size": self.b,
            "replay_minibatch_size":
                float(realized / self.steps) if p else 0,
            "total_minibatch_size":
                self.b + (realized / self.steps if p else 0),
            "replay_examples_processed": realized,
            "prefix_size": int(self.offsets[-1]) if self.offsets else 0,
            "kappa": kap,
            "selected_tasks_per_update_mean": sel_mean,
            "past_task_coverage":
                (self._last_represented / p) if p else None,
        }
