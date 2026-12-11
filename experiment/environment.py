"""Deterministic task-based stream generator for the controlled regression experiment.

Environment time t = 1, ..., T indexes tasks. Each task supplies L = 1024
input--target pairs with fixed ambient dimension 128, so every task
contains substantially more observations than the maximum active dimension. Coordinates above the
active rank r_t(alpha) are exactly zero; the input shape never changes.

Information model: the learner receives only Task(X, y). Generator metadata
(alpha, active rank, coefficients, regime, seed, horizon) lives in TaskMeta,
which is available to the evaluator, the tests, and the logs -- never to a
learner. Prefix consistency is literal: task t is generated from a random
stream keyed by (seed, tag, t) alone, so shorter horizons are exact prefixes
of longer ones.
"""

from collections import namedtuple

import numpy as np

AMBIENT_DIM = 128
TASK_SIZE = 1024
BASE_RANK = 4
RANK_SCALE = 16
NOISE_STD = 0.1
LAMBDA = 1e-2
RHO_X = 0.5

# Tags separating the independent random streams of the generator.
_TAG_INPUTS = 1
_TAG_COEFS = 2
_TAG_NOISE = 3

# Abrupt regime: persistent component plus abrupt variation,
#     w_t = (mu + gamma * z_t) / sqrt(1 + gamma^2),
# with mu, z_t ~ N(0, I) i.i.d. and gamma = 1. This preserves the marginal
# coefficient scale, introduces substantial task-to-task changes, and keeps
# a nonzero historical target, so the zero predictor stays clearly
# suboptimal (a purely zero-mean drift regime makes the historical optimum
# converge toward zero). The stationary regime is the gamma = 0 special
# case, sharing the same persistent component mu.
GAMMA_ABRUPT = 1.0

# The ONLY object a learner ever receives.
Task = namedtuple("Task", ["X", "y"])

# Generator-side metadata: for the evaluator, tests, and logs only.
TaskMeta = namedtuple("TaskMeta", ["t", "active_rank", "coefficients", "alpha",
                                   "regime", "seed"])

REGIMES = ("stationary", "abrupt")
ALPHAS = (0.0, 0.5, 1.0)


def active_rank(t, alpha):
    """r_t(alpha) = min{128, 4 + floor(16 (t^{alpha/2} - 1))}, for t >= 1."""
    if t < 1:
        raise ValueError("environment time starts at t = 1")
    return int(min(AMBIENT_DIM,
                   BASE_RANK + np.floor(RANK_SCALE * (t ** (alpha / 2.0) - 1.0))))


def _rng(seed, tag, t):
    return np.random.default_rng(np.random.SeedSequence(entropy=(int(seed), tag, int(t))))


def _coefficients(seed, t, regime):
    """Full 128-dim coefficient vector: the persistent mu (stationary) or
    the persistent-plus-abrupt mixture (abrupt; see GAMMA_ABRUPT)."""
    mu = _rng(seed, _TAG_COEFS, 0).standard_normal(AMBIENT_DIM)
    if regime == "stationary":
        return mu
    if regime == "abrupt":
        z = _rng(seed, _TAG_COEFS, t).standard_normal(AMBIENT_DIM)
        g = GAMMA_ABRUPT
        return (mu + g * z) / np.sqrt(1.0 + g * g)
    raise ValueError(f"unknown regime: {regime!r}")


def generate_task(seed, t, alpha, regime):
    """Generate (Task, TaskMeta) for environment time t. Depends on t only
    through keys (seed, tag, t), which gives literal prefix consistency."""
    r = active_rank(t, alpha)

    # Correlated Gaussian inputs on the active prefix, zeros elsewhere.
    xi = _rng(seed, _TAG_INPUTS, t).standard_normal((TASK_SIZE, r))
    u = np.empty_like(xi)
    u[:, 0] = xi[:, 0]
    c = np.sqrt(1.0 - RHO_X ** 2)
    for d in range(1, r):
        u[:, d] = RHO_X * u[:, d - 1] + c * xi[:, d]
    X = np.zeros((TASK_SIZE, AMBIENT_DIM))
    X[:, :r] = u / np.sqrt(r)

    # Targets from the active prefix of the coefficient vector.
    v = _coefficients(seed, t, regime)
    w = np.zeros(AMBIENT_DIM)
    w[:r] = v[:r]
    eta = NOISE_STD * _rng(seed, _TAG_NOISE, t).standard_normal(TASK_SIZE)
    y = X @ w + eta

    return Task(X=X, y=y), TaskMeta(t=t, active_rank=r, coefficients=w,
                                    alpha=alpha, regime=regime, seed=seed)


def stream(seed, alpha, regime, horizon):
    """Yield (Task, TaskMeta) for t = 1, ..., horizon."""
    for t in range(1, horizon + 1):
        yield generate_task(seed, t, alpha, regime)
