"""Lazy sampling without replacement within each shuffled pass."""

import numpy as np


class LazyPassSampler:
    """Genuinely lazy shuffled-complete-pass sampler: the WORK is
    proportional to the samples actually drawn, never to the
    population size.

    Semantics are identical to the pass cyclers (uniform complete
    passes, no repeats before a pass finishes, independent shuffles
    across passes); the realization differs. Small requests use a
    dict-based partial Fisher--Yates: drawing one element costs O(1)
    (one random index, at most two dictionary moves), so a pass prefix
    of k draws costs O(k) and touches only O(draws so far) memory.
    When a request is at least a quarter of the remaining pass,
    drawing the rest of the pass via one full permutation is also
    O(k) work (n_remaining <= 4k), so the implementation switches to
    the vectorized path there -- a constant-factor optimization, never
    an asymptotic one. Charging is unchanged: one operation per
    consumed element.

    Test hook: _loop_draws and _perm_elements count the work of the
    two paths, so a test can assert that small requests never trigger
    population-sized permutations."""

    FULL_PASS_FRACTION = 4

    def __init__(self, n, rng, counter):
        self.n = int(n)
        self.rng = rng
        self.counter = counter
        self._map = {}
        self._pos = 0
        self._tail = None          # vectorized remainder of this pass
        self._tail_pos = 0
        self._loop_draws = 0
        self._perm_elements = 0

    def _reset_pass(self):
        self._map = {}
        self._pos = 0
        self._tail = None
        self._tail_pos = 0

    def _remaining(self):
        if self._tail is not None:
            return len(self._tail) - self._tail_pos
        return self.n - self._pos

    def next(self, b):
        out = []
        need = int(b)
        self.counter.add(need)        # one op per consumed element
        while need > 0:
            if self._remaining() == 0:
                self._reset_pass()
            if self._tail is not None:
                take = min(need, len(self._tail) - self._tail_pos)
                out.append(self._tail[self._tail_pos:
                                      self._tail_pos + take])
                self._tail_pos += take
                need -= take
                continue
            rem = self.n - self._pos
            if need >= rem / self.FULL_PASS_FRACTION:
                # Finish the pass vectorized: rem <= 4*need, so this
                # is O(need) work (the displaced-entry fixups number at
                # most the elements already drawn this pass).
                vals = np.arange(self._pos, self.n)
                for k, v in self._map.items():
                    if k >= self._pos:
                        vals[k - self._pos] = v
                self.rng.shuffle(vals)
                self._perm_elements += rem
                self._tail = vals
                self._tail_pos = 0
                self._map = {}
                self._pos = self.n
                continue
            take = min(need, rem)
            chunk = np.empty(take, dtype=int)
            for i in range(take):
                j = int(self.rng.integers(self._pos, self.n))
                v = self._map.get(j, j)
                self._map[j] = self._map.pop(self._pos, self._pos)
                chunk[i] = v
                self._pos += 1
                self._loop_draws += 1
            out.append(chunk)
            need -= take
        return np.concatenate(out) if len(out) > 1 else out[0]
