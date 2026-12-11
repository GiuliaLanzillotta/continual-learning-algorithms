"""Explicit learner compute accounting.

Operation-counting convention (exact, v2)
-----------------------------------------
The unit is one scalar operation. Three classes of scalar work are charged,
one op each:

  (a) arithmetic: one scalar multiplication, optionally fused with one
      addition or subtraction (multiply-add), or one scalar division;
  (b) comparisons: one scalar comparison or zero-test performed by the
      learner (e.g., while discovering active coordinates from the current
      observations, or while checking retained activity state);
  (c) standalone state work: one scalar element of learner state or of a
      learner working vector copied, written, or initialized OUTSIDE of a
      counted arithmetic operation -- e.g., copying a retained matrix block
      during dynamic expansion, initializing new state entries, gathering a
      vector into the learner's active representation, or scattering results
      back into ambient state.

No double counting: operands read or written as part of a counted
arithmetic operation in (a) -- the entries of a matrix--vector product, dot
product, rank-one update, or elementwise scaling -- are implicit in that
count and are never charged again under (c).

Not charged: standalone additions/subtractions without a multiply, index
arithmetic, and loop control.

Under this convention:
  * dot product of two length-n vectors ................. n ops
  * (m x n) matrix--vector product ...................... m*n ops
  * rank-one update  M -= k u^T  (m x n) ................ m*n ops
  * elementwise scaling or division of n entries ........ n ops
  * zero-testing an (L x D) input matrix ................ L*D ops
  * copying/initializing an (m x n) state block ......... m*n ops
  * gathering/scattering n elements ..................... n ops

Scope: only learner computation is charged -- arithmetic for optimization,
sufficient-statistic updates, and reading, updating, or using retained
state. Data generation, evaluation, the offline ridge comparator, plotting,
and logging are never charged. Space is not a separate objective: stored
state matters only through the operations above.
"""


class OpCounter:
    """Scalar operation counter with per-task checkpoints."""

    def __init__(self):
        self.cumulative = 0
        self._task_start = 0

    def add(self, n):
        self.cumulative += int(n)

    def start_task(self):
        self._task_start = self.cumulative

    def task_ops(self):
        return self.cumulative - self._task_start
