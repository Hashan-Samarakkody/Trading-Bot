"""
IM07_test_bandit_optinit_v2.py — optimistic init with CURRENT best params

Previous test (IM07_test_bandit_remaining.py) used OLD params (alpha=0.15, gd=0.99, c=0.01).
Now test with current best: alpha=0.10, gamma_d=0.985, c=0.008.

Optimistic init: set values[arm] = v0 > 0 before any pulls.
Lecture 6: Q_0 > true value -> systematic sweep before exploitation.
Must rescale from [0,1] assumption to ~0.02 reward scale.

Gate: graded mean > 1.6647 AND worst-seed > 1.379.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from eval_harness import run_bandit_eval

CURRENT_MEAN = 1.6647
CURRENT_WORST = 1.379
ALPHA = 0.10
GAMMA_D = 0.985
C = 0.008


def test_v0(v0, n0=0.0):
    """v0: initial value estimate. n0: initial effective count (adds to bonus denominator)."""
    from agent_base import BanditAgent

    class _Agent(BanditAgent):
        def __init__(self, n_arms):
            super().__init__(n_arms)
            self.values = np.full(n_arms, v0, dtype=float)
            self.n_eff = np.full(n_arms, n0, dtype=float)
            self.raw_counts = np.zeros(n_arms, dtype=int)

        def select_arm(self):
            untried = np.flatnonzero(self.raw_counts == 0)
            if untried.size > 0:
                return int(untried[0])
            total = self.n_eff.sum()
            bonus = C * np.sqrt(np.log(total + 1.0) / self.n_eff)
            return int(np.argmax(self.values + bonus))

        def update(self, arm, reward):
            self.n_eff *= GAMMA_D
            self.values[arm] += ALPHA * (reward - self.values[arm])
            self.n_eff[arm] += 1.0
            self.raw_counts[arm] += 1

    r = run_bandit_eval(_Agent)
    scores = r["per_seed_rewards"]
    return float(np.mean(scores)), float(np.min(scores)), scores


print(f"Baseline (v0=0, n0=0): mean={CURRENT_MEAN}  worst={CURRENT_WORST}\n")
print(f"{'v0':>6}  {'n0':>5}  {'mean':>7}  {'worst':>7}  seeds")

for v0 in [0.005, 0.010, 0.015, 0.020, 0.025, 0.030]:
    for n0 in [0.0, 0.5, 1.0, 2.0]:
        mean_, worst, seeds = test_v0(v0, n0)
        beat = " *** BOTH" if mean_ > CURRENT_MEAN and worst > CURRENT_WORST else (
               " ^ mean" if mean_ > CURRENT_MEAN else "")
        seed_str = "  " + "  ".join(f"{s:.3f}" for s in seeds)
        print(f"{v0:6.3f}  {n0:5.1f}  {mean_:7.4f}  {worst:7.4f}{beat}{seed_str}")
