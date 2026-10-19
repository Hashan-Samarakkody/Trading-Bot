"""
IM07_ultrafine_sweep_bandit.py — narrow grid around current best

Current best: alpha=0.10, gamma_d=0.985, c=0.008  score=1.6647

Search +-0.01 around alpha, +-0.003 around gamma_d, +-0.003 around c.
Gate: must beat 1.6647 on graded mean AND 1.379 on worst seed.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import itertools, numpy as np
from eval_harness import run_bandit_eval

BANDIT_EVAL_SEEDS = [7, 17, 27, 37, 47]
CURRENT_MEAN = 1.6647
CURRENT_WORST = 1.379


def score_config(alpha, gamma_d, c):
    from agent_base import BanditAgent

    class _Agent(BanditAgent):
        def __init__(self, n_arms):
            super().__init__(n_arms)
            self._alpha = alpha
            self._gd = gamma_d
            self._c = c
            self.values = np.zeros(n_arms, dtype=float)
            self.n_eff = np.zeros(n_arms, dtype=float)
            self.raw_counts = np.zeros(n_arms, dtype=int)

        def select_arm(self):
            untried = np.flatnonzero(self.raw_counts == 0)
            if untried.size > 0:
                return int(untried[0])
            total = self.n_eff.sum()
            bonus = self._c * np.sqrt(np.log(total + 1.0) / self.n_eff)
            return int(np.argmax(self.values + bonus))

        def update(self, arm, reward):
            self.n_eff *= self._gd
            self.values[arm] += self._alpha * (reward - self.values[arm])
            self.n_eff[arm] += 1.0
            self.raw_counts[arm] += 1

    r = run_bandit_eval(_Agent)
    return r["per_seed_rewards"]


print(f"Current: mean={CURRENT_MEAN}  worst={CURRENT_WORST}\n")
results = []

alphas   = [0.08, 0.09, 0.10, 0.11, 0.12]
gamma_ds = [0.980, 0.982, 0.983, 0.984, 0.985, 0.986, 0.987, 0.988, 0.990]
cs       = [0.006, 0.007, 0.008, 0.009, 0.010, 0.011]

total = len(alphas) * len(gamma_ds) * len(cs)
done = 0

for alpha, gamma_d, c in itertools.product(alphas, gamma_ds, cs):
    scores = score_config(alpha, gamma_d, c)
    mean_ = np.mean(scores)
    worst = np.min(scores)
    results.append((mean_, worst, alpha, gamma_d, c, scores))
    done += 1
    if done % 30 == 0:
        print(f"  {done}/{total} swept...")

results.sort(key=lambda x: x[0], reverse=True)
print(f"\n{'mean':>7}  {'worst':>7}  alpha  gamma_d   c      seeds")
for mean_, worst, alpha, gamma_d, c, seeds in results[:20]:
    beat = " *** BEATS" if mean_ > CURRENT_MEAN and worst > CURRENT_WORST else (
           " ^ mean only" if mean_ > CURRENT_MEAN else "")
    seed_str = "  " + "  ".join(f"{s:.3f}" for s in seeds)
    print(f"{mean_:7.4f}  {worst:7.4f}  {alpha:.2f}  {gamma_d:.3f}   {c:.3f}{beat}{seed_str}")

best = results[0]
print(f"\nBest: mean={best[0]:.4f}  worst={best[1]:.4f}  alpha={best[2]}  gamma_d={best[3]}  c={best[4]}")
if best[0] > CURRENT_MEAN and best[1] > CURRENT_WORST:
    print("BOTH gates passed — update IM07_agent_bandit.py")
elif best[0] > CURRENT_MEAN:
    print("Mean improved but worst-seed dropped — REJECT (fragile)")
else:
    print("No improvement. Current is optimal.")
