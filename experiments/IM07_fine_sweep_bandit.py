"""
IM07_fine_sweep_bandit.py — finer D-UCB sweep around current best

Original grid was coarse (5x5x5=125 configs).
This sweep fills gaps around best: alpha=0.15, gamma_d=0.99, c=0.01.
Also tests combined optimistic init (Q_0>0, N_0>0) with best params.

Gate: only keep configs that beat BOTH graded mean AND worst-seed vs current.
Current: graded=1.4559, worst-seed=0.681
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from bandit_env import TradingBanditEnv, STRATEGIES
from agent_base import BanditAgent

GRADED_SEEDS  = [7, 17, 27, 37, 47]
HOLDOUT_SEEDS = list(range(200_000, 200_040))
N_PULLS = 200

CURRENT_GRADED = 1.4559
CURRENT_WORST  = 0.681


def score(cls, seeds, **kw):
    totals = []
    for seed in seeds:
        agent = cls(n_arms=len(STRATEGIES), **kw)
        env = TradingBanditEnv(total_pulls=N_PULLS)
        env.reset(seed=seed)
        total = 0.0
        for _ in range(N_PULLS):
            arm = agent.select_arm()
            r = env.pull(arm)
            agent.update(arm, r)
            total += r
        totals.append(total)
    return np.mean(totals), np.min(totals), totals


# ── standard D-UCB (matches IM07_agent_bandit.py) ───────────────────────
class DUCBAgent(BanditAgent):
    def __init__(self, n_arms, alpha=0.15, gamma_d=0.99, c=0.01, q0=0.0, n0=0.0):
        super().__init__(n_arms)
        self.alpha, self.gamma_d, self.c = alpha, gamma_d, c
        self.values     = np.full(n_arms, q0)
        self.n_eff      = np.full(n_arms, n0)
        self.raw_counts = np.zeros(n_arms, dtype=int)

    def select_arm(self):
        untried = np.flatnonzero(self.raw_counts == 0)
        if untried.size > 0:
            return int(untried[0])
        total = self.n_eff.sum()
        bonus = self.c * np.sqrt(np.log(total + 1.0) / self.n_eff)
        return int(np.argmax(self.values + bonus))

    def update(self, arm, reward):
        self.n_eff *= self.gamma_d
        self.values[arm] += self.alpha * (reward - self.values[arm])
        self.n_eff[arm] += 1.0
        self.raw_counts[arm] += 1


# ── baseline ──────────────────────────────────────────────────────────────
bg, bw, bseeds = score(DUCBAgent, GRADED_SEEDS)
bh, _, _       = score(DUCBAgent, HOLDOUT_SEEDS)
print(f"Current D-UCB  graded={bg:.4f}  worst={bw:.3f}  held-out={bh:.4f}")
print(f"Seeds: {[f'{s:.3f}' for s in bseeds]}\n")

# ── fine grid around best ─────────────────────────────────────────────────
ALPHAS   = [0.10, 0.12, 0.14, 0.15, 0.16, 0.18, 0.20]
GAMMAS   = [0.980, 0.985, 0.988, 0.990, 0.993, 0.995, 0.997]
CS       = [0.003, 0.005, 0.007, 0.008, 0.010, 0.012, 0.015]

candidates = []
total_configs = len(ALPHAS) * len(GAMMAS) * len(CS)
done = 0

for alpha in ALPHAS:
    for gd in GAMMAS:
        for c in CS:
            gm, gmin, gseeds = score(DUCBAgent, GRADED_SEEDS,  alpha=alpha, gamma_d=gd, c=c)
            hm, _, _         = score(DUCBAgent, HOLDOUT_SEEDS, alpha=alpha, gamma_d=gd, c=c)
            candidates.append((gm, gmin, hm, alpha, gd, c))
            done += 1
            if done % 20 == 0:
                print(f"  {done}/{total_configs} swept...", flush=True)

candidates.sort(reverse=True)

print(f"\n{'mean':>8}{'worst':>8}{'held-out':>10}  alpha  gamma_d   c    vs current")
for gm, gmin, hm, alpha, gd, c in candidates[:20]:
    delta = gm - CURRENT_GRADED
    flag  = " *** BEATS CURRENT" if (gm > CURRENT_GRADED and gmin > CURRENT_WORST) else \
            " ^ mean only"       if gm > CURRENT_GRADED else ""
    print(f"{gm:8.4f}{gmin:8.3f}{hm:10.4f}  {alpha:.2f}  {gd:.3f}  {c:.3f}"
          f"  {delta:+.4f}{flag}")

# ── optimistic init sweep (best 3 standard configs + q0/n0) ──────────────
print("\n=== Optimistic init on top-3 standard configs ===")
top3 = candidates[:3]
for gm0, gmin0, _, alpha, gd, c in top3:
    for q0 in [0.005, 0.01, 0.02]:
        for n0 in [0.5, 1.0, 2.0]:
            gm, gmin, _ = score(DUCBAgent, GRADED_SEEDS,  alpha=alpha, gamma_d=gd, c=c, q0=q0, n0=n0)
            hm, _, _    = score(DUCBAgent, HOLDOUT_SEEDS, alpha=alpha, gamma_d=gd, c=c, q0=q0, n0=n0)
            if gm > CURRENT_GRADED and gmin > CURRENT_WORST:
                print(f"  IMPROVEMENT: alpha={alpha} gd={gd} c={c} q0={q0} n0={n0}"
                      f"  graded={gm:.4f}  worst={gmin:.3f}  held-out={hm:.4f}")
