"""
IM07_test_qlambda_alphadecay.py — two more untested Phase 2 methods

1. Watkins Q(lambda): off-policy eligibility traces.
   Differs from SARSA(lambda): bootstrap target uses max_a Q(s',a) not Q(s',A').
   Trace CUT to zero when exploratory action taken (Watkins, 1989).
   Lecture 5: eligibility traces, combining TD and MC.

2. Alpha decay (Robbins-Monro, Lecture 4): alpha_t = alpha_max / (1 + k * ep)
   Early episodes: high alpha -> fast learning.
   Late episodes: low alpha -> noise suppression.
   R-M conditions: sum(alpha_t) = inf, sum(alpha_t^2) < inf -> convergence.
   Only meaningful in stationary env; our MDP is stationary (constant dynamics).

Gate: score > 0.0605
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import itertools, numpy as np
from eval_harness import run_mdp_eval, MDP_N_TRAIN_EPISODES
from agent_base import MDPAgent

CURRENT = 0.0605


# ── Watkins Q(lambda) ──────────────────────────────────────────────────────
def make_qlambda(alpha, gamma, eps_start, eps_end, q_init, lam):
    class _QL(MDPAgent):
        _a,_g,_es,_ee,_qi,_lam = alpha,gamma,eps_start,eps_end,q_init,lam

        def __init__(self, n, m):
            super().__init__(n, m)
            self.alpha = self._a
            self.gamma = self._g
            self.eps_start = self._es
            self.eps_end = self._ee
            self.epsilon = self._es
            self.Q = np.full((n, m), self._qi, dtype=float)
            self.E = np.zeros((n, m), dtype=float)
            self._rng = np.random.default_rng()
            self._ep = 0
            self._eval = False
            self._decay = (self._ee / self._es) ** (1.0 / MDP_N_TRAIN_EPISODES)

        def start_episode(self):
            self._ep += 1
            if not self._eval:
                self.epsilon = max(self.eps_end, self.eps_start * (self._decay ** self._ep))
            self.E.fill(0.0)

        def set_eval_mode(self, ev):
            self._eval = ev
            self.epsilon = 0.0 if ev else self.eps_start

        def _greedy(self, s):
            return int(np.argmax(self.Q[s]))

        def _eps_greedy(self, s):
            if self.epsilon > 0 and self._rng.random() < self.epsilon:
                return int(self._rng.integers(0, self.n_actions))
            return self._greedy(s)

        def act(self, s):
            return self._eps_greedy(s)

        def update(self, s, a, r, ns, done):
            greedy_a = self._greedy(s)
            # Watkins: if we took a non-greedy action, cut traces to zero
            if a != greedy_a:
                self.E.fill(0.0)

            # Off-policy target: bootstrap with max_a Q(s', a)
            target = r + (self.gamma * np.max(self.Q[ns]) if not done and ns is not None else 0)
            delta = target - self.Q[s, a]

            # Replacing trace
            self.E[s, a] = 1.0
            self.Q += self.alpha * delta * self.E
            self.E *= self.gamma * self._lam

    _QL.__name__ = f"QLam_a{alpha}_l{lam}_ee{eps_end}_q{q_init}"
    return _QL


# ── Alpha decay (Robbins-Monro) ────────────────────────────────────────────
def make_alpha_decay(alpha_max, alpha_min, gamma, eps_start, eps_end, q_init):
    class _AD(MDPAgent):
        _amax,_amin,_g,_es,_ee,_qi = alpha_max,alpha_min,gamma,eps_start,eps_end,q_init

        def __init__(self, n, m):
            super().__init__(n, m)
            self.gamma = self._g
            self.eps_start = self._es
            self.eps_end = self._ee
            self.epsilon = self._es
            self.Q = np.full((n, m), self._qi, dtype=float)
            self._rng = np.random.default_rng()
            self._ep = 0
            self._eval = False
            self._eps_decay = (self._ee / self._es) ** (1.0 / MDP_N_TRAIN_EPISODES)
            # k chosen so alpha reaches alpha_min at end of training
            # alpha_max / (1 + k * T) = alpha_min  =>  k = (alpha_max/alpha_min - 1) / T
            self._k = (self._amax / max(self._amin, 1e-9) - 1.0) / MDP_N_TRAIN_EPISODES
            self.alpha = self._amax

        def start_episode(self):
            self._ep += 1
            if not self._eval:
                self.epsilon = max(self.eps_end, self.eps_start * (self._eps_decay ** self._ep))
                self.alpha = self._amax / (1.0 + self._k * self._ep)

        def set_eval_mode(self, ev):
            self._eval = ev
            self.epsilon = 0.0 if ev else self.eps_start

        def act(self, s):
            if self.epsilon > 0 and self._rng.random() < self.epsilon:
                return int(self._rng.integers(0, self.n_actions))
            return int(np.argmax(self.Q[s]))

        def update(self, s, a, r, ns, done):
            t = r + (self.gamma * np.max(self.Q[ns]) if not done and ns is not None else 0)
            self.Q[s, a] += self.alpha * (t - self.Q[s, a])

    _AD.__name__ = f"AD_amax{alpha_max}_amin{alpha_min}_q{q_init}"
    return _AD


print(f"Current best: {CURRENT}\n")
results = []

# ── Q(lambda) grid ─────────────────────────────────────────────────────────
print("=== Watkins Q(lambda) ===")
for alpha, eps_end, q_init, lam in itertools.product(
    [0.03, 0.05, 0.07],
    [0.05, 0.10],
    [0.03, 0.05, 0.07],
    [0.5, 0.7, 0.9],
):
    cls = make_qlambda(alpha, 0.95, 0.5, eps_end, q_init, lam)
    r = run_mdp_eval(cls)
    s = r["score"]
    results.append(("QLam", s, alpha, eps_end, q_init, lam))
    if s > CURRENT:
        print(f"  *** a={alpha} ee={eps_end} q={q_init} lam={lam}  score={s:.4f}")

# ── Alpha decay grid ───────────────────────────────────────────────────────
print("\n=== Alpha decay (Robbins-Monro) ===")
for alpha_max, alpha_min, q_init in itertools.product(
    [0.10, 0.15, 0.20],
    [0.01, 0.02, 0.03],
    [0.03, 0.05, 0.07],
):
    cls = make_alpha_decay(alpha_max, alpha_min, 0.95, 0.5, 0.10, q_init)
    r = run_mdp_eval(cls)
    s = r["score"]
    results.append(("AD", s, alpha_max, alpha_min, q_init, None))
    if s > CURRENT:
        print(f"  *** amax={alpha_max} amin={alpha_min} q={q_init}  score={s:.4f}")

# ── Summary ────────────────────────────────────────────────────────────────
results.sort(key=lambda x: x[1], reverse=True)
print(f"\nTop 10:")
for row in results[:10]:
    typ = row[0]
    s = row[1]
    if typ == "QLam":
        _, _, a, ee, q, lam = row
        print(f"  {typ}  score={s:.4f}  a={a} ee={ee} q={q} lam={lam}")
    else:
        _, _, amax, amin, q, _ = row
        print(f"  {typ}  score={s:.4f}  amax={amax} amin={amin} q={q}")

best = results[0]
print(f"\nBest score={best[1]:.4f}  delta={best[1]-CURRENT:+.4f}")
if best[1] > CURRENT:
    print("IMPROVEMENT — apply to IM07_agent_mdp.py")
else:
    print("No improvement. Current Q-learning is optimal.")
