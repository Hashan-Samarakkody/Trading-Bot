"""
IM07_test_dyna_ucb_mdp.py — two untested lecture-grounded MDP improvements

1. Dyna-Q (Lecture 5, Dyna architecture): after each real step, do n_plan
   simulated updates using stored (s,a) -> (r,s') transitions. Multiplies
   effective training steps without extra environment interaction.

2. UCB action selection (Lecture 6): replace epsilon-greedy with
   Q(s,a) + c*sqrt(log(N_s+1)/(N_sa+1)). Count-based, never permanently
   ignores an action.

Gate: only report improvement if score > 0.0605 (current best).
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from eval_harness import run_mdp_eval, MDP_N_TRAIN_EPISODES
from agent_base import MDPAgent

CURRENT = 0.0605


# ── Dyna-Q ────────────────────────────────────────────────────────────────
def make_dyna(alpha, gamma, eps_start, eps_end, q_init, n_plan):
    class _Dyna(MDPAgent):
        _a, _g, _es, _ee, _qi, _np = alpha, gamma, eps_start, eps_end, q_init, n_plan

        def __init__(self, n, m):
            super().__init__(n, m)
            self.alpha = self._a
            self.gamma = self._g
            self.eps_start = self._es
            self.eps_end = self._ee
            self.epsilon = self._es
            self.Q = np.full((n, m), self._qi, dtype=float)
            self._rng = np.random.default_rng()
            self._ep = 0
            self._eval = False
            self._decay = (self._ee / self._es) ** (1.0 / MDP_N_TRAIN_EPISODES)
            # model: (s,a) -> list of (r, s') tuples
            self._model = {}
            self._seen = []  # ordered list of (s,a) pairs

        def start_episode(self):
            self._ep += 1
            if not self._eval:
                self.epsilon = max(self.eps_end, self.eps_start * (self._decay ** self._ep))

        def set_eval_mode(self, ev):
            self._eval = ev
            self.epsilon = 0.0 if ev else self.eps_start

        def act(self, s):
            if self.epsilon > 0 and self._rng.random() < self.epsilon:
                return int(self._rng.integers(0, self.n_actions))
            return int(np.argmax(self.Q[s]))

        def update(self, s, a, r, ns, done):
            # real update
            t = r + (self.gamma * np.max(self.Q[ns]) if not done and ns is not None else 0)
            self.Q[s, a] += self.alpha * (t - self.Q[s, a])

            # store in model
            key = (s, a)
            if key not in self._model:
                self._model[key] = []
                self._seen.append(key)
            self._model[key].append((r, ns, done))

            # simulated updates (Dyna planning)
            if not self._eval and self._seen:
                for _ in range(self._np):
                    idx = int(self._rng.integers(0, len(self._seen)))
                    ps, pa = self._seen[idx]
                    pr, pns, pdone = self._model[(ps, pa)][
                        int(self._rng.integers(0, len(self._model[(ps, pa)])))
                    ]
                    pt = pr + (self.gamma * np.max(self.Q[pns]) if not pdone and pns is not None else 0)
                    self.Q[ps, pa] += self.alpha * (pt - self.Q[ps, pa])

    _Dyna.__name__ = f"Dyna_a{alpha}_n{n_plan}"
    return _Dyna


# ── UCB action selection ───────────────────────────────────────────────────
def make_ucb_mdp(alpha, gamma, q_init, c_ucb):
    class _UCB(MDPAgent):
        _a, _g, _qi, _c = alpha, gamma, q_init, c_ucb

        def __init__(self, n, m):
            super().__init__(n, m)
            self.alpha = self._a
            self.gamma = self._g
            self.Q = np.full((n, m), self._qi, dtype=float)
            self._N_sa = np.zeros((n, m), dtype=float)
            self._ep = 0
            self._eval = False

        def start_episode(self):
            self._ep += 1

        def set_eval_mode(self, ev):
            self._eval = ev

        def act(self, s):
            if self._eval:
                return int(np.argmax(self.Q[s]))
            n_s = self._N_sa[s].sum() + 1.0
            bonus = self._c * np.sqrt(np.log(n_s) / (self._N_sa[s] + 1.0))
            return int(np.argmax(self.Q[s] + bonus))

        def update(self, s, a, r, ns, done):
            self._N_sa[s, a] += 1
            t = r + (self.gamma * np.max(self.Q[ns]) if not done and ns is not None else 0)
            self.Q[s, a] += self.alpha * (t - self.Q[s, a])

    _UCB.__name__ = f"UCB_a{alpha}_c{c_ucb}"
    return _UCB


print(f"Current best: {CURRENT}\n")
results = []

# ── Dyna-Q grid ───────────────────────────────────────────────────────────
print("=== Dyna-Q ===")
for n_plan in [5, 10, 20, 50]:
    for alpha in [0.03, 0.05]:
        for q_init in [0.05, 0.07]:
            cls = make_dyna(alpha, 0.95, 0.5, 0.10, q_init, n_plan)
            r = run_mdp_eval(cls)
            s = r["score"]
            results.append(("Dyna", s, alpha, 0.95, 0.5, 0.10, q_init, n_plan, None))
            marker = " *** BETTER" if s > CURRENT else ""
            print(f"  n_plan={n_plan:2d} a={alpha} q={q_init}  score={s:.4f}{marker}")

# ── UCB MDP grid ──────────────────────────────────────────────────────────
print("\n=== UCB action selection ===")
for alpha in [0.03, 0.05, 0.07]:
    for q_init in [0.03, 0.05, 0.07]:
        for c_ucb in [0.001, 0.003, 0.005, 0.010, 0.020]:
            cls = make_ucb_mdp(alpha, 0.95, q_init, c_ucb)
            r = run_mdp_eval(cls)
            s = r["score"]
            results.append(("UCB", s, alpha, 0.95, None, None, q_init, None, c_ucb))
            if s > CURRENT:
                print(f"  *** a={alpha} q={q_init} c={c_ucb}  score={s:.4f}")

# ── Summary ───────────────────────────────────────────────────────────────
results.sort(key=lambda x: x[1], reverse=True)
print(f"\nTop 10:")
for typ, s, alpha, gamma, es, ee, qi, np_, c in results[:10]:
    extra = f" n_plan={np_}" if np_ else f" c={c}"
    print(f"  {typ}  score={s:.4f}  a={alpha}{extra}  q={qi}")

best = results[0]
print(f"\nBest: {best[0]}  score={best[1]:.4f}  vs current {CURRENT}  delta={best[1]-CURRENT:+.4f}")
if best[1] > CURRENT:
    print("IMPROVEMENT — update IM07_agent_mdp.py")
else:
    print("No improvement. Current is optimal.")
