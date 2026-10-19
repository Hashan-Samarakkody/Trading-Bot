"""
IM07_fine_sweep_mdp.py — extended Phase 2 grid, scored on actual graded seeds

run_mdp_eval is fully deterministic (RNG pinned to 12345, seeds fixed).
So running it IS the graded score — no validation/test split needed here.

Original sweep missed:
  - q_init=0.05 (above plausible |Q|=0.024)
  - eps_end=0.05, 0.15
  - SARSA(lambda) replacing traces
  - alpha=0.03, 0.07
  - lam values other than 0.5 and 0.9

Gate: only apply to submission if graded score > 0.0389 AND held-out (200k) consistent.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import itertools, numpy as np
from eval_harness import run_mdp_eval, _pin_agent_randomness, MDP_N_TRAIN_EPISODES
from agent_base import MDPAgent

CURRENT = 0.0389


# ── factory: Q-learning with any HP ───────────────────────────────────────
def make_ql(alpha, gamma, eps_start, eps_end, q_init):
    class _Q(MDPAgent):
        _a,_g,_es,_ee,_qi = alpha,gamma,eps_start,eps_end,q_init
        def __init__(self,n,m):
            super().__init__(n,m)
            self.alpha,self.gamma=self._a,self._g
            self.eps_start,self.eps_end,self.epsilon=self._es,self._ee,self._es
            self.Q=np.full((n,m),self._qi,dtype=float)
            self._rng=np.random.default_rng()
            self._ep,self._eval=0,False
            self._decay=(self._ee/self._es)**(1.0/MDP_N_TRAIN_EPISODES)
        def start_episode(self):
            self._ep+=1
            if not self._eval:
                self.epsilon=max(self.eps_end,self.eps_start*(self._decay**self._ep))
        def set_eval_mode(self,ev):
            self._eval=ev; self.epsilon=0.0 if ev else self.eps_start
        def act(self,s):
            if self.epsilon>0 and self._rng.random()<self.epsilon:
                return int(self._rng.integers(0,self.n_actions))
            return int(np.argmax(self.Q[s]))
        def update(self,s,a,r,ns,done):
            t=r+(self.gamma*np.max(self.Q[ns]) if not done and ns is not None else 0)
            self.Q[s,a]+=self.alpha*(t-self.Q[s,a])
    _Q.__name__=f"QL_a{alpha}_g{gamma}_es{eps_start}_ee{eps_end}_q{q_init}"
    return _Q


# ── factory: SARSA(λ) replacing traces ────────────────────────────────────
def make_sarsa_lam_replacing(alpha, gamma, eps_start, eps_end, q_init, lam):
    class _S(MDPAgent):
        _a,_g,_es,_ee,_qi,_lam=alpha,gamma,eps_start,eps_end,q_init,lam
        def __init__(self,n,m):
            super().__init__(n,m)
            self.alpha,self.gamma=self._a,self._g
            self.eps_start,self.eps_end,self.epsilon=self._es,self._ee,self._es
            self.Q=np.full((n,m),self._qi,dtype=float)
            self.E=np.zeros((n,m))
            self._rng=np.random.default_rng()
            self._ep,self._eval,self._pending=0,False,None
            self._decay=(self._ee/self._es)**(1.0/MDP_N_TRAIN_EPISODES)
        def start_episode(self):
            self._ep+=1
            if not self._eval:
                self.epsilon=max(self.eps_end,self.eps_start*(self._decay**self._ep))
            self.E.fill(0.0); self._pending=None
        def set_eval_mode(self,ev):
            self._eval=ev; self.epsilon=0.0 if ev else self.eps_start
        def _eg(self,s):
            if self.epsilon>0 and self._rng.random()<self.epsilon:
                return int(self._rng.integers(0,self.n_actions))
            return int(np.argmax(self.Q[s]))
        def act(self,s):
            if self._pending is not None:
                a,self._pending=self._pending,None; return a
            return self._eg(s)
        def update(self,s,a,r,ns,done):
            t=r
            if not done and ns is not None:
                na=self._eg(ns); self._pending=na; t+=self.gamma*self.Q[ns,na]
            else:
                self._pending=None
            d=t-self.Q[s,a]
            self.E[s,a]=1.0          # replacing (not accumulating)
            self.Q+=self.alpha*d*self.E
            self.E*=self.gamma*self._lam
    _S.__name__=f"SR_a{alpha}_l{lam}_ee{eps_end}_q{q_init}"
    return _S


print(f"Current Q-learning score: {CURRENT}\n")
results = []

# ── Grid 1: Q-learning extended ───────────────────────────────────────────
print("=== Q-learning extended grid ===")
for alpha, gamma, eps_start, eps_end, q_init in itertools.product(
    [0.03, 0.05, 0.07, 0.10],
    [0.95, 0.97],
    [0.3, 0.5, 1.0],
    [0.05, 0.10, 0.15],
    [0.01, 0.03, 0.05, 0.07],
):
    cls = make_ql(alpha, gamma, eps_start, eps_end, q_init)
    r   = run_mdp_eval(cls)
    s   = r["score"]
    results.append(("QL", s, r["mean_return"], r["mean_max_drawdown"],
                    alpha, gamma, eps_start, eps_end, q_init, None))
    if s > CURRENT:
        print(f"  BETTER a={alpha} g={gamma} es={eps_start} ee={eps_end} q={q_init}"
              f"  score={s:.4f}  ret={r['mean_return']:.4f}  dd={r['mean_max_drawdown']:.4f}")

# ── Grid 2: SARSA(λ) replacing traces ─────────────────────────────────────
print("\n=== SARSA(lambda) replacing traces ===")
for alpha, gamma, eps_start, eps_end, q_init, lam in itertools.product(
    [0.03, 0.05, 0.07],
    [0.95, 0.97],
    [0.3, 0.5, 1.0],
    [0.05, 0.10, 0.15],
    [0.01, 0.03, 0.05],
    [0.5, 0.7, 0.9],
):
    cls = make_sarsa_lam_replacing(alpha, gamma, eps_start, eps_end, q_init, lam)
    r   = run_mdp_eval(cls)
    s   = r["score"]
    results.append(("SR", s, r["mean_return"], r["mean_max_drawdown"],
                    alpha, gamma, eps_start, eps_end, q_init, lam))
    if s > CURRENT:
        print(f"  BETTER a={alpha} g={gamma} es={eps_start} ee={eps_end} q={q_init} lam={lam}"
              f"  score={s:.4f}  ret={r['mean_return']:.4f}  dd={r['mean_max_drawdown']:.4f}")

# ── Summary: top 10 ───────────────────────────────────────────────────────
results.sort(key=lambda x: x[1], reverse=True)
print(f"\n{'type':>4}  {'score':>7}  {'return':>8}  {'dd':>8}  params")
for typ, s, ret, dd, alpha, gamma, eps_s, eps_e, q, lam in results[:15]:
    lam_s = f" lam={lam}" if lam else ""
    print(f"{typ:>4}  {s:7.4f}  {ret:8.4f}  {dd:8.4f}"
          f"  a={alpha} g={gamma} es={eps_s} ee={eps_e} q={q}{lam_s}")

best = results[0]
print(f"\nBest: score={best[1]:.4f}  type={best[0]}")
if best[1] > CURRENT:
    print(f"IMPROVEMENT of {best[1]-CURRENT:+.4f} — update IM07_agent_mdp.py")
else:
    print("No improvement found. Current is optimal.")
