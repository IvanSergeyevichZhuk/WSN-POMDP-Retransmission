"""
Convergence of V_PBVI towards MC estimates as N_beliefs grows.

For each N in {100, 200, 400, 800, 1500}:
  1. Compute the PBVI policy and V*(b_0).
  2. Run Monte Carlo (3000 episodes) under that policy and record the
     empirical episode cost.

The channel calibration is the literature-based reference; all other
parameters are fixed.
"""
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

from wsn_lit_filter import (
    NX, NZ, NU, NY, X_NOT, X_DONE,
    U_WAIT, U_CCA, U_RTX, U_ABT,
    Y_ACK, Y_ANR, Y_SIL,
    Pi, W, filter_joint, b0_fresh, PI_INF,
)
import wsn_lit_step4 as s4
import wsn_lit_step5 as s5

OUT = Path(__file__).resolve().parent

N_values = [100, 200, 400, 800, 1500]
N_EPISODES = 3000

import pickle
cache_path = OUT / 'wsn_lit_convergence.pkl'

if cache_path.exists():
    print(f"Loading cached convergence results from {cache_path} (skip PBVI compute)")
    with open(cache_path, 'rb') as f:
        results = pickle.load(f)
else:
    results = []
    for N in N_values:
        print(f"\n--- N_beliefs = {N} ---")
        t0 = time.time()
        # Override parameter inside s4 module (one-shot patch)
        s4.N_BELIEFS = N
        beliefs = s4.sample_beliefs(N)
        P_y, next_idx, is_term = s4.precompute_transitions(beliefs)
        V, pi = s4.backward_pass(beliefs, P_y, next_idx, is_term)

        b0 = b0_fresh()
        beliefs_f = beliefs.reshape(len(beliefs), -1)
        k0 = int(np.argmin(np.sum((beliefs_f - b0.flatten()) ** 2, axis=1)))
        V_pbvi = float(V[0, k0])

        # MC with this policy
        s5.BELIEFS = beliefs
        s5.PI_OPT = pi
        s5.BELIEFS_FLAT = beliefs_f

        def pol(state, t):
            b = state['b']
            return int(pi[t, int(np.argmin(np.sum((beliefs_f - b.flatten()) ** 2, axis=1)))])

        rng = np.random.default_rng(1)
        costs = []
        for _ in range(N_EPISODES):
            z0 = int(rng.choice(NZ, p=PI_INF))
            res = s5.run_episode(pol, 'joint', z0, rng)
            costs.append(res['total_cost'])
        costs = np.array(costs)
        mc_mean = float(costs.mean())
        mc_sem = float(costs.std() / np.sqrt(N_EPISODES))

        dt = time.time() - t0
        gap = (mc_mean - V_pbvi) / V_pbvi * 100
        print(f"  V*(b_0) PBVI = {V_pbvi:.3f}")
        print(f"  MC         = {mc_mean:.3f} ± {mc_sem:.3f}")
        print(f"  Gap        = {gap:+.2f}%  ({dt:.1f}s)")
        results.append((N, V_pbvi, mc_mean, mc_sem, dt, gap))

    with open(cache_path, 'wb') as f:
        pickle.dump(results, f)

# Table
print("\n" + "=" * 70)
print(f"{'N_beliefs':>10s} | {'V_PBVI':>8s} | {'MC':>14s} | {'gap':>8s} | {'time':>7s}")
print("-" * 70)
for N, V, mc, sem, dt, gap in results:
    print(f"{N:>10d} | {V:>8.3f} | {mc:>8.3f}±{sem:>4.3f} | {gap:>+7.2f}% | {dt:>6.1f}s")
print("=" * 70)

# Figure
fig, ax = plt.subplots(figsize=(8, 5))
Ns = [r[0] for r in results]
Vs = [r[1] for r in results]
MCs = [r[2] for r in results]
SEMs = [r[3] for r in results]

ax.plot(Ns, Vs, marker='s', color='#1565C0', lw=2, label=r'$V^{\mathrm{PBVI}}(b_0)$ (theory)')
ax.errorbar(Ns, MCs, yerr=SEMs, marker='o', color='#C62828', lw=2,
            capsize=4, label=r'$\overline{c}_{\mathrm{MC}}$ (empirical, 3000 episodes)')
ax.set_xscale('log')
ax.set_xlabel(r'$N_{\mathrm{beliefs}}$')
ax.set_ylabel('Episode cost')
ax.set_title(r'Convergence of $V^{\mathrm{PBVI}}(b_0)$ to MC estimate vs. $N_{\mathrm{beliefs}}$')
ax.grid(True, alpha=0.3)
ax.legend(fontsize=10)
plt.tight_layout()
out = OUT / 'wsn_lit_convergence.png'
plt.savefig(out, dpi=140, bbox_inches='tight')
print(f"\nFigure: {out}")
