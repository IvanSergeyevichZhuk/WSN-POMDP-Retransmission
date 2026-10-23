"""
Pareto frontier demonstrating that the joint PBVI policy dominates
the baseline policies in the delivery-energy plane.

Parameterization: C_noncom in {30, 50, 70, 100, 150, 200, 300, 500}.
For each value:
  1. Recompute the PBVI policy (only C_noncom changes).
  2. Run MC with 10,000 episodes and record
     (delivery_obs, host_rx, energy, s_bad).

The energy metric is the sum of radio-level costs
(C_CCA * N_CCA + C_RTX * N_RTX); it is a physical quantity that does
not depend on the cost-structure parameters.

Baseline policies CSMA/CA and Heuristic-CCA each contribute a single
operating point (their behaviour is not parameterized).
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
    Y_ACK, Y_ANR, Y_ELOW, Y_EMID, Y_EHIGH, Y_SIL,
    Pi, W, filter_joint, b0_fresh, PI_INF,
)
import wsn_lit_step4 as s4
import wsn_lit_step5 as s5

OUT = Path(__file__).resolve().parent

# Constants (fixed across the sweep)
T_HORIZON = 75
N_BELIEFS = 500
N_EPISODES = 10000

C_TIME, C_CCA_COST, C_RTX = 0.1, 0.2, 10.0
C_BAD = 50.0

# Parameterization: C_abandon = C_noncom = X — represents the user's
# chosen 'delivery priority' (stronger penalty against dropping / missing).
X_VALUES = [30, 50, 70, 100, 150, 200, 300, 500]

# -------------------------------------------------------------------------
# MC: collect delivery, host_rx, energy, s_bad
# -------------------------------------------------------------------------
def run_episode_metrics(policy_type, policy_fn, z0, rng, c_noncom):
    """Run a single episode under the given policy and C_noncom.
    Return per-episode metrics."""
    b = b0_fresh()
    x_t, z_t = X_NOT, z0
    state = {'b': b, 'retries': 0, 'backoff': 0,
             'last_probe_y': None, 'last_probe_t': -10}

    cost = 0.0
    energy = 0.0        # radio-level cost only
    s_bad = 0
    delivered_obs = False
    host_rx = False

    for t in range(T_HORIZON):
        if policy_type == 'joint':
            u = policy_fn(state, t)
        elif policy_type == 'csma':
            if state['retries'] >= 7: u = U_ABT
            elif state['backoff'] > 0: u = U_WAIT
            else: u = U_RTX
        elif policy_type == 'heuristic':
            if state['retries'] >= 7: u = U_ABT
            elif state['backoff'] > 0: u = U_WAIT
            elif state['last_probe_y'] is None or (t - state['last_probe_t']) >= 5:
                u = U_CCA
            elif state['last_probe_y'] == Y_ELOW:
                u = U_RTX
            else:
                u = U_WAIT

        active = (x_t == X_NOT)
        if u == U_WAIT:
            if active: cost += C_TIME
        elif u == U_CCA:
            if active: cost += C_TIME
            cost += C_CCA_COST
            energy += C_CCA_COST
        elif u == U_RTX:
            if active: cost += C_TIME
            cost += C_RTX
            energy += C_RTX
            if x_t == X_DONE:
                cost += C_BAD; s_bad += 1
            state['retries'] += 1
        elif u == U_ABT:
            # C_abandon = c_noncom per the current parameterization
            if active: cost += c_noncom
            break

        z_next = int(rng.choice(NZ, p=Pi[z_t]))
        flat = W[u, z_next, x_t].flatten()
        if flat.sum() < 1e-12: break
        idx = rng.choice(NX * NY, p=flat / flat.sum())
        x_next, y = int(idx // NY), int(idx % NY)

        if state['backoff'] > 0:
            state['backoff'] -= 1
        if policy_type == 'joint':
            state['b'] = filter_joint(state['b'], u, y)
        elif policy_type in ('csma', 'heuristic'):
            if u == U_RTX and y == Y_ANR:
                state['backoff'] = int(rng.integers(1, 4))
            if policy_type == 'heuristic' and u == U_CCA:
                state['last_probe_y'] = y
                state['last_probe_t'] = t

        x_t, z_t = x_next, z_next
        if x_t == X_DONE: host_rx = True
        if y == Y_ACK:
            delivered_obs = True
            break
    else:
        if x_t == X_NOT:
            cost += c_noncom

    if x_t == X_DONE: host_rx = True
    return cost, energy, s_bad > 0, delivered_obs, host_rx


def run_mc(policy_type, policy_fn, c_noncom, seed=1):
    rng = np.random.default_rng(seed)
    costs, energies, sbs, dobs, hrxs = [], [], [], [], []
    for _ in range(N_EPISODES):
        z0 = int(rng.choice(NZ, p=PI_INF))
        c, e, sb, dob, hrx = run_episode_metrics(
            policy_type, policy_fn, z0, rng, c_noncom)
        costs.append(c); energies.append(e); sbs.append(sb)
        dobs.append(dob); hrxs.append(hrx)
    return {
        'mean_cost': np.mean(costs),
        'sem_cost': np.std(costs) / np.sqrt(N_EPISODES),
        'mean_energy': np.mean(energies),
        'sem_energy': np.std(energies) / np.sqrt(N_EPISODES),
        'delivery_obs': np.mean(dobs),
        'host_rx': np.mean(hrxs),
        's_bad': np.mean(sbs),
    }

# -------------------------------------------------------------------------
# Main loop (skipped if cached pkl exists — fast replot path)
# -------------------------------------------------------------------------
import pickle
cache_path = OUT / 'wsn_lit_pareto.pkl'

if cache_path.exists():
    print(f"Loading cached results from {cache_path} (skip MC compute)")
    with open(cache_path, 'rb') as f:
        cached = pickle.load(f)
    joint_points = cached['joint']
    csma_stats = cached['csma']
    heur_stats = cached['heur']
else:
    print(f"Pareto run: {len(X_VALUES)} points × {N_EPISODES} episodes")
    print(f"Parameterization: C_abandon = C_noncom = X\n")

    joint_points = []
    t0 = time.time()
    for X in X_VALUES:
        tt = time.time()
        s4.C_NONCOM = X
        s4.C_ABANDON = X
        c_nc = X
        # Policy recomputation
        beliefs = s4.sample_beliefs(N_BELIEFS)
        P_y, next_idx, is_term = s4.precompute_transitions(beliefs)
        V, pi = s4.backward_pass(beliefs, P_y, next_idx, is_term)
        beliefs_f = beliefs.reshape(len(beliefs), -1)

        def policy_fn(state, t, _pi=pi, _bf=beliefs_f):
            b_flat = state['b'].flatten()
            d = np.sum((_bf - b_flat) ** 2, axis=1)
            return int(_pi[t, int(np.argmin(d))])

        stats = run_mc('joint', policy_fn, c_nc, seed=1)
        joint_points.append((X, stats))
        dt = time.time() - tt
        print(f"  X={X:3d}  cost={stats['mean_cost']:6.2f}±{stats['sem_cost']:.2f}  "
              f"deliv={stats['delivery_obs']*100:5.2f}%  host_rx={stats['host_rx']*100:5.2f}%  "
              f"energy={stats['mean_energy']:5.2f}  S_bad={stats['s_bad']*100:4.2f}%  ({dt:.1f}s)")

    print("\nBaselines:")
    csma_stats = run_mc('csma', None, 50, seed=1)
    heur_stats = run_mc('heuristic', None, 50, seed=1)
    print(f"  CSMA/CA        cost={csma_stats['mean_cost']:6.2f}  "
          f"deliv={csma_stats['delivery_obs']*100:5.2f}%  "
          f"energy={csma_stats['mean_energy']:5.2f}")
    print(f"  Heuristic-CCA  cost={heur_stats['mean_cost']:6.2f}  "
          f"deliv={heur_stats['delivery_obs']*100:5.2f}%  "
          f"energy={heur_stats['mean_energy']:5.2f}")

    print(f"\nTotal {time.time() - t0:.1f}s")

    with open(cache_path, 'wb') as f:
        pickle.dump({'joint': joint_points, 'csma': csma_stats, 'heur': heur_stats,
                     'X_values': X_VALUES}, f)

# -------------------------------------------------------------------------
# Pareto plot: delivery vs. energy
# -------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# (A) delivery vs energy
ax = axes[0]
delivs = [s['delivery_obs']*100 for _, s in joint_points]
energies = [s['mean_energy'] for _, s in joint_points]
sem_e = [s['sem_energy'] for _, s in joint_points]

ax.errorbar(energies, delivs, xerr=sem_e, marker='o', color='#1565C0',
            lw=2, markersize=8, capsize=4, label='PBVI (joint) Pareto frontier')
# Operating-point labels: X = C_abandon = C_noncom
for (X, s), e, d in zip(joint_points, energies, delivs):
    ax.annotate(f'$X\\!=\\!{X}$',
                xy=(e, d), xytext=(5, -5),
                textcoords='offset points', fontsize=8, color='#1565C0')

ax.scatter([csma_stats['mean_energy']], [csma_stats['delivery_obs']*100],
           marker='s', color='#C62828', s=140, zorder=5,
           label='IEEE 802.15.4 CSMA/CA')
ax.scatter([heur_stats['mean_energy']], [heur_stats['delivery_obs']*100],
           marker='^', color='#EF6C00', s=140, zorder=5,
           label='Heuristic-CCA')

ax.set_xlabel('Transceiver energy per episode (arb. units)')
ax.set_ylabel('Observed delivery ratio $P_{\\mathrm{deliv}}^{\\mathrm{obs}}$, %')
ax.set_title('(a) Pareto frontier: delivery vs. energy')
ax.grid(True, alpha=0.3)
ax.legend(loc='lower right', fontsize=9)

# (B) delivery vs host_rx
ax = axes[1]
delivs_h = [s['host_rx']*100 for _, s in joint_points]

ax.errorbar(energies, delivs_h, xerr=sem_e, marker='o', color='#1565C0',
            lw=2, markersize=8, capsize=4, label='PBVI (joint), $P_{\\mathrm{host}}$')

for (X, s), e, d in zip(joint_points, energies, delivs_h):
    ax.annotate(f'$X\\!=\\!{X}$',
                xy=(e, d), xytext=(5, -5),
                textcoords='offset points', fontsize=8, color='#1565C0')

ax.scatter([csma_stats['mean_energy']], [csma_stats['host_rx']*100],
           marker='s', color='#C62828', s=140, zorder=5, label='CSMA/CA, $P_{\\mathrm{host}}$')
ax.scatter([heur_stats['mean_energy']], [heur_stats['host_rx']*100],
           marker='^', color='#EF6C00', s=140, zorder=5, label='Heuristic-CCA, $P_{\\mathrm{host}}$')

ax.set_xlabel('Transceiver energy per episode (arb. units)')
ax.set_ylabel('Actual host delivery ratio $P_{\\mathrm{host}}$, %')
ax.set_title('(b) Actual host delivery (incl. DAL) vs. energy')
ax.grid(True, alpha=0.3)
ax.legend(loc='lower right', fontsize=9)

fig.suptitle(
    r'Proposed method dominates baseline policies: '
    r'parameterization by $X = C_{\mathrm{abandon}} = C_{\mathrm{noncom}}$ (delivery priority)',
    fontsize=12)
plt.tight_layout(rect=[0, 0, 1, 0.95])
out = OUT / 'wsn_lit_pareto.png'
plt.savefig(out, dpi=140, bbox_inches='tight')
print(f"\nPareto figure: {out}")
