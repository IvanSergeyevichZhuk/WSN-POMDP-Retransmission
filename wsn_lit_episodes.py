"""
Trace of three representative episodes for the paper's
'Example trajectories' section.

Three scenarios:
  (A) 'lucky good' : starts in good regime, first retransmit -> ack
  (B) 'DAL case'   : starts in good, retransmit -> anr (physically x_1!),
                      subsequent branching between retransmit, CCA, and
                      abandonment
  (C) 'bad regime' : starts in bad regime, several anr, policy learns to
                      wait, eventually a good regime arrives and the packet
                      is delivered

For each episode the figure shows:
  - sequence of actions along the time axis (coloured strip),
  - evolution of b(x_1) and q_z(t),
  - significant observations (ack, anr, E-*) marked on the time axis.
"""
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path

from wsn_lit_filter import (
    NX, NZ, NU, NY, X_NOT, X_DONE,
    U_WAIT, U_CCA, U_RTX, U_ABT,
    Y_ACK, Y_ANR, Y_ELOW, Y_EMID, Y_EHIGH, Y_SIL,
    Pi, W, filter_joint, b0_fresh, PI_INF, Z_NAMES, U_NAMES,
)

OUT = Path(__file__).resolve().parent
data = np.load(OUT / 'wsn_lit_step4.npz')
BELIEFS   = data['beliefs']
PI_OPT    = data['pi']
BELIEFS_F = BELIEFS.reshape(len(BELIEFS), -1)

U_COLORS = {U_WAIT: '#8CB4E8', U_CCA: '#F4C97C',
            U_RTX:  '#9FD69B', U_ABT: '#E89B9B'}
U_LABEL  = {U_WAIT: 'wait', U_CCA: 'CCA', U_RTX: 'RTX', U_ABT: 'abandon'}

T_HORIZON = 75

def nearest_idx(b):
    return int(np.argmin(np.sum((BELIEFS_F - b.flatten()) ** 2, axis=1)))

def forced_episode(forced_z_trajectory, forced_obs_at=None, max_t=T_HORIZON):
    """Generate an episode with a manually specified z-trajectory and
    (optionally) forced observations at prescribed time slots."""
    b = b0_fresh()
    x_t = X_NOT
    history = {'t': [], 'u': [], 'y': [], 'x_true': [], 'z_true': [],
               'bx1': [], 'qz': []}
    rng = np.random.default_rng(2026)

    history['t'].append(0)
    history['u'].append(None)
    history['y'].append(None)
    history['x_true'].append(x_t)
    history['z_true'].append(forced_z_trajectory[0])
    history['bx1'].append(float(b[X_DONE].sum()))
    history['qz'].append(b.sum(axis=0).copy())

    for t in range(min(max_t, len(forced_z_trajectory) - 1)):
        u = int(PI_OPT[t, nearest_idx(b)])
        z_next = forced_z_trajectory[t + 1]
        # Forced observation case
        if forced_obs_at is not None and t in forced_obs_at and \
           forced_obs_at[t][0] == u:
            y = forced_obs_at[t][1]
            x_next = forced_obs_at[t][2] if len(forced_obs_at[t]) > 2 else x_t
        else:
            # Sample from W
            flat = W[u, z_next, x_t].flatten()
            if flat.sum() < 1e-12:
                break
            idx = rng.choice(NX * NY, p=flat / flat.sum())
            x_next, y = int(idx // NY), int(idx % NY)

        b = filter_joint(b, u, y, )
        history['t'].append(t + 1)
        history['u'].append(u)
        history['y'].append(y)
        history['x_true'].append(x_next)
        history['z_true'].append(z_next)
        history['bx1'].append(float(b[X_DONE].sum()))
        history['qz'].append(b.sum(axis=0).copy())
        x_t = x_next
        if u == U_ABT:
            break
        if y == Y_ACK:
            break
    return history

# Monkey-patch filter_joint so forced_episode can call it without extra args
_orig_filter = filter_joint
def filter_joint(b, u, y):
    return _orig_filter(b, u, y)

# -------------------------------------------------------------------------
# Scenarios
# -------------------------------------------------------------------------

def episode_A():
    """lucky good: good channel throughout; first RTX -> ack."""
    z_traj = [0] * (T_HORIZON + 1)
    forced = {0: (U_RTX, Y_ACK, X_DONE)}
    return forced_episode(z_traj, forced)

def episode_B():
    """DAL: good channel; first RTX -> anr although x actually -> x_1;
    policy must decide between retransmit, CCA probing and abandonment."""
    z_traj = [0] * (T_HORIZON + 1)
    forced = {0: (U_RTX, Y_ANR, X_DONE)}
    return forced_episode(z_traj, forced)

def episode_C():
    """bad regime: first ~30 slots in the bad regime, then transition
    to the good regime. No forced observations; physics runs freely."""
    z_traj = [2] * 30 + [0] * (T_HORIZON + 1 - 30)
    return forced_episode(z_traj, forced_obs_at=None)

# -------------------------------------------------------------------------
# Plotting
# -------------------------------------------------------------------------

def draw_episode(ax_actions, ax_beliefs, hist, title):
    T = len(hist['t'])

    # 1. Action strip
    for t_idx in range(1, T):
        u = hist['u'][t_idx]
        y = hist['y'][t_idx]
        if u is None: continue
        ax_actions.add_patch(Rectangle((t_idx - 1, 0), 1, 1,
                                       facecolor=U_COLORS[u],
                                       edgecolor='white', linewidth=0.3))
        if y == Y_ACK:
            ax_actions.plot(t_idx - 0.5, 0.5, marker='*', color='darkgreen',
                            markersize=18, zorder=5)
        elif y == Y_ANR:
            ax_actions.plot(t_idx - 0.5, 0.5, marker='x', color='darkred',
                            markersize=11, zorder=5, mew=2)
    ax_actions.set_xlim(0, max(T - 1, 1))
    ax_actions.set_ylim(0, 1)
    ax_actions.set_yticks([])
    ax_actions.set_xticks(np.linspace(0, max(T - 1, 1), 6).astype(int))
    ax_actions.set_xlabel('')
    ax_actions.set_title(title, fontsize=11)

    # 2. b(x_1) and q_z(t)
    ts = hist['t']
    bx1 = hist['bx1']
    qz = np.array(hist['qz'])

    ax_beliefs.plot(ts, bx1, color='#2E7D32', lw=2.0, label=r'$b(x_1)$')
    ax_beliefs.plot(ts, qz[:, 0], color='#1565C0', lw=1.3,
                    linestyle='--', label=r'$q(z_0)$ good')
    ax_beliefs.plot(ts, qz[:, 1], color='#EF6C00', lw=1.3,
                    linestyle='--', label=r'$q(z_1)$ moderate')
    ax_beliefs.plot(ts, qz[:, 2], color='#C62828', lw=1.3,
                    linestyle='--', label=r'$q(z_2)$ bad')
    ax_beliefs.set_xlim(0, max(T - 1, 1))
    ax_beliefs.set_ylim(-0.03, 1.03)
    ax_beliefs.set_xlabel('Time slot $t$')
    ax_beliefs.set_ylabel('Probability')
    ax_beliefs.grid(True, alpha=0.3)
    ax_beliefs.legend(loc='center right', fontsize=8, framealpha=0.9)

# -------------------------------------------------------------------------
# Figure
# -------------------------------------------------------------------------

episodes = [
    ('(A) lucky: immediate ack in good regime', episode_A()),
    ('(B) DAL: anr while actually x_1 → policy picks CCA/wait', episode_B()),
    ('(C) bad → good: policy learns to wait', episode_C()),
]

fig, axs = plt.subplots(6, 1, figsize=(13, 11),
                       gridspec_kw={'height_ratios': [0.5, 1.6, 0.5, 1.6, 0.5, 1.6]})

for idx, (title, hist) in enumerate(episodes):
    draw_episode(axs[2 * idx], axs[2 * idx + 1], hist, title)

# Action legend
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
legend_elems = [
    Patch(facecolor=U_COLORS[U_WAIT], label='wait'),
    Patch(facecolor=U_COLORS[U_CCA],  label='CCA-probe'),
    Patch(facecolor=U_COLORS[U_RTX],  label='retransmit'),
    Patch(facecolor=U_COLORS[U_ABT],  label='abandon'),
    Line2D([0], [0], marker='*', color='darkgreen', markersize=14, lw=0, label='ack'),
    Line2D([0], [0], marker='x', color='darkred',   markersize=10, lw=0, mew=2, label='anr'),
]
fig.legend(handles=legend_elems, loc='upper center',
           ncol=6, bbox_to_anchor=(0.5, 1.00), frameon=False, fontsize=10)

plt.tight_layout(rect=[0, 0, 1, 0.97])
out = OUT / 'wsn_lit_episodes.png'
plt.savefig(out, dpi=140, bbox_inches='tight')
print(f"Episodes figure: {out}")

# Per-episode summary table
print()
for title, hist in episodes:
    print(f"\n{title}")
    print(f"  Duration: {len(hist['t'])-1} slots")
    acts = [U_LABEL[u] if u is not None else '-' for u in hist['u'][1:]]
    print(f"  Actions: {' '.join(acts[:20])}{'...' if len(acts)>20 else ''}")
    print(f"  Final: x={'DONE' if hist['x_true'][-1]==X_DONE else 'NOT'}, "
          f"b(x_1)={hist['bx1'][-1]:.3f}")
