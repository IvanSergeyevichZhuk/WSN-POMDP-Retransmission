"""
Advantage maps on the grid T_z2 x p(z_1).

Four panels (full version):
  (a) Delta cost = (cost_CSMA - cost_joint) / cost_CSMA, %
  (b) Delta cost = (cost_heur - cost_joint) / cost_heur, %
  (c) P_{S_bad}(joint), %
  (d) absolute cost_joint (context: how expensive the task is overall)

Also produces a compact two-panel version for the paper (panels (a) and (b)).
"""
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

OUT = Path(__file__).resolve().parent
with open(OUT / 'wsn_lit_grid.pkl', 'rb') as f:
    D = pickle.load(f)

Tz2_values = D['Tz2']
p1_values  = D['p1']
grid       = D['grid']

n_Tz2 = len(Tz2_values)
n_p1  = len(p1_values)

cost_joint = np.zeros((n_Tz2, n_p1))
cost_csma  = np.zeros((n_Tz2, n_p1))
cost_heur  = np.zeros((n_Tz2, n_p1))
sbad_joint = np.zeros((n_Tz2, n_p1))
sbad_csma  = np.zeros((n_Tz2, n_p1))
dobs_joint = np.zeros((n_Tz2, n_p1))

for i, Tz2 in enumerate(Tz2_values):
    for j, p1 in enumerate(p1_values):
        s = grid[(Tz2, p1)]['stats']
        cost_joint[i, j] = s['joint']['mean']
        cost_csma[i, j]  = s['csma']['mean']
        cost_heur[i, j]  = s['heuristic']['mean']
        sbad_joint[i, j] = s['joint']['s_bad']
        sbad_csma[i, j]  = s['csma']['s_bad']
        dobs_joint[i, j] = s['joint']['d_obs']

delta_csma = (cost_csma - cost_joint) / cost_csma * 100.0
delta_heur = (cost_heur - cost_joint) / cost_heur * 100.0

# -------------------------------------------------------------------------
# Print tables (for inclusion in the paper if needed)
# -------------------------------------------------------------------------
def print_table(name, M, fmt='{:7.2f}'):
    print(f"\n{name}:")
    hdr = ' ' * 10 + '|' + ''.join(f'  p1={p:4.2f} ' for p in p1_values)
    print(hdr)
    print('-' * len(hdr))
    for i, Tz2 in enumerate(Tz2_values):
        row = f'Tz2={Tz2:5d} |'
        for j in range(n_p1):
            row += ' ' + fmt.format(M[i, j])
        print(row)

print_table('cost_joint',        cost_joint)
print_table('cost_CSMA/CA',      cost_csma)
print_table('cost_Heuristic',    cost_heur)
print_table('Delta cost (joint vs CSMA/CA), %', delta_csma)
print_table('Delta cost (joint vs Heur), %',    delta_heur)
print_table('P_S_bad (joint), %', sbad_joint*100)

# -------------------------------------------------------------------------
# Four-panel figure (y-axis — T_z2, x-axis — p(z_1))
# -------------------------------------------------------------------------
fig, axs = plt.subplots(2, 2, figsize=(13, 10.5))
fig.suptitle(
    r'Advantage map on the grid $T_{z_2} \times p(z_1)$'
    f'\n(T=75 slots, N_episodes=3000; other parameters — reference calibration)',
    fontsize=12)

def show(ax, M, title, cmap, vmin=None, vmax=None, fmt='{:.1f}', unit=''):
    im = ax.imshow(M, aspect='auto', cmap=cmap, origin='lower',
                   vmin=vmin, vmax=vmax)
    ax.set_xticks(range(n_p1))
    ax.set_xticklabels([f'{p:.2f}' for p in p1_values])
    ax.set_yticks(range(n_Tz2))
    ax.set_yticklabels([f'{T}' for T in Tz2_values])
    ax.set_xlabel(r'$p(z_1)$ — PRR of the moderate regime')
    ax.set_ylabel(r'$T_{z_2}$ — bad regime duration, slots')
    ax.set_title(title)
    for i in range(n_Tz2):
        for j in range(n_p1):
            ax.text(j, i, fmt.format(M[i, j]) + unit,
                    ha='center', va='center',
                    color='black' if (vmin is None or M[i, j] < (vmin + vmax)/1.8 if vmax else True) else 'white',
                    fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.045, pad=0.03)

# (a) Delta cost vs CSMA
show(axs[0, 0], delta_csma, r'(a) $\Delta$ cost: joint vs IEEE 802.15.4 CSMA/CA, %',
     cmap='YlGn', vmin=0, vmax=55, fmt='{:.1f}', unit='')

# (b) Delta cost vs Heuristic
show(axs[0, 1], delta_heur, r'(b) $\Delta$ cost: joint vs Heuristic-CCA, %',
     cmap='YlGn', vmin=0, vmax=55, fmt='{:.1f}', unit='')

# (c) S_bad for joint
show(axs[1, 0], sbad_joint*100, r'(c) $P_{S_{\mathrm{bad}}}$ of joint, %',
     cmap='Oranges', vmin=0, vmax=max(sbad_joint.max()*100, 5),
     fmt='{:.1f}', unit='')

# (d) absolute cost of joint
show(axs[1, 1], cost_joint, r'(d) mean episode cost, joint',
     cmap='Blues', vmin=cost_joint.min(), vmax=cost_joint.max(),
     fmt='{:.1f}', unit='')

plt.tight_layout(rect=[0, 0, 1, 0.955])
out_png = OUT / 'wsn_lit_grid_map.png'
plt.savefig(out_png, dpi=140, bbox_inches='tight')
print(f"\nFigure: {out_png}")

# -------------------------------------------------------------------------
# Compact two-panel PNG (main figure for the paper)
# -------------------------------------------------------------------------
fig2, axs2 = plt.subplots(1, 2, figsize=(14, 5.5))
show(axs2[0], delta_csma, r'$\Delta$ cost: joint vs CSMA/CA, %',
     cmap='YlGn', vmin=0, vmax=55)
show(axs2[1], delta_heur, r'$\Delta$ cost: joint vs Heuristic-CCA, %',
     cmap='YlGn', vmin=0, vmax=55)
fig2.suptitle(
    r'Advantage map of the proposed method (grid $T_{z_2} \times p(z_1)$)', fontsize=12)
plt.tight_layout(rect=[0, 0, 1, 0.95])
out_png2 = OUT / 'wsn_lit_grid_contrasts.png'
plt.savefig(out_png2, dpi=140, bbox_inches='tight')
print(f"Figure: {out_png2}")
