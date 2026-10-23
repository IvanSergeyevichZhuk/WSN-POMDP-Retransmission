"""
Optimal-policy map on the Z-simplex for several values of beta = b(x_1).

Simplifying assumption for visualization: at a fixed beta, the mass over x_0
is distributed on the Z-simplex as q_{x_0}(z); the x_1-mass is placed
uniformly over z (this is only a visual projection).

Three panels: beta = 0.0 (fresh packet), beta = 0.1, beta = 0.3.
At every point of the Z-simplex we find the nearest belief in the PBVI
support set and read pi_t(b) at the mid-horizon time slot.
"""
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from pathlib import Path

OUT = Path(__file__).resolve().parent
data = np.load(OUT / 'wsn_lit_step4.npz')
BELIEFS   = data['beliefs']
PI_OPT    = data['pi']
BELIEFS_F = BELIEFS.reshape(len(BELIEFS), -1)

NX, NZ = 2, 3
U_NAMES = ['wait', 'CCA-probe', 'retransmit', 'abandon']
U_COLORS = {0: '#8CB4E8',   # wait — light blue
            1: '#F4C97C',   # CCA  — sand
            2: '#9FD69B',   # retransmit — green
            3: '#E89B9B'}   # abandon — pink

T_PLOT = 30  # mid-horizon time slot

def nearest(b_flat):
    d = np.sum((BELIEFS_F - b_flat) ** 2, axis=1)
    return int(np.argmin(d))

def build_belief(q_z, beta):
    """Build belief vector: beta = b(x_1); (1 - beta) mass sits on x_0 with
    channel-marginal q_z. The x_1-mass is distributed uniformly over z
    (visualization-only simplification; it is invariant under retransmit
    from x_1 anyway)."""
    b = np.zeros((NX, NZ))
    b[0, :] = (1 - beta) * q_z
    b[1, :] = beta / NZ
    return b

def generate_simplex_points(n_sub=25):
    """Triangulation of the Z-simplex for colouring."""
    pts = []
    for i in range(n_sub + 1):
        for j in range(n_sub + 1 - i):
            k = n_sub - i - j
            pts.append((i / n_sub, j / n_sub, k / n_sub))
    return np.array(pts)

def ternary_xy(q):
    """Barycentric -> 2D Cartesian coordinates.
       z_0 -> lower-left vertex, z_1 -> lower-right vertex, z_2 -> top vertex.
    """
    x = q[:, 1] + 0.5 * q[:, 2]
    y = (np.sqrt(3) / 2) * q[:, 2]
    return x, y

# -------------------------------------------------------------------------

qpts = generate_simplex_points(n_sub=30)
x_tri, y_tri = ternary_xy(qpts)
triang = mtri.Triangulation(x_tri, y_tri)

betas = [0.0, 0.10, 0.30]
fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))

for ax, beta in zip(axes, betas):
    # Compute optimal action at every simplex point
    actions = np.zeros(len(qpts), dtype=int)
    for i, q in enumerate(qpts):
        b = build_belief(q, beta)
        idx = nearest(b.flatten())
        actions[i] = PI_OPT[T_PLOT, idx]

    # Scatter colored by action
    for u in range(4):
        mask = (actions == u)
        if mask.sum() == 0:
            continue
        ax.scatter(x_tri[mask], y_tri[mask], c=U_COLORS[u], s=55,
                   edgecolors='none', label=U_NAMES[u])

    # Triangle outline
    tri_x = [0, 1, 0.5, 0]
    tri_y = [0, 0, np.sqrt(3) / 2, 0]
    ax.plot(tri_x, tri_y, 'k-', lw=1.2)

    # Vertex labels
    ax.text(-0.03, -0.05, r'$z_0$ good', fontsize=11, ha='right')
    ax.text(1.03,  -0.05, r'$z_1$ moderate', fontsize=11, ha='left')
    ax.text(0.5,   np.sqrt(3)/2 + 0.04, r'$z_2$ bad', fontsize=11, ha='center')

    ax.set_title(fr'$\beta = b(x_1) = {beta:.2f}$   (t = {T_PLOT})')
    ax.set_xlim(-0.15, 1.15)
    ax.set_ylim(-0.12, np.sqrt(3)/2 + 0.12)
    ax.set_aspect('equal')
    ax.axis('off')
    if beta == 0.0:
        ax.legend(loc='upper left', frameon=True, fontsize=10)

fig.suptitle(
    'Structure of the optimal policy on the Z-simplex\n'
    r'(reference calibration, $T=75$, mid-horizon slice)',
    fontsize=12)
plt.tight_layout(rect=[0, 0, 1, 0.95])
out = OUT / 'wsn_lit_policy_map.png'
plt.savefig(out, dpi=140, bbox_inches='tight')
print(f"Policy map saved: {out}")
