"""
Belief filter b_t(x, z) for WSN — literature-based calibration (v5-lit, 2026-10-14).

Differences from v3/v4:
  - p(z), q_ack(z) are specified DIRECTLY (not derived from BER/duty).
  - Values are medians of literature ranges (Zuniga 2007, Srinivasan 2010,
    Boano 2011, Hithnawi 2016, Zarikoff & Leith 2011).
  - cca-blocked outcome removed (retransmit is unconditional);
    silent observation kept for wait/abandon.
  - T_z = (150, 100, 100) slots — average sojourn times from literature.

State and observation spaces:
  X = {x_0 = packet not delivered, x_1 = packet delivered}  (NX = 2)
  Z = {z_0 = good, z_1 = moderate, z_2 = bad}               (NZ = 3)
  U = {wait, CCA-probe, retransmit, abandon}                 (NU = 4)
  Y = {ack, anr, E-low, E-mid, E-high, silent}               (NY = 6)
"""
import numpy as np

X_NAMES = ['not delivered', 'delivered']
Z_NAMES = ['good', 'moderate', 'bad']
U_NAMES = ['wait', 'CCA-probe', 'retransmit', 'abandon']
Y_NAMES = ['ack', 'anr', 'E-low', 'E-mid', 'E-high', 'silent']

NX, NZ, NU, NY = 2, 3, 4, 6
X_NOT, X_DONE = 0, 1
Z_G, Z_F, Z_B = 0, 1, 2
U_WAIT, U_CCA, U_RTX, U_ABT = 0, 1, 2, 3
Y_ACK, Y_ANR, Y_ELOW, Y_EMID, Y_EHIGH, Y_SIL = 0, 1, 2, 3, 4, 5

# =========================================================================
# Reference channel calibration (literature-based values)
# =========================================================================

# Data delivery and ACK return probabilities per regime
p_arr    = np.array([0.95,  0.60,  0.25 ])  # p(z) = P(data delivered in regime z)
q_ack_arr = np.array([0.989, 0.886, 0.740])  # q_ack(z) = P(ack returned | data delivered)

# alpha(z) = P(x_1 | anr, z) — derived, not specified
alpha_arr = p_arr * (1 - q_ack_arr) / (1 - p_arr * q_ack_arr)

# Regime transition matrix v2 (2026-10-16): T_z = (150, 100, 100),
# with transitions between z_1 and z_2 routed predominantly through z_0.
#   Pi_00 = 1 - 1/150 ≈ 0.9933
#   Pi_11 = 1 - 1/100 = 0.99
#   Pi_22 = 1 - 1/100 = 0.99
# Off-diagonal mass distributed asymmetrically:
#   from z_0: 75% → z_1, 25% → z_2
#   from z_1: 98% → z_0, 2% → z_2
#   from z_2: 99% → z_0, 1% → z_1
# T_z_0 reduced from 500 to 150 slots to increase the share of
# episodes exposed to interference.
Pi = np.array([
    [0.9933,  0.0050, 0.0017],
    [0.0098,  0.9900, 0.0002],
    [0.0099,  0.0001, 0.9900],
])
Pi = Pi / Pi.sum(axis=1, keepdims=True)

# ED-level profiles for CCA-probe (variant A — WiFi + microwave physics)
L_C = np.array([
    #  E-low  E-mid  E-high
    [0.95,   0.04,   0.01 ],  # z_0 good
    [0.25,   0.65,   0.10 ],  # z_1 moderate (WiFi-like)
    [0.45,   0.05,   0.50 ],  # z_2 bad      (microwave-like, bimodal)
])

# =========================================================================
# Joint transition–observation kernel W
# =========================================================================

def _build_W():
    """W[u, z, x, x', y] = P(x_{t+1} = x', y_{t+1} = y | x_t = x, u_t = u, z_{t+1} = z')."""
    W = np.zeros((NU, NZ, NX, NX, NY))
    for z in range(NZ):
        p = p_arr[z]
        q = q_ack_arr[z]

        # retransmit from x_0 (not delivered)
        W[U_RTX, z, X_NOT,  X_NOT,  Y_ANR]  = 1 - p                # data did not reach host
        W[U_RTX, z, X_NOT,  X_DONE, Y_ACK]  = p * q                # TX + ACK both succeeded
        W[U_RTX, z, X_NOT,  X_DONE, Y_ANR]  = p * (1 - q)          # DAL: TX reached, ACK lost

        # retransmit from x_1 (S_bad event): x unchanged, but the host
        # transmits a hardware ACK on any correctly received frame per
        # IEEE 802.15.4 (including duplicate frames). Thus the duplicate
        # reaches the host with probability p and ACK returns with
        # probability q.
        W[U_RTX, z, X_DONE, X_DONE, Y_ACK]  = p * q
        W[U_RTX, z, X_DONE, X_DONE, Y_ANR]  = 1 - p * q

        # wait: silent, x unchanged
        W[U_WAIT, z, X_NOT,  X_NOT,  Y_SIL] = 1.0
        W[U_WAIT, z, X_DONE, X_DONE, Y_SIL] = 1.0

        # CCA-probe: energy-level observation, x unchanged
        for x in range(NX):
            W[U_CCA, z, x, x, Y_ELOW]  = L_C[z, 0]
            W[U_CCA, z, x, x, Y_EMID]  = L_C[z, 1]
            W[U_CCA, z, x, x, Y_EHIGH] = L_C[z, 2]

        # abandon: self-loop + silent (episode terminates before any transition)
        W[U_ABT, z, X_NOT,  X_NOT,  Y_SIL] = 1.0
        W[U_ABT, z, X_DONE, X_DONE, Y_SIL] = 1.0
    return W

W = _build_W()

def _sanity_checks():
    assert np.allclose(Pi.sum(axis=1), 1.0, atol=1e-9)
    for u in range(NU):
        for z in range(NZ):
            for x in range(NX):
                s = W[u, z, x].sum()
                assert np.isclose(s, 1.0, atol=1e-9), \
                    f"W[{U_NAMES[u]}, {Z_NAMES[z]}, {X_NAMES[x]}] sum = {s}"

_sanity_checks()

P_op   = W.sum(axis=-1)   # P(x' | x, u, z')
L_marg = W.sum(axis=3)    # P(y | x, u, z')  (marginalized over x')

# =========================================================================
# Filters
# =========================================================================

def filter_joint(b, u, y):
    """Joint belief update: b'(x', z') ∝ Σ_{x,z} W(x', y | x, u, z') · Π(z, z') · b(x, z)."""
    b_new = np.zeros((NX, NZ))
    for z_prime in range(NZ):
        m = Pi[:, z_prime] @ b.T  # (NX,) — after one-step prediction over z
        b_new[:, z_prime] = m @ W[u, z_prime, :, :, y]
    s = b_new.sum()
    if s > 1e-12:
        b_new /= s
    return b_new

# =========================================================================
# Stationary distribution and initial belief b_0
# =========================================================================

def _stationary_pi():
    vals, vecs = np.linalg.eig(Pi.T)
    idx = np.argmin(np.abs(vals - 1.0))
    v = np.real(vecs[:, idx])
    return v / v.sum()

PI_INF = _stationary_pi()

def b0_fresh():
    b = np.zeros((NX, NZ))
    b[X_NOT, :] = PI_INF
    return b

# =========================================================================
# Diagnostics
# =========================================================================

def print_calibration():
    print(f"\nLiterature-based calibration (v5-lit):")
    print(f"  Zuniga 2007, Srinivasan 2010, Boano 2011, Hithnawi 2016, Zarikoff & Leith 2011\n")
    print(f"  {'Regime':10s} | {'p(z)':>7s} | {'q_ack(z)':>8s} | {'alpha(z)':>8s} | T_z (slots)")
    print(f"  " + "-" * 56)
    for z in range(NZ):
        Tz = 1.0 / (1.0 - Pi[z, z])
        print(f"  {Z_NAMES[z]:10s} | {p_arr[z]:7.3f} | {q_ack_arr[z]:8.3f} | {alpha_arr[z]:8.3f} | {Tz:7.1f}")
    print(f"\n  pi_inf = ({PI_INF[0]:.3f}, {PI_INF[1]:.3f}, {PI_INF[2]:.3f})")
    print(f"\n  Pi =")
    for z in range(NZ):
        print(f"    [{Pi[z,0]:.4f}  {Pi[z,1]:.4f}  {Pi[z,2]:.4f}]")

if __name__ == "__main__":
    print_calibration()
    print("\nNormalization sanity checks passed.")
    print(f"\nW kernel: NU x NZ x NX x NX x NY = {NU} x {NZ} x {NX} x {NX} x {NY}")
