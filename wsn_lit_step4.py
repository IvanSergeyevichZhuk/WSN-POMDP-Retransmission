"""
Step 4 (v5-lit): PBVI policy on the literature-based calibration.

Horizon T = 75, N_BELIEFS = 500. Costs are inherited from v4 unchanged.
"""
import numpy as np
from pathlib import Path

from wsn_lit_filter import (
    NX, NZ, NU, NY,
    X_NAMES, Z_NAMES, U_NAMES, Y_NAMES,
    X_NOT, X_DONE,
    U_WAIT, U_CCA, U_RTX, U_ABT,
    Y_ACK, Y_ANR, Y_ELOW, Y_EMID, Y_EHIGH, Y_SIL,
    Pi, W, filter_joint, b0_fresh, PI_INF,
)

OUT = Path(__file__).resolve().parent
OUT.mkdir(exist_ok=True)

# -------------------------------------------------------------------------
# Parameters (costs inherited from v4 unchanged)
# -------------------------------------------------------------------------

T_HORIZON = 75          # 1.5 s at Delta t = 20 ms
N_BELIEFS = 500

C_TIME     = 0.1
C_CCA      = 0.2
C_RTX      = 10.0
C_BAD      = 50.0
C_ABANDON  = 50.0
C_NONCOM   = 50.0

# -------------------------------------------------------------------------
# Immediate expected cost under a belief vector
# -------------------------------------------------------------------------

def active_mass(b):
    return float(b[X_NOT].sum())

def done_mass(b):
    return float(b[X_DONE].sum())

def immediate_cost(b, u):
    a = active_mass(b)
    d = done_mass(b)
    if u == U_WAIT:
        return C_TIME * a
    if u == U_CCA:
        return C_TIME * a + C_CCA
    if u == U_RTX:
        return C_TIME * a + C_RTX + C_BAD * d
    if u == U_ABT:
        return C_ABANDON * a
    return 0.0

def terminal_cost(b):
    return C_NONCOM * active_mass(b)

# -------------------------------------------------------------------------
# Belief sampling
# -------------------------------------------------------------------------

def b0_uniform():
    return np.ones((NX, NZ)) / (NX * NZ)

def sample_beliefs(n_points, seed=42):
    rng = np.random.default_rng(seed)
    beliefs = [b0_uniform(), b0_fresh()]
    for x in range(NX):
        for z in range(NZ):
            b = np.zeros((NX, NZ))
            b[x, z] = 1.0
            beliefs.append(b)

    while len(beliefs) < n_points:
        x0 = int(rng.choice(NX, p=[0.7, 0.3]))
        z0 = int(rng.choice(NZ, p=PI_INF))
        b = (b0_uniform() if rng.integers(2) else b0_fresh()).copy()
        x_t, z_t = x0, z0
        for _ in range(T_HORIZON):
            u = int(rng.choice([U_WAIT, U_CCA, U_RTX], p=[0.3, 0.3, 0.4]))
            z_next = int(rng.choice(NZ, p=Pi[z_t]))
            joint = W[u, z_next, x_t]
            flat = joint.flatten()
            if flat.sum() < 1e-12:
                break
            idx = rng.choice(NX * NY, p=flat / flat.sum())
            x_next, y = int(idx // NY), int(idx % NY)
            b = filter_joint(b, u, y)
            beliefs.append(b.copy())
            x_t, z_t = x_next, z_next
            if len(beliefs) >= n_points or x_t == X_DONE:
                break
    return np.array(beliefs[:n_points])

# -------------------------------------------------------------------------
# Precompute transition tables
# -------------------------------------------------------------------------

def precompute_transitions(beliefs):
    N = len(beliefs)
    beliefs_flat = beliefs.reshape(N, -1)
    P_y = np.zeros((N, NU, NY))
    next_idx = np.zeros((N, NU, NY), dtype=np.int32)
    is_term = np.zeros((N, NU, NY), dtype=bool)

    for i in range(N):
        b = beliefs[i]
        for u in range(NU):
            if u == U_ABT:
                continue
            for y in range(NY):
                py = 0.0
                for x_prev in range(NX):
                    for z_prev in range(NZ):
                        bxz = b[x_prev, z_prev]
                        if bxz < 1e-15:
                            continue
                        for z_next in range(NZ):
                            pizz = Pi[z_prev, z_next]
                            if pizz < 1e-15:
                                continue
                            py += bxz * pizz * W[u, z_next, x_prev, :, y].sum()
                P_y[i, u, y] = py
                if py > 1e-12:
                    b_next = filter_joint(b, u, y)
                    b_next_flat = b_next.flatten()
                    d = np.sum((beliefs_flat - b_next_flat) ** 2, axis=1)
                    next_idx[i, u, y] = int(np.argmin(d))
                else:
                    next_idx[i, u, y] = i
                is_term[i, u, y] = (u == U_RTX and y == Y_ACK)

    return P_y, next_idx, is_term

def backward_pass(beliefs, P_y, next_idx, is_term):
    N = len(beliefs)
    V = np.zeros((T_HORIZON + 1, N))
    pi = np.zeros((T_HORIZON, N), dtype=np.int8)
    for i in range(N):
        V[T_HORIZON, i] = terminal_cost(beliefs[i])

    for t in range(T_HORIZON - 1, -1, -1):
        for i in range(N):
            b = beliefs[i]
            best_q = np.inf
            best_u = U_WAIT
            for u in range(NU):
                r = immediate_cost(b, u)
                if u == U_ABT:
                    q = r
                else:
                    future = 0.0
                    for y in range(NY):
                        py = P_y[i, u, y]
                        if py < 1e-12:
                            continue
                        if is_term[i, u, y]:
                            future += 0.0
                        else:
                            future += py * V[t + 1, next_idx[i, u, y]]
                    q = r + future
                if q < best_q:
                    best_q = q
                    best_u = u
            V[t, i] = best_q
            pi[t, i] = best_u
    return V, pi


if __name__ == "__main__":
    print(f"Step 4 (v5-lit): PBVI, T={T_HORIZON}, N_BELIEFS={N_BELIEFS}")
    print(f"Costs: C_time={C_TIME}, C_CCA={C_CCA}, C_RTX={C_RTX}, "
          f"C_bad={C_BAD}, C_abandon={C_ABANDON}, C_noncom={C_NONCOM}\n")

    print("1. Sampling belief points...")
    beliefs = sample_beliefs(N_BELIEFS)
    print(f"   collected: {len(beliefs)}")

    print("\n2. Precomputing transitions...")
    P_y, next_idx, is_term = precompute_transitions(beliefs)
    print("   done")

    print(f"\n3. Backward induction (T={T_HORIZON})...")
    V, pi = backward_pass(beliefs, P_y, next_idx, is_term)

    b0 = b0_fresh()
    b0_flat = b0.flatten()
    beliefs_flat = beliefs.reshape(len(beliefs), -1)
    k0 = int(np.argmin(np.sum((beliefs_flat - b0_flat) ** 2, axis=1)))
    print(f"\n   V*(b_0) = {V[0, k0]:.3f}")
    print(f"   pi*(b_0) = {U_NAMES[pi[0, k0]]}")

    print("\n   Distribution of optimal actions across belief points:")
    for t in [0, 10, 30, 60, 74]:
        counts = np.bincount(pi[t], minlength=NU)
        parts = ", ".join(f"{U_NAMES[u]}:{counts[u]/len(beliefs):.1%}" for u in range(NU))
        print(f"     t={t:2d}: {parts}")

    np.savez(OUT / 'wsn_lit_step4.npz',
             beliefs=beliefs, V=V, pi=pi,
             P_y=P_y, next_idx=next_idx, is_term=is_term)
    print(f"\n   Saved: {OUT}/wsn_lit_step4.npz")
