"""
Advantage map of the proposed method: grid T_z2 x p(z_1).

For each grid point:
  1. build W and Pi from (p, q_ack, T_z);
  2. compute the PBVI policy (N_BELIEFS = 400, T = 75);
  3. run Monte Carlo (N_EP = 3000) for joint, CSMA/CA, Heuristic-CCA;
  4. save Delta cost and S_bad metrics.

Everything is held fixed except the two swept axes:
  p    = (0.95, p_1, 0.25)
  q_ack = p^(L_ACK / L_TX) = p^0.22   (empirical scaling from
                                        Srinivasan et al., 2010, Section 10)
  T_z  = (150, 100, T_z2)
"""
import time
import numpy as np
from pathlib import Path

# -------------------------------------------------------------------------
# Structural constants
# -------------------------------------------------------------------------
NX, NZ, NU, NY = 2, 3, 4, 6
X_NOT, X_DONE = 0, 1
U_WAIT, U_CCA, U_RTX, U_ABT = 0, 1, 2, 3
Y_ACK, Y_ANR, Y_ELOW, Y_EMID, Y_EHIGH, Y_SIL = 0, 1, 2, 3, 4, 5

# ED-level profiles are fixed (variant A, WiFi + microwave physics)
L_C_FIXED = np.array([
    [0.95, 0.04, 0.01],
    [0.25, 0.65, 0.10],
    [0.45, 0.05, 0.50],
])

# Cost structure v4 (unchanged)
C_TIME, C_CCA_COST, C_RTX, C_BAD, C_ABANDON, C_NONCOM = 0.1, 0.2, 10.0, 50.0, 50.0, 50.0

# Experiment parameters
T_HORIZON = 75
N_BELIEFS = 400
N_EPISODES = 3000

OUT = Path(__file__).resolve().parent
OUT.mkdir(exist_ok=True)

# -------------------------------------------------------------------------
# Matrix builders
# -------------------------------------------------------------------------

def build_Pi(Tz_arr):
    """Build Pi with z_1<->z_2 transitions routed predominantly through z_0.
    Diagonal: 1 - 1/T_z. Off-diagonal mass is distributed so that direct
    z_1<->z_2 transitions are suppressed.
    """
    Pi = np.zeros((NZ, NZ))
    T0, T1, T2 = Tz_arr
    # z_0 -> z_1 : z_2 ratio = 75 : 25
    r0 = 1.0 / T0
    Pi[0, 0] = 1 - r0
    Pi[0, 1] = 0.75 * r0
    Pi[0, 2] = 0.25 * r0
    # z_1 -> z_0 : z_2 ratio = 98 : 2
    r1 = 1.0 / T1
    Pi[1, 1] = 1 - r1
    Pi[1, 0] = 0.98 * r1
    Pi[1, 2] = 0.02 * r1
    # z_2 -> z_0 : z_1 ratio = 99 : 1
    r2 = 1.0 / T2
    Pi[2, 2] = 1 - r2
    Pi[2, 0] = 0.99 * r2
    Pi[2, 1] = 0.01 * r2
    return Pi

def build_W(p_arr, q_ack_arr, L_C=L_C_FIXED):
    W = np.zeros((NU, NZ, NX, NX, NY))
    for z in range(NZ):
        p, q = p_arr[z], q_ack_arr[z]
        # retransmit from x_0
        W[U_RTX, z, X_NOT,  X_NOT,  Y_ANR] = 1 - p
        W[U_RTX, z, X_NOT,  X_DONE, Y_ACK] = p * q
        W[U_RTX, z, X_NOT,  X_DONE, Y_ANR] = p * (1 - q)
        # retransmit from x_1 (hardware ACK on duplicate per IEEE 802.15.4)
        W[U_RTX, z, X_DONE, X_DONE, Y_ACK] = p * q
        W[U_RTX, z, X_DONE, X_DONE, Y_ANR] = 1 - p * q
        # wait, abandon, CCA
        for x in range(NX):
            W[U_WAIT, z, x, x, Y_SIL] = 1.0
            W[U_ABT,  z, x, x, Y_SIL] = 1.0
            W[U_CCA, z, x, x, Y_ELOW]  = L_C[z, 0]
            W[U_CCA, z, x, x, Y_EMID]  = L_C[z, 1]
            W[U_CCA, z, x, x, Y_EHIGH] = L_C[z, 2]
    return W

def stationary(Pi):
    vals, vecs = np.linalg.eig(Pi.T)
    i = np.argmin(np.abs(vals - 1.0))
    v = np.real(vecs[:, i])
    return v / v.sum()

# -------------------------------------------------------------------------
# Belief filter
# -------------------------------------------------------------------------

def filter_joint(b, u, y, W, Pi):
    b_new = np.zeros((NX, NZ))
    for z_prime in range(NZ):
        m = Pi[:, z_prime] @ b.T
        b_new[:, z_prime] = m @ W[u, z_prime, :, :, y]
    s = b_new.sum()
    if s > 1e-12:
        b_new /= s
    return b_new

def b0_fresh(pi_inf):
    b = np.zeros((NX, NZ))
    b[X_NOT, :] = pi_inf
    return b

# -------------------------------------------------------------------------
# Cost functions
# -------------------------------------------------------------------------

def immediate_cost(b, u):
    a = float(b[X_NOT].sum())
    d = float(b[X_DONE].sum())
    if u == U_WAIT: return C_TIME * a
    if u == U_CCA:  return C_TIME * a + C_CCA_COST
    if u == U_RTX:  return C_TIME * a + C_RTX + C_BAD * d
    if u == U_ABT:  return C_ABANDON * a
    return 0.0

def terminal_cost(b):
    return C_NONCOM * float(b[X_NOT].sum())

# -------------------------------------------------------------------------
# PBVI
# -------------------------------------------------------------------------

def sample_beliefs(n_points, W, Pi, pi_inf, seed=42):
    rng = np.random.default_rng(seed)
    beliefs = [np.ones((NX, NZ)) / (NX * NZ), b0_fresh(pi_inf)]
    for x in range(NX):
        for z in range(NZ):
            b = np.zeros((NX, NZ)); b[x, z] = 1.0
            beliefs.append(b)
    while len(beliefs) < n_points:
        x0 = int(rng.choice(NX, p=[0.7, 0.3]))
        z0 = int(rng.choice(NZ, p=pi_inf))
        b = (np.ones((NX, NZ)) / (NX * NZ) if rng.integers(2) else b0_fresh(pi_inf)).copy()
        x_t, z_t = x0, z0
        for _ in range(T_HORIZON):
            u = int(rng.choice([U_WAIT, U_CCA, U_RTX], p=[0.3, 0.3, 0.4]))
            z_next = int(rng.choice(NZ, p=Pi[z_t]))
            flat = W[u, z_next, x_t].flatten()
            if flat.sum() < 1e-12: break
            idx = rng.choice(NX * NY, p=flat / flat.sum())
            x_next, y = int(idx // NY), int(idx % NY)
            b = filter_joint(b, u, y, W, Pi)
            beliefs.append(b.copy())
            x_t, z_t = x_next, z_next
            if len(beliefs) >= n_points or x_t == X_DONE: break
    return np.array(beliefs[:n_points])

def pbvi_backward(W, Pi, pi_inf, seed=42):
    beliefs = sample_beliefs(N_BELIEFS, W, Pi, pi_inf, seed=seed)
    N = len(beliefs)
    beliefs_flat = beliefs.reshape(N, -1)

    # Precompute transitions
    P_y = np.zeros((N, NU, NY))
    next_idx = np.zeros((N, NU, NY), dtype=np.int32)
    is_term = np.zeros((N, NU, NY), dtype=bool)
    for i in range(N):
        b = beliefs[i]
        for u in range(NU):
            if u == U_ABT: continue
            for y in range(NY):
                py = 0.0
                for x_prev in range(NX):
                    for z_prev in range(NZ):
                        bxz = b[x_prev, z_prev]
                        if bxz < 1e-15: continue
                        for z_next in range(NZ):
                            pizz = Pi[z_prev, z_next]
                            if pizz < 1e-15: continue
                            py += bxz * pizz * W[u, z_next, x_prev, :, y].sum()
                P_y[i, u, y] = py
                if py > 1e-12:
                    b_next = filter_joint(b, u, y, W, Pi)
                    d = np.sum((beliefs_flat - b_next.flatten()) ** 2, axis=1)
                    next_idx[i, u, y] = int(np.argmin(d))
                else:
                    next_idx[i, u, y] = i
                is_term[i, u, y] = (u == U_RTX and y == Y_ACK)

    # Backward induction
    V = np.zeros((T_HORIZON + 1, N))
    pi_pol = np.zeros((T_HORIZON, N), dtype=np.int8)
    for i in range(N):
        V[T_HORIZON, i] = terminal_cost(beliefs[i])
    for t in range(T_HORIZON - 1, -1, -1):
        for i in range(N):
            b = beliefs[i]
            best_q, best_u = np.inf, U_WAIT
            for u in range(NU):
                r = immediate_cost(b, u)
                if u == U_ABT:
                    q = r
                else:
                    fut = 0.0
                    for y in range(NY):
                        py = P_y[i, u, y]
                        if py < 1e-12: continue
                        if not is_term[i, u, y]:
                            fut += py * V[t + 1, next_idx[i, u, y]]
                    q = r + fut
                if q < best_q:
                    best_q, best_u = q, u
            V[t, i] = best_q
            pi_pol[t, i] = best_u
    return beliefs, V, pi_pol

# -------------------------------------------------------------------------
# Monte Carlo
# -------------------------------------------------------------------------

def nearest_idx(b, beliefs_flat):
    return int(np.argmin(np.sum((beliefs_flat - b.flatten()) ** 2, axis=1)))

def run_episode(policy_type, W, Pi, pi_inf, beliefs_flat, PI_OPT, z0, rng):
    b = b0_fresh(pi_inf)
    x_t, z_t = X_NOT, z0
    state = {'retries': 0, 'backoff': 0, 'last_probe_y': None, 'last_probe_t': -10}
    total = 0.0
    s_bad = 0
    host_rx = False
    delivered_obs = False

    for t in range(T_HORIZON):
        # action
        if policy_type == 'joint':
            u = int(PI_OPT[t, nearest_idx(b, beliefs_flat)])
        elif policy_type == 'csma':
            if state['retries'] >= 7:
                u = U_ABT
            elif state['backoff'] > 0:
                u = U_WAIT
            else:
                u = U_RTX
        elif policy_type == 'heuristic':
            if state['retries'] >= 7:
                u = U_ABT
            elif state['backoff'] > 0:
                u = U_WAIT
            elif state['last_probe_y'] is None or (t - state['last_probe_t']) >= 5:
                u = U_CCA
            elif state['last_probe_y'] == Y_ELOW:
                u = U_RTX
            else:
                u = U_WAIT

        # cost
        active = (x_t == X_NOT)
        if u == U_WAIT:
            if active: total += C_TIME
        elif u == U_CCA:
            if active: total += C_TIME
            total += C_CCA_COST
        elif u == U_RTX:
            if active: total += C_TIME
            total += C_RTX
            if x_t == X_DONE:
                total += C_BAD; s_bad += 1
            state['retries'] += 1
        elif u == U_ABT:
            if active: total += C_ABANDON
            break

        # transition
        z_next = int(rng.choice(NZ, p=Pi[z_t]))
        flat = W[u, z_next, x_t].flatten()
        if flat.sum() < 1e-12: break
        idx = rng.choice(NX * NY, p=flat / flat.sum())
        x_next, y = int(idx // NY), int(idx % NY)

        if state['backoff'] > 0: state['backoff'] -= 1

        if policy_type == 'joint':
            b = filter_joint(b, u, y, W, Pi)
        elif policy_type in ('csma', 'heuristic'):
            if u == U_RTX and y == Y_ANR:
                state['backoff'] = int(rng.integers(1, 4))
            if policy_type == 'heuristic' and u == U_CCA:
                state['last_probe_y'] = y; state['last_probe_t'] = t

        x_t, z_t = x_next, z_next
        if x_t == X_DONE: host_rx = True
        if y == Y_ACK:
            delivered_obs = True
            break
    else:
        if x_t == X_NOT:
            total += C_NONCOM

    return total, s_bad > 0, delivered_obs, host_rx or (x_t == X_DONE)

def run_mc(W, Pi, pi_inf, beliefs_flat, PI_OPT, n_ep, seed=1):
    rng = np.random.default_rng(seed)
    out = {'joint': [], 'csma': [], 'heuristic': []}
    for ep in range(n_ep):
        z0 = int(rng.choice(NZ, p=pi_inf))
        for pt in out:
            # independent per-policy RNG state, same z0 across policies
            sub_rng = np.random.default_rng(seed * 1000 + ep * 10 + hash(pt) % 7)
            c, sb, dob, hrx = run_episode(pt, W, Pi, pi_inf, beliefs_flat, PI_OPT, z0, sub_rng)
            out[pt].append((c, sb, dob, hrx))
    stats = {}
    for pt, rows in out.items():
        arr = np.array(rows)
        stats[pt] = {
            'mean':  arr[:, 0].mean(),
            'sem':   arr[:, 0].std() / np.sqrt(len(rows)),
            's_bad': arr[:, 1].mean(),
            'd_obs': arr[:, 2].mean(),
            'host':  arr[:, 3].mean(),
        }
    return stats

# -------------------------------------------------------------------------
# Grid
# -------------------------------------------------------------------------

Tz2_values = [50, 100, 200, 500, 1000]        # slots
p1_values  = [0.30, 0.45, 0.60, 0.75]          # PRR of moderate regime

def one_grid_point(Tz2, p1, verbose=False):
    p_arr = np.array([0.95, p1, 0.25])
    # ARR > PRR: q_ack = p^(L_ACK/L_TX) = p^(11/50) ≈ p^0.22
    q_ack_arr = p_arr ** (11.0 / 50.0)
    Tz_arr = (150, 100, Tz2)  # T_z_0 = 150 (v2, 2026-10-16)

    Pi = build_Pi(Tz_arr)
    W = build_W(p_arr, q_ack_arr)
    pi_inf = stationary(Pi)

    beliefs, V, PI_OPT = pbvi_backward(W, Pi, pi_inf, seed=42)
    beliefs_flat = beliefs.reshape(len(beliefs), -1)

    stats = run_mc(W, Pi, pi_inf, beliefs_flat, PI_OPT, N_EPISODES, seed=1)
    if verbose:
        print(f"  Tz2={Tz2}, p1={p1}: joint={stats['joint']['mean']:.2f}  "
              f"csma={stats['csma']['mean']:.2f}  heur={stats['heuristic']['mean']:.2f}")
    return stats, pi_inf

if __name__ == "__main__":
    print(f"Grid {len(Tz2_values)} x {len(p1_values)} = "
          f"{len(Tz2_values)*len(p1_values)} points")
    print(f"T_z2 in {Tz2_values}, p(z_1) in {p1_values}")
    print(f"N_BELIEFS={N_BELIEFS}, N_EP={N_EPISODES}, T={T_HORIZON}\n")

    grid = {}
    t_start = time.time()
    for i, Tz2 in enumerate(Tz2_values):
        for j, p1 in enumerate(p1_values):
            t0 = time.time()
            stats, pi_inf = one_grid_point(Tz2, p1)
            dt = time.time() - t0
            grid[(Tz2, p1)] = {
                'stats': stats,
                'pi_inf': pi_inf.tolist(),
                'dt': dt,
            }
            print(f"  [{i*len(p1_values)+j+1:2d}/{len(Tz2_values)*len(p1_values)}] "
                  f"Tz2={Tz2:4d} p1={p1:.2f}  "
                  f"joint={stats['joint']['mean']:6.2f}  "
                  f"csma={stats['csma']['mean']:6.2f}  "
                  f"heur={stats['heuristic']['mean']:6.2f}  "
                  f"pi_inf=({pi_inf[0]:.2f},{pi_inf[1]:.2f},{pi_inf[2]:.2f})  "
                  f"{dt:.1f}s")

    print(f"\nTotal {time.time() - t_start:.1f}s")

    # Save
    import pickle
    with open(OUT / 'wsn_lit_grid.pkl', 'wb') as f:
        pickle.dump({'grid': grid, 'Tz2': Tz2_values, 'p1': p1_values}, f)
    print(f"Saved: {OUT}/wsn_lit_grid.pkl")
