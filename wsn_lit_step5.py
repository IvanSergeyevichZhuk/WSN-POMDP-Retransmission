"""
Step 5 (v5-lit): Monte Carlo comparison of control policies on the
literature-based calibration.

Policies:
  1. PBVI (joint)                 — optimal under our model
  2. IEEE 802.15.4 CSMA/CA        — retry ≤ 7, backoff 1–3 slots after anr
  3. Heuristic-CCA (mode-aware)   — probe → retransmit if E-low, else wait;
                                    re-probe every 5 slots, retry ≤ 7
  4. always-wait, always-abandon  — control baselines

Metrics:
  mean_cost ± SEM
  delivery(obs) — fraction of episodes in which the node observed an ack
  host_rx       — fraction of episodes with x_T = x_1
                  (physically received by host, including unresolved DAL)
  S_bad(rate)   — fraction of episodes with at least one retransmit
                  over an already-delivered packet (harmful retransmission)
"""
import numpy as np
from pathlib import Path

from wsn_lit_filter import (
    NX, NZ, NU, NY,
    X_NOT, X_DONE,
    U_WAIT, U_CCA, U_RTX, U_ABT,
    Y_ACK, Y_ANR, Y_ELOW, Y_EMID, Y_EHIGH, Y_SIL,
    Pi, W, filter_joint, b0_fresh, PI_INF,
)
from wsn_lit_step4 import (
    T_HORIZON, C_TIME, C_CCA, C_RTX, C_BAD, C_ABANDON, C_NONCOM,
)

OUT = Path(__file__).resolve().parent
N_EPISODES = 10000

# -------------------------------------------------------------------------
# Load PBVI policy from step 4
# -------------------------------------------------------------------------
data = np.load(OUT / 'wsn_lit_step4.npz')
BELIEFS = data['beliefs']
PI_OPT = data['pi']
V_OPT = data['V']
BELIEFS_FLAT = BELIEFS.reshape(len(BELIEFS), -1)

def nearest_belief_idx(b):
    b_flat = b.flatten()
    d = np.sum((BELIEFS_FLAT - b_flat) ** 2, axis=1)
    return int(np.argmin(d))

# -------------------------------------------------------------------------
# Policies
# -------------------------------------------------------------------------

def policy_pbvi_joint(state, t):
    b = state['b']
    return int(PI_OPT[t, nearest_belief_idx(b)])

def policy_csma_ca(state, t):
    """IEEE 802.15.4-2015 CSMA/CA: retry ≤ 7, backoff 1–3 slots after anr."""
    if state['retries'] >= 7:
        return U_ABT
    if state['backoff'] > 0:
        return U_WAIT
    return U_RTX

def policy_heuristic_cca(state, t):
    """Mode-aware greedy: probe → retransmit if E-low, else wait;
    re-probe every 5 slots."""
    if state['retries'] >= 7:
        return U_ABT
    if state['backoff'] > 0:
        return U_WAIT
    # Is a fresh probe needed?
    if state['last_probe_result'] is None or (t - state['last_probe_t']) >= 5:
        return U_CCA
    # Use the most recent probe result
    if state['last_probe_result'] == Y_ELOW:
        return U_RTX
    return U_WAIT

def policy_always_wait(state, t):
    return U_WAIT

def policy_always_abandon(state, t):
    return U_ABT

# -------------------------------------------------------------------------
# Episode runner
# -------------------------------------------------------------------------

def run_episode(policy_fn, policy_type, z0, rng):
    b = b0_fresh()
    x_t, z_t = X_NOT, z0

    state = {
        'b': b,
        'retries': 0,
        'backoff': 0,
        'last_probe_result': None,
        'last_probe_t': -10,
    }

    total_cost = 0.0
    s_bad_count = 0
    delivered_obs = False       # node observed an ACK
    host_rx = False             # packet physically at host (x_T = x_1)

    for t in range(T_HORIZON):
        u = policy_fn(state, t)

        # Immediate cost (conditioned on the true x_t)
        active = (x_t == X_NOT)
        if u == U_WAIT:
            if active:
                total_cost += C_TIME
        elif u == U_CCA:
            if active:
                total_cost += C_TIME
            total_cost += C_CCA
        elif u == U_RTX:
            if active:
                total_cost += C_TIME
            total_cost += C_RTX
            if x_t == X_DONE:
                total_cost += C_BAD
                s_bad_count += 1
            state['retries'] += 1
        elif u == U_ABT:
            if active:
                total_cost += C_ABANDON
            break

        # True transition (physics)
        z_next = int(rng.choice(NZ, p=Pi[z_t]))
        joint = W[u, z_next, x_t]
        flat = joint.flatten()
        if flat.sum() < 1e-12:
            break
        idx = rng.choice(NX * NY, p=flat / flat.sum())
        x_next, y = int(idx // NY), int(idx % NY)

        # backoff decrement
        if state['backoff'] > 0:
            state['backoff'] -= 1

        # Policy-specific state updates
        if policy_type == 'joint':
            state['b'] = filter_joint(state['b'], u, y)
        elif policy_type == 'csma':
            if u == U_RTX and y == Y_ANR:
                state['backoff'] = int(rng.integers(1, 4))  # 1–3 slots
        elif policy_type == 'heuristic':
            if u == U_CCA:
                state['last_probe_result'] = y
                state['last_probe_t'] = t
            if u == U_RTX and y == Y_ANR:
                state['backoff'] = int(rng.integers(1, 4))

        x_t, z_t = x_next, z_next
        # Record physical delivery (simulation continues even after host_rx)
        if x_t == X_DONE and not host_rx:
            host_rx = True

        # Node 'knows' about delivery success only via ack
        if y == Y_ACK:
            delivered_obs = True
            break
    else:
        # Horizon exhausted without the node observing an ack
        if x_t == X_NOT:
            total_cost += C_NONCOM

    if x_t == X_DONE:
        host_rx = True

    return {
        'total_cost': total_cost,
        's_bad_count': s_bad_count,
        'delivered_obs': delivered_obs,
        'host_rx': host_rx,
        'retries': state['retries'],
    }

def run_batch(policy_fn, policy_type, n, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        z0 = int(rng.choice(NZ, p=PI_INF))
        out.append(run_episode(policy_fn, policy_type, z0, rng))
    return out

def summarize(results, name):
    costs = np.array([r['total_cost'] for r in results])
    s_bad = np.array([r['s_bad_count'] > 0 for r in results])
    delivered_obs = np.array([r['delivered_obs'] for r in results])
    host_rx = np.array([r['host_rx'] for r in results])
    retries = np.array([r['retries'] for r in results])
    N = len(results)
    return {
        'name': name,
        'mean_cost': float(costs.mean()),
        'sem_cost':  float(costs.std() / np.sqrt(N)),
        'std_cost':  float(costs.std()),
        'delivery_obs': float(delivered_obs.mean()),
        'host_rx':      float(host_rx.mean()),
        's_bad_rate':   float(s_bad.mean()),
        'mean_retries': float(retries.mean()),
    }

if __name__ == "__main__":
    print(f"Step 5 (v5-lit): Monte Carlo, {N_EPISODES} episodes per policy")
    print(f"Horizon T={T_HORIZON}, pi_inf={PI_INF}\n")

    policies = [
        ('PBVI (joint)',        policy_pbvi_joint,       'joint'),
        ('IEEE 802.15.4 CSMA',  policy_csma_ca,          'csma'),
        ('Heuristic-CCA',       policy_heuristic_cca,    'heuristic'),
        ('always-wait',         policy_always_wait,      'static'),
        ('always-abandon',      policy_always_abandon,   'static'),
    ]

    sums = []
    for name, fn, type_ in policies:
        print(f"  Running: {name}...")
        results = run_batch(fn, type_, N_EPISODES, seed=1)
        s = summarize(results, name)
        sums.append(s)
        print(f"    cost={s['mean_cost']:.3f}±{s['sem_cost']:.3f}  "
              f"delivery_obs={s['delivery_obs']:.2%}  "
              f"host_rx={s['host_rx']:.2%}  "
              f"S_bad={s['s_bad_rate']:.2%}  "
              f"retries={s['mean_retries']:.2f}")

    print("\n" + "=" * 110)
    print(f"{'Policy':25s} | {'cost':>14s} | {'deliv(obs)':>10s} | "
          f"{'host_rx':>8s} | {'S_bad':>7s} | {'retries':>7s}")
    print("-" * 110)
    for s in sums:
        print(f"{s['name']:25s} | {s['mean_cost']:8.3f}±{s['sem_cost']:5.3f} | "
              f"{s['delivery_obs']*100:9.2f}% | "
              f"{s['host_rx']*100:7.2f}% | "
              f"{s['s_bad_rate']*100:6.2f}% | "
              f"{s['mean_retries']:7.2f}")
    print("=" * 110)

    joint = next(s for s in sums if 'joint' in s['name'])
    csma  = next(s for s in sums if 'CSMA' in s['name'])
    heur  = next(s for s in sums if 'Heuristic' in s['name'])

    def contrast(ref, name):
        delta = (ref['mean_cost'] - joint['mean_cost']) / ref['mean_cost'] * 100
        sem = np.sqrt(joint['sem_cost']**2 + ref['sem_cost']**2)
        t = (ref['mean_cost'] - joint['mean_cost']) / sem
        return delta, t

    print("\nContrasts against joint:")
    for ref in (csma, heur):
        delta, t = contrast(ref, ref['name'])
        sig = 'significant' if abs(t) > 2 else 'not significant'
        print(f"  Delta(joint vs {ref['name']}): cost {delta:+6.2f}% "
              f"(t = {t:+.2f}, {sig})")

    np.savez(OUT / 'wsn_lit_step5.npz',
             summaries=[(s['name'], s['mean_cost'], s['sem_cost'],
                         s['delivery_obs'], s['host_rx'],
                         s['s_bad_rate'], s['mean_retries']) for s in sums])
    print(f"\nResults saved: {OUT}/wsn_lit_step5.npz")
