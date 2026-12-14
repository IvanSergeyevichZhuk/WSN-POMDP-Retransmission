"""
wsn_rev.py -- computations for the revised manuscript (December 2026).

Contents
  * Model builders (Pi from sojourn times, W kernel from p(z), q_ack(z), L_C),
    with switches for the ablated design models:
      - ideal_ack : the node assumes ACK is never lost (prior-art POMDP-ARQ model)
      - static    : the node assumes the channel regime never switches (Pi = I)
      - c_bad     : penalty for harmful retransmission used at design time
  * alpha-vector PBVI for the finite-horizon cost-minimisation POMDP
    (upper bound on the optimal cost: every alpha-vector is the cost of a
    conditional plan), fast informed bound (FIB, lower bound),
    MDP / QMDP values.
  * Controllers: alpha-policy with one-step lookahead, QMDP, nearest-neighbour
    lookup table, IEEE 802.15.4 CSMA/CA, Heuristic-CCA, always-wait/abandon.
  * Monte Carlo with common random numbers: the channel-regime path and the
    outcome uniforms of episode i are identical for every controller, so that
    differences between controllers are estimated by paired statistics.

Episode semantics are identical to wsn_lit_step5.py of the original submission:
cost is charged on the true state, the episode ends on the first `ack`
observation or on abandonment, and C_noncom is charged at the horizon if the
packet has not been delivered.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field

# -------------------------------------------------------------------------
# Indices
# -------------------------------------------------------------------------
NX, NZ, NU, NY = 2, 3, 4, 6
X_NOT, X_DONE = 0, 1
U_WAIT, U_CCA, U_RTX, U_ABT = 0, 1, 2, 3
Y_ACK, Y_ANR, Y_ELOW, Y_EMID, Y_EHIGH, Y_SIL = 0, 1, 2, 3, 4, 5
NS = NX * NZ                      # flattened state s = x * NZ + z
U_NAMES = ['wait', 'CCA', 'RTX', 'abandon']
OBS = {U_WAIT: (Y_SIL,), U_CCA: (Y_ELOW, Y_EMID, Y_EHIGH), U_RTX: (Y_ACK, Y_ANR)}
LIVE_U = (U_WAIT, U_CCA, U_RTX)

L_C_REF = np.array([[0.95, 0.04, 0.01],
                    [0.25, 0.65, 0.10],
                    [0.45, 0.05, 0.50]])
P_REF = np.array([0.95, 0.60, 0.25])
TZ_REF = (150.0, 100.0, 100.0)
ACK_EXP = 11.0 / 50.0             # L_ACK / L_TX, Eq. (21)


# -------------------------------------------------------------------------
# Builders
# -------------------------------------------------------------------------
def build_Pi(Tz):
    """Regime matrix with z1<->z2 transitions routed through z0 (Eq. 23-25)."""
    T0, T1, T2 = Tz
    Pi = np.zeros((NZ, NZ))
    r0, r1, r2 = 1.0 / T0, 1.0 / T1, 1.0 / T2
    Pi[0] = [1 - r0, 0.75 * r0, 0.25 * r0]
    Pi[1] = [0.98 * r1, 1 - r1, 0.02 * r1]
    Pi[2] = [0.99 * r2, 0.01 * r2, 1 - r2]
    return Pi


def stationary(Pi):
    vals, vecs = np.linalg.eig(Pi.T)
    v = np.real(vecs[:, np.argmin(np.abs(vals - 1.0))])
    return v / v.sum()


def build_W(p, q, L_C=L_C_REF, ideal_ack=False):
    """W[u, z', x, x', y] (Eqs. 1-4, 13-14). ideal_ack: q := 1 (ACK never lost)."""
    q = np.ones(NZ) if ideal_ack else np.asarray(q, float)
    W = np.zeros((NU, NZ, NX, NX, NY))
    for z in range(NZ):
        pz, qz = p[z], q[z]
        W[U_RTX, z, X_NOT, X_NOT, Y_ANR] = 1 - pz
        W[U_RTX, z, X_NOT, X_DONE, Y_ACK] = pz * qz
        W[U_RTX, z, X_NOT, X_DONE, Y_ANR] = pz * (1 - qz)
        W[U_RTX, z, X_DONE, X_DONE, Y_ACK] = pz * qz          # hardware ACK on duplicate
        W[U_RTX, z, X_DONE, X_DONE, Y_ANR] = 1 - pz * qz
        for x in range(NX):
            W[U_WAIT, z, x, x, Y_SIL] = 1.0
            W[U_ABT, z, x, x, Y_SIL] = 1.0
            W[U_CCA, z, x, x, Y_ELOW] = L_C[z, 0]
            W[U_CCA, z, x, x, Y_EMID] = L_C[z, 1]
            W[U_CCA, z, x, x, Y_EHIGH] = L_C[z, 2]
    assert np.allclose(W.sum(axis=(3, 4)), 1.0)
    return W


@dataclass
class Costs:
    time: float = 0.1
    cca: float = 0.2
    rtx: float = 10.0
    bad: float = 50.0
    abandon: float = 50.0
    noncom: float = 50.0


@dataclass
class Model:
    """A POMDP instance (true environment or a controller's design model)."""
    Pi: np.ndarray
    W: np.ndarray
    costs: Costs
    T: int = 75
    b0: np.ndarray = None          # flattened (NS,)
    M: dict = field(default_factory=dict)    # (u, y) -> NS x NS
    c: dict = field(default_factory=dict)    # u -> (NS,)
    g: np.ndarray = None

    def __post_init__(self):
        if self.b0 is None:
            b = np.zeros((NX, NZ)); b[X_NOT] = stationary(self.Pi)
            self.b0 = b.ravel()
        for u in LIVE_U:
            for y in OBS[u]:
                M = np.zeros((NS, NS))
                for x in range(NX):
                    for z in range(NZ):
                        for x2 in range(NX):
                            for z2 in range(NZ):
                                M[x * NZ + z, x2 * NZ + z2] = self.Pi[z, z2] * self.W[u, z2, x, x2, y]
                self.M[(u, y)] = M
        k = self.costs
        act = np.repeat([1.0, 0.0], NZ)           # 1[x = x0]
        done = 1.0 - act
        self.c[U_WAIT] = k.time * act
        self.c[U_CCA] = k.time * act + k.cca
        self.c[U_RTX] = k.time * act + k.rtx + k.bad * done
        self.c[U_ABT] = k.abandon * act
        self.g = k.noncom * act

    # Bayesian filter, Eqs. (15)-(19); returns (posterior, P(y | b, u))
    def update(self, b, u, y):
        if (u, y) not in self.M:
            return b, 0.0
        v = b @ self.M[(u, y)]
        s = v.sum()
        return (v / s, s) if s > 1e-14 else (b, 0.0)


def make_model(p=P_REF, Tz=TZ_REF, L_C=L_C_REF, costs=None, T=75,
               ideal_ack=False, static=False, q=None, b0_Pi=None):
    """Reference-style model. q defaults to Eq. (21): q = p ** (11/50).
    static=True replaces Pi by the identity (quasi-static channel assumption),
    keeping the stationary prior of the true Pi as initial belief."""
    p = np.asarray(p, float)
    q = p ** ACK_EXP if q is None else np.asarray(q, float)
    Pi_true = build_Pi(Tz)
    Pi = np.eye(NZ) if static else Pi_true
    b = np.zeros((NX, NZ)); b[X_NOT] = stationary(Pi_true if b0_Pi is None else b0_Pi)
    return Model(Pi=Pi, W=build_W(p, q, L_C, ideal_ack=ideal_ack),
                 costs=costs or Costs(), T=T, b0=b.ravel())


# -------------------------------------------------------------------------
# Belief sampling (reachable set)
# -------------------------------------------------------------------------
def sample_beliefs(model: Model, n, seed=0, controller=None, eps=0.3):
    """Reachable beliefs: random actions, or an existing controller with
    epsilon-random exploration. Trajectories simulated in `model` itself."""
    rng = np.random.default_rng(seed)
    pts = [model.b0.copy()]
    for s in range(NS):
        e = np.zeros(NS); e[s] = 1.0; pts.append(e)
    pts.append(np.full(NS, 1.0 / NS))
    flatW = {u: model.W[u].reshape(NZ, NX, NX * NY) for u in LIVE_U}
    while len(pts) < n:
        b = model.b0.copy()
        x = X_NOT
        z = rng.choice(NZ, p=model.b0.reshape(NX, NZ)[X_NOT] / model.b0.sum())
        if controller is not None:
            controller.reset(rng)
        for t in range(model.T):
            if controller is not None and rng.random() > eps:
                u = controller.act(t)
                if u == U_ABT:
                    break
            else:
                u = int(rng.choice(LIVE_U, p=[0.3, 0.3, 0.4]))
            z = rng.choice(NZ, p=model.Pi[z])
            pr = flatW[u][z, x]
            k = rng.choice(NX * NY, p=pr / pr.sum())
            x, y = divmod(k, NY)
            b, _ = model.update(b, u, y)
            if controller is not None:
                controller.observe(u, y)
            pts.append(b.copy())
            if y == Y_ACK or len(pts) >= n:
                break
    P = np.unique(np.round(np.array(pts[:n]), 12), axis=0)
    return P


# -------------------------------------------------------------------------
# alpha-vector PBVI (finite horizon, minimisation)
# -------------------------------------------------------------------------
@dataclass
class AlphaSolution:
    model: Model
    Gamma: list          # Gamma[t]: (k_t, NS), t = 0..T
    act: list            # act[t]: (k_t,) action tag of each alpha
    proj: list           # proj[t][(u, y)]: (k_{t+1}, NS) projected vectors M Gamma[t+1]
    beliefs: np.ndarray

    def value(self, b, t=0):
        return float(np.min(self.Gamma[t] @ b))

    def q_values(self, b, t):
        """One-step lookahead Q(b, u) using Gamma[t+1] (exact for any b)."""
        m = self.model
        q = np.empty(NU)
        for u in LIVE_U:
            v = b @ m.c[u]
            for y in OBS[u]:
                if (u, y) == (U_RTX, Y_ACK):
                    continue                               # episode ends on ack
                v += np.min(self.proj[t][(u, y)] @ b)
            q[u] = v
        q[U_ABT] = b @ m.c[U_ABT]
        return q


def solve_pbvi(model: Model, beliefs: np.ndarray) -> AlphaSolution:
    T = model.T
    B = beliefs
    Gamma = [None] * (T + 1)
    act = [None] * (T + 1)
    proj = [None] * T
    Gamma[T] = model.g[None, :].copy()
    act[T] = np.array([-1])
    for t in range(T - 1, -1, -1):
        G1 = Gamma[t + 1]
        P = {}
        for u in LIVE_U:
            for y in OBS[u]:
                if (u, y) == (U_RTX, Y_ACK):
                    P[(u, y)] = np.zeros((1, NS))
                else:
                    P[(u, y)] = G1 @ model.M[(u, y)].T       # rows: M alpha'
        proj[t] = P
        cand_a = np.empty((len(B), NU, NS))
        for u in LIVE_U:
            a = np.broadcast_to(model.c[u], (len(B), NS)).copy()
            for y in OBS[u]:
                Py = P[(u, y)]
                idx = np.argmin(B @ Py.T, axis=1)
                a += Py[idx]
            cand_a[:, u] = a
        cand_a[:, U_ABT] = model.c[U_ABT]
        vals = np.einsum('ns,nus->nu', B, cand_a)
        best = np.argmin(vals, axis=1)
        A = cand_a[np.arange(len(B)), best]
        Au, inv = np.unique(np.round(A, 10), axis=0, return_index=True)
        Gamma[t] = A[inv]
        act[t] = best[inv]
    return AlphaSolution(model, Gamma, act, proj, B)


def fib_bound(model: Model):
    """Fast informed bound (lower bound on optimal cost). Returns list of
    per-action vectors A[t]: (NU, NS); V_lo(b, t) = min_u <b, A[t][u]>."""
    T = model.T
    A = [None] * (T + 1)
    A[T] = model.g[None, :].copy()
    for t in range(T - 1, -1, -1):
        cur = np.empty((NU, NS))
        for u in LIVE_U:
            a = model.c[u].copy()
            for y in OBS[u]:
                if (u, y) == (U_RTX, Y_ACK):
                    continue
                Mv = model.M[(u, y)] @ A[t + 1].T            # (NS, n_vec)
                a += Mv.min(axis=1)
            cur[u] = a
        cur[U_ABT] = model.c[U_ABT]
        A[t] = cur
    return A


def mdp_values(model: Model):
    """Fully observable MDP over s = (x, z): Q[t]: (NS, NU)."""
    T = model.T
    V = model.g.copy()
    Q = [None] * T
    for t in range(T - 1, -1, -1):
        q = np.empty((NS, NU))
        for u in LIVE_U:
            v = model.c[u].copy()
            for y in OBS[u]:
                if (u, y) == (U_RTX, Y_ACK):
                    continue
                v += model.M[(u, y)] @ V
            q[:, u] = v
        q[:, U_ABT] = model.c[U_ABT]
        Q[t] = q
        V = q.min(axis=1)
    return Q, V


def _sawtooth(Q, P, L, corner_idx, chunk=1500):
    """Lower bound at query beliefs Q from point lower bounds L at points P.
    The optimal cost-to-go is concave in b (minimum of linear functions), so
    V(q) >= sum_s q(s) L(e_s) + lam * (L_i - sum_s P_i(s) L(e_s)) with
    lam = min_{s: P_i(s) > 0} q(s) / P_i(s)  (HSVI sawtooth, mirrored)."""
    Lc = L[corner_idx]
    cq = Q @ Lc
    diff = L - P @ Lc
    keep = diff > 1e-12
    if not np.any(keep):
        return cq
    Pk, dk = P[keep], diff[keep]
    inv = np.where(Pk > 0, 1.0 / np.where(Pk > 0, Pk, 1.0), np.inf)   # (n, NS)
    best = np.zeros(len(Q))
    for a in range(0, len(Q), chunk):
        q = Q[a:a + chunk]
        with np.errstate(invalid='ignore'):
            r = q[:, None, :] * inv[None, :, :]                          # (k, n, NS)
        r[np.isnan(r)] = np.inf          # 0 * inf: component outside supp(P_i), ignore
        lam = np.min(r, axis=2)                                          # (k, n)
        lam = np.where(np.isfinite(lam), lam, 0.0)
        best[a:a + chunk] = np.max(lam * dk[None, :], axis=1)
    return cq + np.maximum(best, 0.0)


def sawtooth_lower(model: Model, points: np.ndarray):
    """Point-based lower bound on the optimal cost with sawtooth interpolation.
    Returns lower bound at b0 for t = 0 and the per-point bounds L[t]."""
    T = model.T
    corners = np.eye(NS)
    P = np.vstack([corners, points, model.b0[None, :]])
    P = np.unique(np.round(P, 12), axis=0)
    corner_idx = np.array([int(np.where((np.abs(P - e) < 1e-12).all(axis=1))[0][0]) for e in corners])
    N = len(P)
    # successor beliefs and probabilities for every (point, u, y) except (RTX, ack)
    branches = [(u, y) for u in LIVE_U for y in OBS[u] if (u, y) != (U_RTX, Y_ACK)]
    succ, prob = [], []
    for (u, y) in branches:
        V = P @ model.M[(u, y)]
        s = V.sum(axis=1)
        prob.append(s)
        succ.append(np.where(s[:, None] > 1e-14, V / np.maximum(s, 1e-300)[:, None], P))
    L = [None] * (T + 1)
    L[T] = P @ model.g
    cost = {u: P @ model.c[u] for u in range(NU)}
    for t in range(T - 1, -1, -1):
        Q = {u: cost[u].copy() for u in LIVE_U}
        for k, (u, y) in enumerate(branches):
            Q[u] += prob[k] * _sawtooth(succ[k], P, L[t + 1], corner_idx)
        L[t] = np.minimum.reduce([Q[U_WAIT], Q[U_CCA], Q[U_RTX], cost[U_ABT]])
    lb0 = float(_sawtooth(model.b0[None, :], P, L[0], corner_idx)[0])
    return lb0, L, P


def z_informed_lower(model: Model, p, q, n_grid=4001):
    """Lower bound: the node additionally observes the regime z_{t+1} in every
    slot (more information cannot increase the optimal cost). With z known the
    belief reduces to beta = P(x = x1) and, because the host acknowledges
    duplicates, P(anr) = 1 - p(z') q(z') does not depend on x, so that after
    anr  beta' = beta + (1 - beta) alpha(z')  deterministically.
    V_t(., z) is concave in beta, hence linear interpolation on a grid is a
    valid lower bound. Uses the true Pi of `model`; CCA is useless here.
    Returns the bound at b0 and the value arrays."""
    k = model.costs
    Pi, T = model.Pi, model.T
    p, q = np.asarray(p, float), np.asarray(q, float)
    al = p * (1 - q) / (1 - p * q)
    beta = np.linspace(0.0, 1.0, n_grid)
    V = np.tile(k.noncom * (1 - beta), (NZ, 1))                  # V_T(beta, z)
    for t in range(T - 1, -1, -1):
        # continuation for each next regime z' (value before acting at t+1)
        cont_wait = Pi @ V                                        # (NZ, grid)
        Vr = np.empty((NZ, n_grid))
        for z2 in range(NZ):
            b2 = beta + (1 - beta) * al[z2]
            Vr[z2] = (1 - p[z2] * q[z2]) * np.interp(b2, beta, V[z2])
        cont_rtx = Pi @ Vr
        q_wait = k.time * (1 - beta) + cont_wait
        q_rtx = k.time * (1 - beta) + k.rtx + k.bad * beta + cont_rtx
        q_ab = np.broadcast_to(k.abandon * (1 - beta), (NZ, n_grid))
        V = np.minimum(np.minimum(q_wait, q_rtx), q_ab)
    # at t = 0 the node does not yet know z_0, but z_1 is revealed after the
    # first action; giving z_0 as well only lowers the bound further.
    pi0 = model.b0.reshape(NX, NZ)[X_NOT] / model.b0.sum()
    return float(pi0 @ V[:, 0]), V


# -------------------------------------------------------------------------
# Controllers
# -------------------------------------------------------------------------
class AlphaController:
    """Belief filter of the design model + one-step lookahead on its alpha-sets."""
    name = 'alpha'

    def __init__(self, sol: AlphaSolution, label='PBVI (joint)'):
        self.sol, self.m, self.label = sol, sol.model, label

    def reset(self, rng):
        self.b = self.m.b0.copy()

    def act(self, t):
        return int(np.argmin(self.sol.q_values(self.b, t)))

    def observe(self, u, y):
        self.b, _ = self.m.update(self.b, u, y)


class QMDPController:
    def __init__(self, model: Model, label='QMDP'):
        self.m, self.label = model, label
        self.Q, _ = mdp_values(model)

    def reset(self, rng):
        self.b = self.m.b0.copy()

    def act(self, t):
        return int(np.argmin(self.b @ self.Q[t]))

    def observe(self, u, y):
        self.b, _ = self.m.update(self.b, u, y)


class TableController:
    """Nearest-neighbour lookup table pi_t(b_i) (deployable compression)."""
    def __init__(self, model: Model, points, table, label='PBVI table (NN)'):
        self.m, self.P, self.tab, self.label = model, points, table, label

    def reset(self, rng):
        self.b = self.m.b0.copy()

    def act(self, t):
        i = int(np.argmin(np.sum((self.P - self.b) ** 2, axis=1)))
        return int(self.tab[t, i])

    def observe(self, u, y):
        self.b, _ = self.m.update(self.b, u, y)


def table_from_solution(sol: AlphaSolution, points):
    T = sol.model.T
    tab = np.zeros((T, len(points)), dtype=np.int8)
    for t in range(T):
        for i, b in enumerate(points):
            tab[t, i] = int(np.argmin(sol.q_values(b, t)))
    return tab


class CSMAController:
    """IEEE 802.15.4 CSMA/CA at slot granularity: transmit, after `anr` wait a
    random backoff of 1-3 slots, retransmit; drop after 1 + max_retries
    transmissions."""
    def __init__(self, max_retries=7, label=None):
        self.max_tx = 1 + max_retries
        self.label = label or f'CSMA/CA (macMaxFrameRetries = {max_retries})'

    def reset(self, rng):
        self.rng, self.n_tx, self.backoff = rng, 0, 0

    def act(self, t):
        if self.n_tx >= self.max_tx:
            return U_ABT
        if self.backoff > 0:
            return U_WAIT
        return U_RTX

    def observe(self, u, y):
        if self.backoff > 0:
            self.backoff -= 1
        if u == U_RTX:
            self.n_tx += 1
            if y == Y_ANR:
                self.backoff = int(self.rng.integers(1, 4))


class HeuristicCCAController:
    """Probe every 5 slots; transmit only after E-low; backoff 1-3 slots after
    anr; drop after 1 + max_retries transmissions."""
    def __init__(self, max_retries=7, period=5, label='Heuristic-CCA'):
        self.max_tx, self.period, self.label = 1 + max_retries, period, label

    def reset(self, rng):
        self.rng, self.n_tx, self.backoff = rng, 0, 0
        self.last, self.last_t, self.t = None, -10, 0

    def act(self, t):
        self.t = t
        if self.n_tx >= self.max_tx:
            return U_ABT
        if self.backoff > 0:
            return U_WAIT
        if self.last is None or (t - self.last_t) >= self.period:
            return U_CCA
        return U_RTX if self.last == Y_ELOW else U_WAIT

    def observe(self, u, y):
        if self.backoff > 0:
            self.backoff -= 1
        if u == U_CCA:
            self.last, self.last_t = y, self.t
        if u == U_RTX:
            self.n_tx += 1
            if y == Y_ANR:
                self.backoff = int(self.rng.integers(1, 4))


class FixedController:
    def __init__(self, u, label):
        self.u, self.label = u, label

    def reset(self, rng):
        pass

    def act(self, t):
        return self.u

    def observe(self, u, y):
        pass


# -------------------------------------------------------------------------
# Monte Carlo with common random numbers
# -------------------------------------------------------------------------
def draw_crn(env: Model, n_ep, seed):
    """Per-episode regime paths z[0..T] and outcome uniforms (shared by all
    controllers). z0 ~ stationary distribution of the true Pi."""
    rng = np.random.default_rng(seed)
    pi0 = env.b0.reshape(NX, NZ)[X_NOT] / env.b0.sum()
    T = env.T
    Z = np.empty((n_ep, T + 1), dtype=np.int8)
    Z[:, 0] = rng.choice(NZ, size=n_ep, p=pi0)
    cum = np.cumsum(env.Pi, axis=1)
    U = rng.random((n_ep, T))
    for t in range(T):
        Z[:, t + 1] = (U[:, t, None] > cum[Z[:, t]]).sum(axis=1)
    Uo = rng.random((n_ep, T))
    return Z, Uo


def run(env: Model, ctrl, crn, seed_ctrl=12345):
    Z, Uo = crn
    n_ep, T = Uo.shape
    k = env.costs
    cumW = {u: np.cumsum(env.W[u].reshape(NZ, NX, NX * NY), axis=2) for u in LIVE_U}
    out = np.zeros((n_ep, 6))   # cost, ack_obs, host_rx, s_bad, n_rtx, n_cca
    for i in range(n_ep):
        ctrl.reset(np.random.default_rng([seed_ctrl, i]))
        x = X_NOT
        cost, n_rtx, n_cca, sbad, ack = 0.0, 0, 0, 0, False
        ended = False
        for t in range(T):
            u = ctrl.act(t)
            active = (x == X_NOT)
            if u == U_ABT:
                cost += k.abandon * active
                ended = True
                break
            cost += k.time * active
            if u == U_CCA:
                cost += k.cca; n_cca += 1
            elif u == U_RTX:
                cost += k.rtx; n_rtx += 1
                if x == X_DONE:
                    cost += k.bad; sbad = 1
            z2 = Z[i, t + 1]
            j = int(np.searchsorted(cumW[u][z2, x], Uo[i, t], side='right'))
            j = min(j, NX * NY - 1)
            x, y = divmod(j, NY)
            ctrl.observe(u, y)
            if y == Y_ACK:
                ack, ended = True, True
                break
        if not ended and x == X_NOT:
            cost += k.noncom
        out[i] = (cost, ack, x == X_DONE, sbad, n_rtx, n_cca)
    return out


def summarize(res, label, k: Costs = Costs()):
    c = res[:, 0]
    n = len(c)
    return dict(label=label, cost=c.mean(), sem=c.std(ddof=1) / np.sqrt(n),
                ack=res[:, 1].mean(), host=res[:, 2].mean(), sbad=res[:, 3].mean(),
                rtx=res[:, 4].mean(), cca=res[:, 5].mean(),
                energy=(k.rtx * res[:, 4] + k.cca * res[:, 5]).mean())


def paired(res_a, res_b):
    """Paired comparison of costs (b - a): mean difference, relative to b, t."""
    d = res_b[:, 0] - res_a[:, 0]
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    return d.mean(), d.mean() / res_b[:, 0].mean(), d.mean() / se if se > 0 else np.inf


# -------------------------------------------------------------------------
# Convenience: solve a (design) model with reachable-point refinement
# -------------------------------------------------------------------------
def solve_model(model: Model, n=2000, rounds=3, seed=0, eps=0.2):
    B = sample_beliefs(model, n, seed=seed)
    sol = solve_pbvi(model, B)
    for r in range(1, rounds):
        B2 = sample_beliefs(model, n, seed=seed + 100 * r,
                            controller=AlphaController(sol), eps=eps)
        B = np.unique(np.vstack([B, B2]), axis=0)
        sol = solve_pbvi(model, B)
    return sol
