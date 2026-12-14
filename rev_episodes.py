"""Illustrative episodes of the PBVI policy (nominal parameters, X = 50).

The regime path is prescribed; every observation is drawn from the model's
W-kernel with a fixed seed, except outcomes listed in `forced` = {t: (y, x_next)}.
Used for Fig. 3 of the revised paper."""
import pickle
from pathlib import Path
import numpy as np
import wsn_rev as R

HERE = Path(__file__).resolve().parent
SOL = pickle.load(open(HERE / 'rev_sol_ref.pkl', 'rb'))
M = SOL.model


def episode(z_path, forced=None, seed=0, T=None):
    """Run the PBVI controller on the regime path z_path (length >= T + 1).
    Returns per-slot records: action, observation, posterior delivery
    probability beta = P(x = delivered) and regime posterior q(z)."""
    T = T or M.T
    rng = np.random.default_rng(seed)
    ctrl = R.AlphaController(SOL)
    ctrl.reset(rng)
    x = R.X_NOT
    rec = dict(u=[], y=[], beta=[M.b0.reshape(R.NX, R.NZ)[R.X_DONE].sum()],
               q=[M.b0.reshape(R.NX, R.NZ).sum(axis=0)], x=[x], z=[z_path[0]])
    for t in range(T):
        u = ctrl.act(t)
        rec['u'].append(u)
        if u == R.U_ABT:
            rec['y'].append(None)
            break
        z2 = z_path[t + 1]
        if forced and t in forced and u == R.U_RTX:
            y, x2 = forced[t]
        else:
            w = M.W[u, z2, x].reshape(-1)            # joint law of (x', y)
            x2, y = divmod(int(rng.choice(len(w), p=w)), R.NY)
        ctrl.observe(u, y)
        x = x2
        b = ctrl.b.reshape(R.NX, R.NZ)
        rec['y'].append(y); rec['beta'].append(b[R.X_DONE].sum()); rec['q'].append(b.sum(axis=0))
        rec['x'].append(x); rec['z'].append(z2)
        if y == R.Y_ACK:
            break
    rec['q'] = np.array(rec['q'])
    return rec


def scenarios():
    """The three episodes of Fig. 3."""
    T = M.T
    good = [0] * (T + 1)
    burst_ends = [2] * 18 + [0] * (T + 1 - 18)
    burst_stays = [2] * (T + 1)
    return {
        'a': ('lost ACK in a good channel', good, episode(good, {0: (R.Y_ANR, R.X_DONE)}, seed=1)),
        'b': ('burst that ends at slot 18', burst_ends, episode(burst_ends, None, seed=2)),
        'c': ('burst that outlasts the deadline', burst_stays, episode(burst_stays, None, seed=4)),
    }
