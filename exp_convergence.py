"""Convergence of the bounds with the number of belief support points (Fig. 1), and the
regime-revealing lower bound V_lo(b0) at the nominal parameters.

usage: python3 exp_convergence.py   ->  rev_convergence.pkl"""
import numpy as np, time, pickle, wsn_rev as R
t0 = time.time()
m = R.make_model(); q = R.P_REF ** R.ACK_EXP
lb_z, _ = R.z_informed_lower(m, R.P_REF, q)
# ---------- convergence of the bracket vs number of support points ----------
conv = []
crn = R.draw_crn(m, 20000, seed=11)
for n in [100, 250, 500, 1000, 2000, 4000]:
    sol = R.solve_model(m, n=max(n // 2, 50), rounds=3, seed=5)   # ~n points after refinement
    B = sol.beliefs
    if len(B) > n:
        rng = np.random.default_rng(n)
        keep = np.vstack([np.eye(R.NS), m.b0[None], B[rng.choice(len(B), n - 7, replace=False)]])
        sol = R.solve_pbvi(m, np.unique(keep, axis=0))
    s = R.summarize(R.run(m, R.AlphaController(sol), crn), 'a')
    conv.append((len(sol.beliefs), sol.value(m.b0), s['cost'], s['sem'], sum(len(g) for g in sol.Gamma)))
    print(f"N={len(sol.beliefs):5d}  U0={conv[-1][1]:.3f}  MC={s['cost']:.3f}±{s['sem']:.3f}  LB_z={lb_z:.3f}  ({time.time()-t0:.0f}s)")
pickle.dump(dict(conv=conv, lb_z=lb_z), open('rev_convergence.pkl', 'wb'))
print(f"done ({time.time()-t0:.0f}s)")
