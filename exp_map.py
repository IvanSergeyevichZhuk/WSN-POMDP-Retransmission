"""Map of the value of the regime-switching model over (T_z2, X) for one interference
density T_z0. The static design (Pi := I, true stationary prior) is solved and executed
with its own filter in the true switching environment, on common random numbers.

Reported per cell: relative loss of the static design averaged over the stationary
start (d_rel) and for episodes that start in the bad regime (bad_rel). Fig. 6 of the paper.

usage: python3 exp_map.py 150      ->  rev_map_T0_150.pkl   (sparse interference)
       python3 exp_map.py 40       ->  rev_map_T0_40.pkl    (dense interference)"""
import sys, numpy as np, time, pickle, wsn_rev as R

T0 = float(sys.argv[1])
X_LIST = [20, 50, 100, 200]
TZ2_LIST = [20, 50, 100, 200, 300, 500, 1000]
t0 = time.time()


def crn_start(env, n, seed, z0):
    """CRN with the regime path forced to start in z0."""
    Z, U = R.draw_crn(env, n, seed)
    rng = np.random.default_rng(seed + 1)
    Z[:, 0] = z0
    cum = np.cumsum(env.Pi, axis=1); Ut = rng.random((n, env.T))
    for t in range(env.T):
        Z[:, t + 1] = (Ut[:, t, None] > cum[Z[:, t]]).sum(axis=1)
    return Z, U


out = []
for X in X_LIST:
    for Tz2 in TZ2_LIST:
        k = R.Costs(abandon=X, noncom=X); Tz = (T0, 100.0, float(Tz2))
        m = R.make_model(Tz=Tz, costs=k); mS = R.make_model(Tz=Tz, costs=k, static=True)
        b = 2                                   # index of the bad regime
        sol = R.solve_model(m, n=1500, rounds=3, seed=1); solS = R.solve_model(mS, n=1500, rounds=3, seed=1)
        crn = R.draw_crn(m, 8000, seed=int(T0 * 1000 + Tz2 + X))
        a, s = R.run(m, R.AlphaController(sol), crn), R.run(m, R.AlphaController(solS), crn)
        crnb = crn_start(m, 4000, seed=int(T0 * 1000 + Tz2 + X + 7), z0=b)
        ab, sb = R.run(m, R.AlphaController(sol), crnb), R.run(m, R.AlphaController(solS), crnb)
        pi_b = R.stationary(m.Pi)[b]
        da, ra, ta = R.paired(a, s)
        db, rb, tb = R.paired(ab, sb)
        rec = dict(T0=T0, X=X, Tz2=Tz2, pi_b=pi_b,
                   opt=a[:, 0].mean(), static=s[:, 0].mean(), d_abs=da, d_rel=ra, t=ta,
                   bad_opt=ab[:, 0].mean(), bad_static=sb[:, 0].mean(), bad_abs=db, bad_rel=rb, bad_t=tb,
                   host_opt=a[:, 2].mean(), host_static=s[:, 2].mean(),
                   sbad_opt=a[:, 3].mean(), sbad_static=s[:, 3].mean(),
                   rtx_opt=a[:, 4].mean(), rtx_static=s[:, 4].mean())
        out.append(rec)
        print(f"T0={T0:.0f} pi_b={pi_b:.3f} X={X:3d} Tz2={Tz2:5d} | loss of static design: "
              f"avg {100*ra:+5.1f}% (t={ta:4.1f})  bad-start {100*rb:+5.1f}% (t={tb:4.1f})  ({time.time()-t0:.0f}s)",
              flush=True)
pickle.dump(out, open(f'rev_map_T0_{int(T0)}.pkl', 'wb'))
print('done')
