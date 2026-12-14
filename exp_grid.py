import numpy as np, time, pickle, wsn_rev as R
t0 = time.time()
out = []
for Tz2 in [50, 100, 200, 500, 1000]:
    for p1 in [0.30, 0.45, 0.60, 0.75]:
        p = np.array([0.95, p1, 0.25]); Tz = (150.0, 100.0, float(Tz2))
        m = R.make_model(p=p, Tz=Tz)
        crn = R.draw_crn(m, 10000, seed=int(Tz2 * 100 + p1 * 100))
        sol = R.solve_model(m, n=1500, rounds=3, seed=1)
        solS = R.solve_model(R.make_model(p=p, Tz=Tz, static=True), n=1500, rounds=3, seed=1)
        solI = R.solve_model(R.make_model(p=p, Tz=Tz, ideal_ack=True), n=1500, rounds=3, seed=1)
        r = {}
        r['pbvi'] = R.run(m, R.AlphaController(sol), crn)
        r['static'] = R.run(m, R.AlphaController(solS), crn)
        r['ideal'] = R.run(m, R.AlphaController(solI), crn)
        r['csma3'] = R.run(m, R.CSMAController(3), crn)
        r['csma7'] = R.run(m, R.CSMAController(7), crn)
        r['heur'] = R.run(m, R.HeuristicCCAController(7), crn)
        rec = dict(Tz2=Tz2, p1=p1, U0=sol.value(m.b0),
                   lb_z=R.z_informed_lower(m, p, p ** R.ACK_EXP)[0],
                   mean={k: v[:, 0].mean() for k, v in r.items()},
                   sbad={k: v[:, 3].mean() for k, v in r.items()},
                   host={k: v[:, 2].mean() for k, v in r.items()},
                   paired={k: R.paired(r['pbvi'], v) for k, v in r.items() if k != 'pbvi'})
        out.append(rec)
        g = {k: 100 * rec['paired'][k][1] for k in rec['paired']}
        print(f"Tz2={Tz2:5d} p1={p1:.2f}  PBVI {rec['mean']['pbvi']:.2f} [LB {rec['lb_z']:.2f}, U0 {rec['U0']:.2f}]  gain vs: csma3 {g['csma3']:+.1f}% csma7 {g['csma7']:+.1f}% heur {g['heur']:+.1f}%  | static {g['static']:+.1f}% ideal {g['ideal']:+.1f}%  ({time.time()-t0:.0f}s)", flush=True)
pickle.dump(out, open('rev_grid.pkl', 'wb'))
print('done')
