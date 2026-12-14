"""Pareto sweep over the stakes X = C_abandon = C_noncom on the same 50 000-episode
CRN (seed 2026) and solver settings (rounds = 4) as exp_main_X.py and exp_cbad.py,
so that every operating point that appears in more than one table or figure has one
canonical value.

usage: python3 exp_pareto.py pbvi X1 X2 ...   ->  rev_pareto_pbvi_<X1>_<Xn>.pkl
       python3 exp_pareto.py base             ->  rev_pareto_base.pkl  (CSMA/CA and Heuristic-CCA, r = 0..7)"""
import sys, time, pickle, wsn_rev as R

N_EP = 50000
t0 = time.time()
m = R.make_model()
crn = R.draw_crn(m, N_EP, seed=2026)
mode = sys.argv[1]
out = {'pbvi': [], 'ideal': [], 'csma': [], 'heur': []}
if mode == 'pbvi':
    XS = [float(x) for x in sys.argv[2:]]
    for X in XS:
        k = R.Costs(abandon=X, noncom=X)
        mX = R.make_model(costs=k)
        sol = R.solve_model(mX, n=2000, rounds=4, seed=1)
        s = R.summarize(R.run(mX, R.AlphaController(sol), crn), f'PBVI X={X:g}', k)
        out['pbvi'].append((X, s))
        mI = R.make_model(costs=k, ideal_ack=True)
        solI = R.solve_model(mI, n=2000, rounds=4, seed=1)
        sI = R.summarize(R.run(mX, R.AlphaController(solI), crn), f'ideal X={X:g}', k)
        out['ideal'].append((X, sI))
        print(f"X={X:4g}  PBVI: cost {s['cost']:.3f} host {s['host']:.4f} ack {s['ack']:.4f} E {s['energy']:.2f} "
              f"Sbad {s['sbad']:.4f} | ideal-ACK: host {sI['host']:.4f} E {sI['energy']:.2f} Sbad {sI['sbad']:.4f}  "
              f"({time.time()-t0:.0f}s)", flush=True)
    tag = f"pbvi_{int(XS[0])}_{int(XS[-1])}"
else:
    for r in range(0, 8):
        s = R.summarize(R.run(m, R.CSMAController(r), crn), f'CSMA r={r}')
        h = R.summarize(R.run(m, R.HeuristicCCAController(r), crn), f'Heur r={r}')
        out['csma'].append((r, s)); out['heur'].append((r, h))
        print(f"r={r}  CSMA: host {s['host']:.4f} ack {s['ack']:.4f} E {s['energy']:.2f} Sbad {s['sbad']:.4f} | "
              f"Heur: host {h['host']:.4f} E {h['energy']:.2f} Sbad {h['sbad']:.4f}", flush=True)
    tag = 'base'
pickle.dump(out, open(f'rev_pareto_{tag}.pkl', 'wb'))
print(f'done ({time.time()-t0:.0f}s)')
