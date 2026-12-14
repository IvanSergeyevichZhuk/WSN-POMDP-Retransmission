"""Sensitivity to the design penalty C_bad for a retransmission of an already
delivered frame. For each C_bad the policy is re-solved; it is always executed in
the same true environment (exact calibration) on the same CRN as the main table,
so the row with C_bad = 50 reproduces the main-table PBVI row.

Reported: delivery to the host, ACK rate, share of episodes with a harmful
retransmission (S_bad), mean RTX/CCA counts, energy, and the cost evaluated with
the nominal weights (C_bad = 50) so that rows are comparable.

usage: python3 exp_cbad.py X       ->  rev_cbad_X<X>.pkl"""
import sys, time, pickle, numpy as np, wsn_rev as R

X = float(sys.argv[1]) if len(sys.argv) > 1 else 50.0
CBAD = [0.0, 25.0, 50.0, 100.0, 250.0, 500.0]
N_EP = 50000
KX = R.Costs(abandon=X, noncom=X)                 # nominal weights of the true environment
env = R.make_model(costs=KX)
crn = R.draw_crn(env, N_EP, seed=2026)            # same CRN as exp_main_X.py
t0 = time.time()
rows = []
ctrls = [(f'PBVI, C_bad={cb:g}', cb) for cb in CBAD]
ref = None
for label, cb in ctrls:
    md = R.make_model(costs=R.Costs(bad=cb, abandon=X, noncom=X))
    sol = R.solve_model(md, n=2000, rounds=4, seed=1)
    res = R.run(env, R.AlphaController(sol, label), crn)
    s = R.summarize(res, label, KX)
    s.update(C_bad=cb, U0_design=sol.value(md.b0))
    rows.append((s, res))
    print(f"X={X:.0f} {label:18s} cost@nominal {s['cost']:6.3f}±{s['sem']:.3f}  host {s['host']:7.2%}  "
          f"ack {s['ack']:7.2%}  S_bad {s['sbad']:6.2%}  rtx {s['rtx']:4.2f}  cca {s['cca']:4.2f}  "
          f"E {s['energy']:6.2f}  ({time.time()-t0:.0f}s)", flush=True)
for r in range(0, 8):
    label = f'CSMA/CA r={r}'
    res = R.run(env, R.CSMAController(r, label), crn)
    s = R.summarize(res, label, KX); s.update(C_bad=np.nan, r=r)
    rows.append((s, res))
    print(f"X={X:.0f} {label:18s} cost@nominal {s['cost']:6.3f}±{s['sem']:.3f}  host {s['host']:7.2%}  "
          f"ack {s['ack']:7.2%}  S_bad {s['sbad']:6.2%}  rtx {s['rtx']:4.2f}  E {s['energy']:6.2f}", flush=True)
pickle.dump([s for s, _ in rows], open(f'rev_cbad_X{int(X)}.pkl', 'wb'))
print('done')
