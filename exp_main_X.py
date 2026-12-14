import numpy as np, time, pickle, wsn_rev as R
import sys
X = float(sys.argv[1]) if len(sys.argv) > 1 else 50.0
KX = R.Costs(abandon=X, noncom=X)
N_EP = 50000
m = R.make_model(costs=KX)
q = R.P_REF ** R.ACK_EXP
t0 = time.time()
sol = R.solve_model(m, n=2000, rounds=4, seed=1)
U0 = sol.value(m.b0)
lb_z, _ = R.z_informed_lower(m, R.P_REF, q)
print(f"reference: U0={U0:.3f}  LB_z={lb_z:.3f}  sum|Gamma_t|={sum(len(g) for g in sol.Gamma)}  ({time.time()-t0:.0f}s)")

# design models for ablations (true environment is always m)
m_ideal  = R.make_model(costs=KX, ideal_ack=True)
m_blind  = R.make_model(costs=R.Costs(bad=0.0, abandon=X, noncom=X))
m_static = R.make_model(costs=KX, static=True)
sols = {}
for key, md in [('ideal', m_ideal), ('blind', m_blind), ('static', m_static)]:
    sols[key] = R.solve_model(md, n=2000, rounds=4, seed=1)
    print(f"  solved {key}: U0(design)={sols[key].value(md.b0):.3f}  ({time.time()-t0:.0f}s)")

# deployable lookup table: 500 support points taken from the reachable set
rng = np.random.default_rng(3)
B = sol.beliefs
pts = np.vstack([np.eye(R.NS), m.b0[None, :], B[rng.choice(len(B), 493, replace=False)]])
tab = R.table_from_solution(sol, pts)

ctrls = [
    R.AlphaController(sol, 'PBVI joint (alpha-vectors)'),
    R.TableController(m, pts, tab, 'PBVI joint, 500-point lookup table'),
    R.AlphaController(sols['ideal'], 'A1: ideal-ACK model (prior art)'),
    R.AlphaController(sols['blind'], 'A2: no harmful-RTX penalty (C_bad=0)'),
    R.AlphaController(sols['static'], 'A3: static regime (Pi = I)'),
    R.QMDPController(m, 'A4: QMDP'),
    R.CSMAController(3, 'CSMA/CA, macMaxFrameRetries = 3 (default)'),
    R.CSMAController(7, 'CSMA/CA, macMaxFrameRetries = 7 (maximum)'),
    R.HeuristicCCAController(7, label='Heuristic-CCA (7 retries)'),
]
crn = R.draw_crn(m, N_EP, seed=2026)
res = {}
for c in ctrls:
    t1 = time.time()
    res[c.label] = R.run(m, c, crn)
    print(f"  ran {c.label}  ({time.time()-t1:.0f}s)")
ref = res[ctrls[0].label]
rows = []
print(f"\n{'policy':44s} {'cost':>13s} {'dC vs PBVI':>11s} {'t_pair':>7s} {'ack':>7s} {'host':>7s} {'S_bad':>6s} {'rtx':>5s} {'cca':>5s} {'E':>6s}")
for c in ctrls:
    s = R.summarize(res[c.label], c.label, KX)
    d, rel, tp = R.paired(ref, res[c.label])
    rows.append((s, d, rel, tp))
    print(f"{c.label:44s} {s['cost']:7.3f}±{s['sem']:.3f} {100*rel:+10.2f}% {tp:7.1f} {s['ack']:7.2%} {s['host']:7.2%} {s['sbad']:6.2%} {s['rtx']:5.2f} {s['cca']:5.2f} {s['energy']:6.2f}")
pickle.dump(dict(U0=U0, lb_z=lb_z, rows=rows, labels=[c.label for c in ctrls],
                 res=res, pts=pts, tab=tab), open(f'rev_main_X{int(X)}.pkl', 'wb'))
pickle.dump(sol, open(f'rev_sol_X{int(X)}.pkl', 'wb'))
