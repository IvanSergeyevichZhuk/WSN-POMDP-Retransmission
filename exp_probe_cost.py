"""Sensitivity to the cost of an energy probe (Section 7.4 of the article).
The policy is re-solved with a dearer probe and run on the same 50 000-episode CRN
(seed 2026) and with the same solver settings (rounds = 4) as exp_pareto.py.
  1) C_CCA in {0.4, 0.6, 0.8, 1.0} at X = 50 and X = 200: where probing stops;
  2) C_CCA = 1.25 (about 1 : 8 of a transmission) for X = 20 ... 500: the delivery-energy
     front, compared with CSMA/CA (r = 0 ... 7) from rev_pareto_base.pkl at equal delivery.
usage: python3 exp_probe_cost.py  ->  rev_probe_cost.pkl (summaries only)"""
import time, pickle, numpy as np, wsn_rev as R

N_EP = 50000
t0 = time.time()
m = R.make_model()
crn = R.draw_crn(m, N_EP, seed=2026)


def solve_run(cca, X):
    k = R.Costs(cca=cca, abandon=X, noncom=X)
    mX = R.make_model(costs=k)
    sol = R.solve_model(mX, n=2000, rounds=4, seed=1)
    s = R.summarize(R.run(mX, R.AlphaController(sol), crn), f'PBVI C_CCA={cca:g} X={X:g}', k)
    print(f"C_CCA={cca:4g} X={X:4g}: cost {s['cost']:.3f} host {s['host']:.4f} rtx {s['rtx']:.3f} "
          f"probes {s['cca']:.3f} E {s['energy']:.2f} Sbad {s['sbad']:.4f}  ({time.time()-t0:.0f}s)", flush=True)
    return s


out = {'probe_stop': [], 'front_1.25': []}
for cca in (0.4, 0.6, 0.8, 1.0):
    for X in (50, 200):
        out['probe_stop'].append((cca, X, solve_run(cca, X)))
for X in (20, 30, 50, 75, 100, 150, 200, 300, 500):
    out['front_1.25'].append((X, solve_run(1.25, X)))

# comparison at equal delivery (linear interpolation along the front)
nom = []
for f in ('rev_pareto_pbvi_20_100.pkl', 'rev_pareto_pbvi_150_500.pkl'):
    nom += [(s['host'], s['energy']) for X, s in pickle.load(open(f, 'rb'))['pbvi']]
nom = sorted(nom)
dear = sorted((s['host'], s['energy']) for X, s in out['front_1.25'])
base = pickle.load(open('rev_pareto_base.pkl', 'rb'))


def energy_at(front, h):
    H, E = np.array([p[0] for p in front]), np.array([p[1] for p in front])
    return np.interp(h, H, E) if H.min() <= h <= H.max() else np.nan


print('\n r  CSMA/CA delivery  E    | policy, C_CCA = 0.2: E, % less | policy, C_CCA = 1.25: E, % less')
rows = []
for r, s in base['csma']:
    e0, e1 = energy_at(nom, s['host']), energy_at(dear, s['host'])
    rows.append((r, s['host'], s['energy'], e0, e1))
    print(f"{r:2d}  {s['host']:.4f}  {s['energy']:6.2f} | {e0:6.2f} {100*(1-e0/s['energy']):5.1f} "
          f"| {e1:6.2f} {100*(1-e1/s['energy']):5.1f}")
out['equal_delivery'] = rows
pickle.dump(out, open('rev_probe_cost.pkl', 'wb'))
print(f'done ({time.time()-t0:.0f}s)')
