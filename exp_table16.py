"""Lookup table with 16-bit belief coordinates (Section 6.4 of the article).
Runs the 500-point table of exp_main.py with coordinates rounded to 16 bits on the same
50 000-episode CRN (seed 2026) and compares it with the stored 32-bit table.
usage: python3 exp_table16.py  (needs rev_main.pkl; printed only)"""
import pickle, numpy as np, wsn_rev as R

d = pickle.load(open('rev_main.pkl', 'rb'))
pts, tab = d['pts'], d['tab']
m = R.make_model()
crn = R.draw_crn(m, 50000, seed=2026)
q16 = np.round(pts * 65535) / 65535
r32 = d['res']['PBVI joint, 500-point lookup table']
r16 = R.run(m, R.TableController(m, q16, tab, '16-bit table'), crn)
print(f"mean cost: 32-bit table {r32[:, 0].mean():.4f}, 16-bit table {r16[:, 0].mean():.4f}; "
      f"identical episodes {np.mean(np.all(np.isclose(r32, r16), axis=1)):.2%}")
print(f"memory: coordinates {500 * 6 * 2 / 1024:.1f} KB (16-bit), actions {75 * 500 * 2 / 8 / 1024:.1f} KB (2-bit)")
