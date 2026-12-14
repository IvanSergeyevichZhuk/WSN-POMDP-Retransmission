import numpy as np, time, pickle, wsn_rev as R
t0 = time.time()
nominal = pickle.load(open('rev_sol_ref.pkl', 'rb'))     # policy designed on the reference model
rng = np.random.default_rng(20261210)
out = []
K = 40
for k in range(K):
    p = np.array([rng.uniform(0.90, 0.99), rng.uniform(0.40, 0.80), rng.uniform(0.10, 0.40)])
    Tz = tuple(np.exp(rng.uniform(np.log(a), np.log(b))) for a, b in [(50, 500), (25, 250), (5, 1000)])
    L_C = np.array([rng.dirichlet(50 * row) for row in R.L_C_REF])
    env = R.make_model(p=p, Tz=Tz, L_C=L_C)
    crn = R.draw_crn(env, 5000, seed=1000 + k)
    matched = R.solve_model(env, n=1500, rounds=3, seed=1)
    r = {'nominal': R.run(env, R.AlphaController(nominal), crn),
         'matched': R.run(env, R.AlphaController(matched), crn),
         'csma3': R.run(env, R.CSMAController(3), crn),
         'csma7': R.run(env, R.CSMAController(7), crn),
         'heur': R.run(env, R.HeuristicCCAController(7), crn)}
    rec = dict(p=p, Tz=Tz, L_C=L_C, mean={a: v[:, 0].mean() for a, v in r.items()},
               paired={a: R.paired(r['nominal'], v) for a, v in r.items() if a != 'nominal'})
    out.append(rec)
    g = {a: 100 * rec['paired'][a][1] for a in rec['paired']}
    print(f"{k:2d} p=({p[0]:.2f},{p[1]:.2f},{p[2]:.2f}) Tz=({Tz[0]:.0f},{Tz[1]:.0f},{Tz[2]:.0f})  nominal {rec['mean']['nominal']:.2f} matched {rec['mean']['matched']:.2f}  "
          f"nominal vs: matched {g['matched']:+.1f}% csma3 {g['csma3']:+.1f}% csma7 {g['csma7']:+.1f}% heur {g['heur']:+.1f}%  ({time.time()-t0:.0f}s)", flush=True)
pickle.dump(out, open('rev_robust.pkl', 'wb'))
print('done')
