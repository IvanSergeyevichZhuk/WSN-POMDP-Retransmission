# WSN-POMDP-Retransmission

Reference implementation of the paper **"Optimal Packet Retransmission Control in Soft Real-Time Wireless Sensor Networks"** by I. S. Zhuk and S. Ya. Zhuk.

This repository contains the full computational pipeline used to produce all numerical results and figures in the article:

- **Model and belief filter** (Section 2–3): the finite-horizon POMDP with joint hidden state (packet delivery × channel regime), the Bayesian belief recursion that accounts for IEEE 802.15.4 hardware ACK on duplicate frames.
- **Point-Based Value Iteration (PBVI) solver** (Section 5): offline computation of the optimal lookup-table policy on a Voronoi partition of the belief simplex.
- **Monte Carlo evaluation framework** (Section 6): 10,000-episode benchmarks against IEEE 802.15.4 CSMA/CA and a channel-aware CCA heuristic.
- **Parametric grid analysis**: a 5 × 4 sweep of (bad-regime sojourn time, moderate-regime PRR).
- **Delivery–energy Pareto frontier**: an 8-point sweep of the delivery-priority parameter.
- **Scripts producing every figure in the paper** (Fig. 1, 2, 3, 4, 5).

If you use this code in your work, please cite the paper.

---

## Repository layout

```
.
├── wsn_lit_filter.py          # Core module: state spaces, W kernel, joint belief filter
├── wsn_lit_step4.py           # PBVI backward induction (produces wsn_lit_step4.npz)
├── wsn_lit_step5.py           # Monte Carlo policy comparison (produces wsn_lit_step5.npz)
├── wsn_lit_grid.py            # 5 × 4 parametric grid of (T_z2, p(z_1))
├── wsn_lit_grid_plot.py       # Figure: advantage map on the grid (Fig. 4)
├── wsn_lit_pareto.py          # Figure: delivery-energy Pareto frontier (Fig. 5)
├── wsn_lit_convergence.py     # Figure: PBVI convergence vs. N_beliefs (Fig. 2)
├── wsn_lit_episodes.py        # Figure: three representative trajectories (Fig. 3)
├── wsn_lit_policy_map.py      # Figure: policy slice on the Z-simplex (Fig. 1)
├── wsn_lit_step4.npz          # Cached PBVI policy from step 4
├── wsn_lit_step5.npz          # Cached MC summary from step 5
├── wsn_lit_grid.pkl           # Cached grid-sweep results
├── wsn_lit_pareto.pkl         # Cached Pareto-sweep results
├── wsn_lit_convergence.pkl    # Cached convergence-sweep results
├── requirements.txt           # Python dependencies
├── LICENSE                    # MIT license
└── README.md                  # This file
```

---

## Requirements

- Python 3.9+
- NumPy
- Matplotlib
- Pillow (only for the TIFF conversion helper)

Install with:

```bash
pip install -r requirements.txt
```

---

## Reproducing the paper's results

All scripts cache their heavy computations to `.pkl` / `.npz` files. On a second run, each script detects the cache and skips the Monte Carlo / PBVI compute, going straight to plotting. If you want to redo a computation from scratch, delete the corresponding cache file.

### 1. Sanity check and calibration printout

```bash
python wsn_lit_filter.py
```

Prints the reference calibration (p(z), q_ack(z), alpha(z), T_z, stationary distribution, matrix Pi) and verifies all normalization constraints on the joint kernel W.

### 2. Compute the PBVI policy (Section 5 of the paper)

```bash
python wsn_lit_step4.py
```

Samples 500 belief points, precomputes transitions, and runs backward induction over the T = 75 horizon. Writes `wsn_lit_step4.npz` with the value function V, the optimal action lookup pi\*, and all precomputed arrays.

**Runtime:** ~30 s on a standard laptop CPU.

### 3. Monte Carlo policy comparison (Table 10 of the paper)

```bash
python wsn_lit_step5.py
```

Compares five policies — PBVI (joint), IEEE 802.15.4 CSMA/CA, Heuristic-CCA, always-wait, always-abandon — over 10,000 Monte Carlo episodes each. Prints the summary table from the paper and the Welch t-contrasts. Writes `wsn_lit_step5.npz`.

**Runtime:** ~20 s.

### 4. Representative episodes (Fig. 3)

```bash
python wsn_lit_episodes.py
```

Produces `wsn_lit_episodes.png` showing three trajectories: (A) immediate success in good channel, (B) DAL event resolved via delayed retransmit, (C) bad regime followed by rational abandonment.

### 5. Policy structure on the Z-simplex (Fig. 1)

```bash
python wsn_lit_policy_map.py
```

Produces `wsn_lit_policy_map.png` — three triangular panels showing decision regions at β ∈ {0.0, 0.1, 0.3} and t = T/2.

### 6. Convergence of V_PBVI (Fig. 2)

```bash
python wsn_lit_convergence.py
```

Produces `wsn_lit_convergence.png` plotting V\*(b_0) vs. the Monte Carlo mean cost across N_beliefs ∈ {100, 200, 400, 800, 1500}.

**Runtime (if cache absent):** ~15 min for the full PBVI sweep. If `wsn_lit_convergence.pkl` is present, the script skips the sweep and only re-plots.

### 7. Parametric grid (Fig. 4)

```bash
python wsn_lit_grid.py          # Monte Carlo sweep (first-time only)
python wsn_lit_grid_plot.py     # Plot both 2-panel and 4-panel versions
```

Produces `wsn_lit_grid_contrasts.png` (the 2-panel version used in the paper) and `wsn_lit_grid_map.png` (an extended 4-panel version with S_bad and absolute cost added).

**Runtime (if cache absent):** ~90 s for the full 20-point grid.

### 8. Delivery–energy Pareto frontier (Fig. 5)

```bash
python wsn_lit_pareto.py
```

Produces `wsn_lit_pareto.png` — the two-panel Pareto frontier with the baseline policies plotted as single operating points. If `wsn_lit_pareto.pkl` is present, the script skips the 8 × 10,000-episode MC sweep and only re-plots.

**Runtime (if cache absent):** ~5 min.

---

## Reference calibration

The literature-based calibration used throughout the paper (printed by `wsn_lit_filter.py`):

| Regime z   | p(z)  | q_ack(z) | α(z)  | T_z (slots) |
|------------|-------|----------|-------|-------------|
| good       | 0.950 | 0.989    | 0.173 | 150         |
| moderate   | 0.600 | 0.886    | 0.146 | 100         |
| bad        | 0.250 | 0.740    | 0.080 | 100         |

Stationary distribution: π∞ = (0.595, 0.298, 0.107).

Horizon T = 75 slots at Δt = 20 ms per slot (= 1.5 s per episode).

Cost structure: C_time = 0.1, C_CCA = 0.2, C_RTX = 10, C_bad = C_abandon = C_noncom = 50.

---

## Determinism and seeding

All random draws use `numpy.random.default_rng(seed)` with explicit seeds. Each script fixes `seed = 1` for Monte Carlo and `seed = 42` for belief sampling. Results in the paper are therefore bit-reproducible from this codebase.

---

## License

MIT License — see `LICENSE` file for full text.

---

## Citation

```bibtex
@article{Zhuk2026WSNPomdp,
  title   = {Optimal Packet Retransmission Control in Soft Real-Time
             Wireless Sensor Networks},
  author  = {Zhuk, Ivan S. and Zhuk, Serhii Ya.},
  journal = {Ad Hoc Networks},
  year    = {2026},
  note    = {In review}
}
```
The concept Zenodo DOI for this repository is [10.5281/zenodo.23598809](https://doi.org/10.5281/zenodo.23598809); it always resolves to the latest archived release.

---

## Contact

For questions about the code, open an issue or email the corresponding author at zhuk.ivan@edu.kpi.ua.
