# Retransmission control over an IEEE 802.15.4 link with unreliable acknowledgments — code and results

Version 2.0 (December 2026). Code and stored results for the article

> I. S. Zhuk, S. Ya. Zhuk, *Retransmission Control over an IEEE 802.15.4 Link with Unreliable Acknowledgments and Regime-Switching Interference* (submitted to Ad Hoc Networks).

Every table and figure of the article can be regenerated from the stored results in a few seconds, without repeating the simulations. Every stored result can be recomputed with the experiment scripts.

## Requirements

Python 3.9 or later with NumPy and Matplotlib (`pip install -r requirements.txt`). No other package is used. Tested with Python 3.13, NumPy 2.5 and Matplotlib 3.11.

## Quick start

Run all commands from this folder:

```
python3 make_figures.py     # fig1.pdf ... fig6.pdf
python3 make_tables.py      # tables_rev.tex (Tables 9 and 10)
```

## Contents

| File | What it is |
|---|---|
| `wsn_rev.py` | The model, the exact joint belief filter, α-vector point-based value iteration (PBVI), the regime-revealing lower bound, the baseline controllers (IEEE 802.15.4 CSMA/CA, Heuristic-CCA, QMDP) and Monte Carlo simulation on common random numbers |
| `exp_*.py` | Experiment scripts; each writes one or more `rev_*.pkl` files |
| `rev_episodes.py` | The three illustrative episodes of Fig. 3 |
| `make_figures.py`, `make_tables.py` | Figures and tables of the article, drawn from the `rev_*.pkl` files |
| `rev_*.pkl` | Stored results (Python pickle; the solution files need `wsn_rev.py` to load) |

## From the article to the code

| Article | Script (command) | Stored result |
|---|---|---|
| Table 9, X = 50; Sections 7.1–7.3; ablations A1–A4 | `python3 exp_main.py` | `rev_main.pkl`, `rev_sol_ref.pkl` |
| Table 9, X = 200 | `python3 exp_main_X.py 200` | `rev_main_X200.pkl`, `rev_sol_X200.pkl` |
| Table 10 (penalty C_bad) | `python3 exp_cbad.py 50`, `python3 exp_cbad.py 200` | `rev_cbad_X50.pkl`, `rev_cbad_X200.pkl` |
| Fig. 1 (bounds on the optimal cost) | `python3 exp_convergence.py` | `rev_convergence.pkl` |
| Fig. 2 (policy on the belief simplex) | from the solution of `exp_main.py` | `rev_sol_ref.pkl` |
| Fig. 3 (three episodes) | `rev_episodes.py`, from the same solution | `rev_sol_ref.pkl` |
| Fig. 4 (delivery–energy trade-off) | `python3 exp_pareto.py pbvi 20 30 50 70 100`, `python3 exp_pareto.py pbvi 150 200 300 500`, `python3 exp_pareto.py base` | `rev_pareto_pbvi_20_100.pkl`, `rev_pareto_pbvi_150_500.pkl`, `rev_pareto_base.pkl` |
| Fig. 5 (grid of channel parameters) | `python3 exp_grid.py` | `rev_grid.pkl` |
| Section 7.6 (robustness, 40 random environments) | `python3 exp_robust.py` | `rev_robust.pkl` |
| Fig. 6 (value of the regime-switching model) | `python3 exp_map.py 150`, `python3 exp_map.py 40` | `rev_map_T0_150.pkl`, `rev_map_T0_40.pkl` |
| Section 7: CSMA/CA retrying in the next slot | `python3 exp_csma_step.py` | printed only |
| Section 6.4: lookup table with 16-bit coordinates | `python3 exp_table16.py` | printed only |
| Section 7.4: cost of an energy probe (C_CCA from 0.4 to 1.25) | `python3 exp_probe_cost.py` | `rev_probe_cost.pkl` |

Each experiment script takes from a few seconds to several minutes on a laptop. All random numbers come from fixed seeds, so a rerun with the same NumPy version reproduces the stored results.

`exp_robust.py`, `exp_table16.py`, `rev_episodes.py` and Figs. 2–3 use the results of `exp_main.py`, and `exp_probe_cost.py` uses those of `exp_pareto.py`, so run these first when recomputing everything.

## Model at a glance

- Hidden state: delivery status x ∈ {not delivered, delivered} and interference regime z ∈ {good, moderate, bad}; one slot is 20 ms and the deadline is T = 75 slots (1.5 s).
- Actions: wait, energy probe (CCA/ED), retransmit, abandon.
- Observations: ACK or no ACK after a transmission; a low, medium or high energy reading after a probe. The ACK observation depends on the state transition, and a retransmitted copy of a delivered frame is acknowledged as the standard prescribes.
- Nominal parameters are those of Section 5 of the article (`make_model()` with default arguments).

## Changes since version 1

Version 1 holds the code of an earlier manuscript. Version 2 replaces it:

- the nearest-neighbour value iteration on a belief grid is replaced by α-vector PBVI, with an upper bound and a regime-revealing lower bound on the optimal cost;
- all policies are compared on common random numbers (50 000 episodes) with paired statistics;
- CSMA/CA is evaluated with every retry limit from 0 to 7, and a CSMA/CA variant that retries in the next slot is added;
- ablations are run as design–environment mismatches, together with a grid of channel parameters, 40 random environments and the map of Fig. 6;
- the nominal ACK probabilities follow exactly the frame-length law of the article (Section 5).

## License

MIT License, see `LICENSE`.

## Contact

Ivan S. Zhuk, Department of Applied Mathematics, National Technical University of Ukraine "Igor Sikorsky Kyiv Polytechnic Institute", zhuk.ivan@edu.kpi.ua
