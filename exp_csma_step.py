"""Sensitivity of the CSMA/CA baseline to its retry spacing.

IEEE Std 802.15.4-2024 (6.3.2.1, Table 8-36) delays a retry by random(2^BE - 1) unit
backoff periods of 320 us; with BE = macMinBe = 3 this is at most 2.24 ms, far below
one 20 ms model slot. The baseline of the paper waits 1-3 slots after a missing ACK;
the variant below retries in the next slot. Same 50 000-episode CRN as exp_main_X.py.

usage: python3 exp_csma_step.py"""
import wsn_rev as R


class CSMANextSlot(R.CSMAController):
    """CSMA/CA that retransmits in the slot right after a missing ACK."""
    def observe(self, u, y):
        if u == R.U_RTX:
            self.n_tx += 1


for X in (50.0, 200.0):
    k = R.Costs(abandon=X, noncom=X)
    env = R.make_model(costs=k)
    crn = R.draw_crn(env, 50000, seed=2026)
    for r in (3, 7):
        for name, ctrl in (('backoff 1-3 slots (paper)', R.CSMAController(r)),
                           ('retry in next slot', CSMANextSlot(r))):
            s = R.summarize(R.run(env, ctrl, crn), name, k)
            print(f"X={X:3.0f} r={r}  {name:26s} cost {s['cost']:6.3f}±{s['sem']:.3f}  host {s['host']:.2%}  "
                  f"S_bad {s['sbad']:.2%}  rtx {s['rtx']:.2f}  E {s['energy']:.2f}")
