"""LaTeX tables of the revised paper, written from the experiment outputs.

  tab_main : two operating points (X = 50, X = 200), PBVI, ablations A1-A4, baselines
  tab_cbad : sensitivity to C_bad (variant 2: C_bad = 0, 50, 100, 500) with CSMA/CA r = 2-4

usage: python3 make_tables.py  ->  tables_rev.tex"""
import pickle
from pathlib import Path

HERE = Path(__file__).resolve().parent
main = {50: pickle.load(open(HERE / 'rev_main.pkl', 'rb')),
        200: pickle.load(open(HERE / 'rev_main_X200.pkl', 'rb'))}
cbad = {50: pickle.load(open(HERE / 'rev_cbad_X50.pkl', 'rb')),
        200: pickle.load(open(HERE / 'rev_cbad_X200.pkl', 'rb'))}

NAMES = ['PBVI (joint model)', 'PBVI, lookup table (500 points)',
         'A1: ideal ACK', 'A2: $C_{\\mathrm{bad}} = 0$',
         'A3: static regime', 'A4: QMDP',
         'CSMA/CA, $r = 3$', 'CSMA/CA, $r = 7$',
         'Heuristic-CCA, $r = 7$']


def pct(v, nd=1):
    return f'{100 * v:.{nd}f}'


def tab_main():
    rows = []
    for k, name in enumerate(NAMES):
        cells = [name]
        for X in (50, 200):
            s, d, rel, tp = main[X]['rows'][k]
            dc = '---' if k == 0 else (f'{100 * rel:+.1f}' if abs(100 * rel) >= 0.05 else '0.0')
            cells += [f"{s['cost']:.2f}", dc, pct(s['host']), pct(s['sbad'], 2), f"{s['energy']:.2f}"]
        rows.append(' & '.join(cells) + ' \\\\')
        if k in (1, 5):
            rows.append('\\midrule')
    head = ('\\begin{table*}[t]\n\\centering\n\\small\n'
            '\\caption{Performance at two operating points ($50\\,000$ episodes on common random numbers; '
            '$\\Delta c = (\\bar c - \\bar c_{\\mathrm{PBVI}})/\\bar c$). '
            'A1--A4: the policy is designed on a simplified model and executed in the true model; '
            '$r$ = \\texttt{macMaxFrameRetries}.}\\label{tab:main}\n'
            '\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l rrrrr rrrrr@{}}\n\\toprule\n'
            ' & \\multicolumn{5}{c}{$X = 50$} & \\multicolumn{5}{c}{$X = 200$} \\\\\n'
            '\\cmidrule(lr){2-6}\\cmidrule(l){7-11}\n'
            'Policy & $\\bar c$ & $\\Delta c$, \\% & $P_{\\mathrm{host}}$, \\% & $S_{\\mathrm{bad}}$, \\% & $\\bar E$'
            ' & $\\bar c$ & $\\Delta c$, \\% & $P_{\\mathrm{host}}$, \\% & $S_{\\mathrm{bad}}$, \\% & $\\bar E$ \\\\\n\\midrule\n')
    tail = '\\bottomrule\n\\end{tabular*}\n\\end{table*}\n'
    return head + '\n'.join(rows) + '\n' + tail


def tab_cbad():
    pick = (0.0, 50.0, 100.0, 500.0)
    rows = []
    for cb in pick:
        cells = [f'PBVI, $C_{{\\mathrm{{bad}}}} = {cb:g}$' + (' (nominal)' if cb == 50 else '')]
        for X in (50, 200):
            s = [r for r in cbad[X] if r.get('C_bad') == cb][0]
            cells += [pct(s['host']), pct(s['sbad'], 2), f"{s['energy']:.2f}"]
        rows.append(' & '.join(cells) + ' \\\\')
    rows.append('\\midrule')
    for r in (2, 3, 4):
        s = [q for q in cbad[50] if q.get('r') == r][0]          # CSMA/CA does not depend on X
        trip = f'{pct(s["host"])} & {pct(s["sbad"], 2)} & {s["energy"]:.2f}'
        rows.append(f'CSMA/CA, $r = {r}$ & {trip} & {trip} \\\\')
    head = ('\\begin{table*}[t]\n\\centering\n\\small\n'
            '\\caption{Sensitivity to the harmful-retransmission penalty $C_{\\mathrm{bad}}$ '
            '($50\\,000$ episodes on common random numbers). CSMA/CA does not depend on $X$; its rows are repeated for comparison, '
            '$r$ = \\texttt{macMaxFrameRetries}.}\\label{tab:cbad}\n'
            '\\begin{tabular*}{0.75\\textwidth}{@{\\extracolsep{\\fill}}l rrr rrr@{}}\n\\toprule\n'
            ' & \\multicolumn{3}{c}{$X = 50$} & \\multicolumn{3}{c}{$X = 200$} \\\\\n'
            '\\cmidrule(lr){2-4}\\cmidrule(l){5-7}\n'
            'Policy & $P_{\\mathrm{host}}$, \\% & $S_{\\mathrm{bad}}$, \\% & $\\bar E$ & $P_{\\mathrm{host}}$, \\% & '
            '$S_{\\mathrm{bad}}$, \\% & $\\bar E$ \\\\\n\\midrule\n')
    tail = '\\bottomrule\n\\end{tabular*}\n\\end{table*}\n'
    return head + '\n'.join(rows) + '\n' + tail


if __name__ == '__main__':
    out = HERE / 'tables_rev.tex'
    out.write_text(tab_main() + '\n' + tab_cbad())
    print(out.read_text())
