"""Figures 1-6 of the paper, drawn from the stored experiment outputs (*.pkl in this folder).

usage: python3 make_figures.py            ->  fig1.pdf ... fig6.pdf
       python3 make_figures.py 2 4        ->  only Fig. 2 and Fig. 4

Fig. 1  bounds on the optimal cost              rev_convergence.pkl            (exp_convergence.py)
Fig. 2  policy on slices of the belief simplex  rev_sol_ref.pkl                (exp_main.py)
Fig. 3  three illustrative episodes             rev_sol_ref.pkl                (rev_episodes.py)
Fig. 4  delivery-energy trade-off               rev_pareto_*.pkl               (exp_pareto.py)
Fig. 5  grid of channel parameters              rev_grid.pkl                   (exp_grid.py)
Fig. 6  value of the regime-switching model     rev_map_T0_150.pkl, _40.pkl    (exp_map.py)
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

HERE = Path(__file__).resolve().parent   # experiment outputs (*.pkl) live next to this script
sys.path.insert(0, str(HERE))
import wsn_rev as R


def pareto():
    """Merge the three outputs of exp_pareto.py (PBVI over X; CSMA/CA and Heuristic-CCA over r)."""
    lo = pickle.load(open(HERE / 'rev_pareto_pbvi_20_100.pkl', 'rb'))
    hi = pickle.load(open(HERE / 'rev_pareto_pbvi_150_500.pkl', 'rb'))
    base = pickle.load(open(HERE / 'rev_pareto_base.pkl', 'rb'))
    return {'pbvi': lo['pbvi'] + hi['pbvi'], 'ideal': lo['ideal'] + hi['ideal'],
            'csma': base['csma'], 'heur': base['heur']}


# categorical slots 1-4 (validated light palette) + text inks
C1, C2, C3, C4 = '#257de0', '#f47230', '#00b894', '#f2a600'
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({
    # one type ladder for all figures of the paper: 9 pt titles and axis labels, 7 pt ticks, legends and notes
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'axes.titleweight': 'normal', 'axes.titlelocation': 'left',
    'legend.fontsize': 7, 'legend.frameon': False, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.edgecolor': '#1f2933', 'axes.labelcolor': INK, 'xtick.color': '#1f2933', 'ytick.color': '#1f2933',
    'xtick.direction': 'out', 'ytick.direction': 'out',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False,
    'lines.linewidth': 1.6, 'savefig.dpi': 400, 'savefig.bbox': 'tight', 'font.family': 'DejaVu Sans',
    'pdf.fonttype': 42, 'ps.fonttype': 42})


def letter(ax, s, dx=-0.14):
    """Bold panel letter outside the top-left corner of the axes."""
    ax.text(dx, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='right')


def fig_bounds(path='fig1.pdf'):
    """Fig. 1: bounds on the optimal cost versus the number of belief support points."""
    d = pickle.load(open(HERE / 'rev_convergence.pkl', 'rb'))
    conv = np.array([c[:4] for c in d['conv']])
    N, U0, mc, sem = conv.T
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    ax.plot(N, U0, '-s', color=C1, ms=4.5, label=r'upper bound $U_0(b_0)$')
    ax.errorbar(N, mc, yerr=sem, fmt='o', color=C2, ms=4.5, capsize=2.5, lw=1.2,
                label=r'Monte Carlo cost of the policy ($\pm$1 SEM)')
    ax.axhline(d['lb_z'], color=C3, lw=1.6, ls='--', label=r'lower bound $V_{\mathrm{lo}}(b_0)$')
    ax.set_xscale('log')
    ax.set_xlabel(r'number of belief support points $N_{\mathrm{beliefs}}$')
    ax.set_ylabel('expected episode cost')
    ax.set_ylim(17.0, 19.5)
    ax.legend(loc='center right', frameon=False)
    ax.set_ylim(17.2, 19.3)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_pareto(path='fig4.pdf'):
    """Fig. 4: delivery versus energy and harmful retransmissions versus delivery."""
    P = pareto()
    get = lambda key, f: np.array([f(s) for _, s in P[key]])
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3))
    series = [('pbvi', 'PBVI (sweep of $X$)', C1, 's'),
              ('csma', 'CSMA/CA (macMaxFrameRetries 0-7)', C2, 'o'),
              ('heur', 'Heuristic-CCA (retry limit 0-7)', C3, '^'),
              ('ideal', 'ideal-ACK POMDP (sweep of $X$)', C4, 'D')]
    for key, lab, col, mk in series:
        host = 100 * get(key, lambda s: s['host'])
        E = get(key, lambda s: s['energy'])
        sb = 100 * get(key, lambda s: s['sbad'])
        o = np.argsort(E)
        axs[0].plot(E[o], host[o], '-', marker=mk, color=col, ms=4, lw=1.4, label=lab)
        o2 = np.argsort(host); o2 = o2[host[o2] >= 88]
        axs[1].plot(host[o2], sb[o2], '-', marker=mk, color=col, ms=4, lw=1.4)
    for r, s in P['csma']:
        if r in (0, 3, 7):
            axs[0].annotate(f'r={r}', (s['energy'], 100 * s['host']), textcoords='offset points',
                            xytext=(6, -10), color=INK2, fontsize=7)
    for X, s in P['pbvi']:
        off = {50: (-32, 2), 100: (-36, 3), 500: (-14, 7)}
        if X in off:
            axs[0].annotate(f'X={X:g}', (s['energy'], 100 * s['host']), textcoords='offset points',
                            xytext=off[X], color=INK2, fontsize=7)
    axs[0].set_xlabel(r'transceiver energy per episode $\overline{E}$')
    axs[0].set_ylabel(r'host delivery ratio $P_{\mathrm{host}}$ (%)')
    axs[0].set_title('delivery vs. energy'); letter(axs[0], 'a')
    axs[0].set_ylim(75, 100.5)
    axs[1].set_xlabel(r'host delivery ratio $P_{\mathrm{host}}$ (%)')
    axs[1].set_ylabel('episodes with a harmful\nretransmission (%)')
    axs[1].set_title('harmful retransmissions vs. delivery'); letter(axs[1], 'b', dx=-0.2)
    axs[1].set_xlim(88, 100.2)
    fig.legend(loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig(path); plt.close(fig)


def fig_grid(path='fig5.pdf'):
    """Fig. 5: relative cost differences over the grid of channel parameters."""
    G = pickle.load(open(HERE / 'rev_grid.pkl', 'rb'))
    Tz = sorted({g['Tz2'] for g in G}); P1 = sorted({g['p1'] for g in G})
    panels = [('csma3', 'a', 'gain over CSMA/CA, 3 retries (default)'),
              ('csma7', 'b', 'gain over CSMA/CA, 7 retries (maximum)'),
              ('ideal', 'c', 'loss of the ideal-ACK model (A1)'),
              ('static', 'd', 'loss of the static-regime model (A3)')]
    cmap = LinearSegmentedColormap.from_list('blue', ['#f2f7fd', '#9dc8f7', '#338ced', '#1757ac', '#0e3d7e'])
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
    for ax, (key, L, title) in zip(axs.ravel(), panels):
        M = np.zeros((len(Tz), len(P1)))
        for g in G:
            M[Tz.index(g['Tz2']), P1.index(g['p1'])] = 100 * g['paired'][key][1]
        vmax = max(5.0, np.ceil(M.max() / 5) * 5)
        im = ax.imshow(M, cmap=cmap, vmin=0, vmax=vmax, aspect='auto', origin='lower')
        for i in range(len(Tz)):
            for j in range(len(P1)):
                ax.text(j, i, f'{abs(M[i, j]) if round(M[i, j]) == 0 else M[i, j]:.0f}', ha='center', va='center', fontsize=7,
                        color='white' if M[i, j] > 0.55 * vmax else INK)
        ax.set_xticks(range(len(P1)), [f'{p:.2f}' for p in P1])
        ax.set_yticks(range(len(Tz)), [f'{t}' for t in Tz])
        ax.set_xlabel(r'$p(z_1)$'); ax.set_ylabel(r'$T_{z_2}$ (slots)')
        ax.set_title(title); letter(ax, L)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label('% of cost', fontsize=7)
        cb.ax.tick_params(labelsize=7)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)



# ---------------------------------------------------------------------------
# Figs. 2, 3 and 6 use a slightly different type ladder (9 / 8 / 7 pt) and
# panel letters placed to the left of the panel edge.
STYLE_B = {
    'font.family': 'sans-serif', 'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
    'legend.fontsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.linewidth': 0.6,
    'xtick.direction': 'out', 'ytick.direction': 'out', 'xtick.major.size': 3, 'ytick.major.size': 3,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.spines.left': True, 'axes.spines.bottom': True, 'axes.grid': False, 'legend.frameon': False,
    'savefig.dpi': 400, 'savefig.bbox': 'tight', 'axes.titleweight': 'normal', 'axes.titlelocation': 'left',
    'axes.labelweight': 'normal', 'lines.linewidth': 1.5, 'patch.linewidth': 0.6,
    'pdf.fonttype': 42, 'ps.fonttype': 42}


def letter_b(ax, s, dx=-0.18, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontweight='bold', fontsize=10, va='bottom', ha='left')


ACT_COL = {R.U_WAIT: '#d7dee8', R.U_CCA: '#f2a600', R.U_RTX: '#257de0', R.U_ABT: '#4a525c'}
ACT_NAME = {R.U_WAIT: 'wait', R.U_CCA: 'energy probe (CCA)', R.U_RTX: 'retransmit', R.U_ABT: 'stop (abandon)'}


def fig_policy(path='fig2.pdf', t_plot=37, betas=(0.0, 0.1, 0.3), n=90):
    """Fig. 2: action of the policy on slices of the belief simplex at slot t_plot.
    The belief is b(x, z) = [1 - beta, beta]_x * q(z); q runs over the triangle."""
    sol = pickle.load(open(HERE / 'rev_sol_ref.pkl', 'rb'))
    m = sol.model
    pi_inf = R.stationary(m.Pi)
    P = np.array([(i / n, j / n, (n - i - j) / n) for i in range(n + 1) for j in range(n + 1 - i)])
    xy = lambda q: (q[..., 1] + 0.5 * q[..., 2], np.sqrt(3) / 2 * q[..., 2])
    x, y = xy(P)
    tri = mtri.Triangulation(x, y)
    cent = P[tri.triangles].mean(axis=1)

    def action(q, beta, t):
        b = np.zeros((R.NX, R.NZ)); b[R.X_NOT] = (1 - beta) * q; b[R.X_DONE] = beta * q
        return int(np.argmin(sol.q_values(b.ravel(), t)))

    cmap = ListedColormap([ACT_COL[u] for u in range(4)])
    with plt.rc_context(STYLE_B):
        fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.45))
        for ax, beta, L in zip(axs, betas, 'abc'):
            a = np.array([action(q, beta, t_plot) for q in cent])
            ax.tripcolor(tri, facecolors=a.astype(float), cmap=cmap, vmin=-0.5, vmax=3.5, edgecolors='face', lw=0.15)
            ax.plot([0, 1, 0.5, 0], [0, 0, np.sqrt(3) / 2, 0], color='#1f2933', lw=0.8)
            ax.text(-0.02, -0.04, '$z_0$\ngood', ha='right', va='top', fontsize=7)
            ax.text(1.02, -0.04, '$z_1$\nmoderate', ha='left', va='top', fontsize=7)
            ax.text(0.5, np.sqrt(3) / 2 + 0.03, '$z_2$ bad', ha='center', va='bottom', fontsize=7)
            px, py = xy(pi_inf)
            ax.plot(px, py, 'o', ms=3.5, mfc='white', mec='#1f2933', mew=0.8)
            ax.set_title(f'$\\beta$ = P(delivered) = {beta:g}', loc='center')
            ax.set_xlim(-0.22, 1.22); ax.set_ylim(-0.2, np.sqrt(3) / 2 + 0.12); ax.set_aspect('equal'); ax.axis('off')
            letter_b(ax, L, dx=0.0, dy=1.0)
        fig.legend(handles=[Patch(facecolor=ACT_COL[u], edgecolor='#9aa0a6', lw=0.4, label=ACT_NAME[u]) for u in range(4)]
                   + [Line2D([], [], ls='', marker='o', ms=3.5, mfc='white', mec='#1f2933', label='stationary regime mix')],
                   loc='lower center', ncol=5, fontsize=7, bbox_to_anchor=(0.5, 0.0), handlelength=1.2, columnspacing=1.2)
        fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=0.5)
        fig.savefig(path); plt.close(fig)


def fig_episodes(path='fig3.pdf'):
    """Fig. 3: three episodes of the policy on prescribed regime paths (rev_episodes.py)."""
    import rev_episodes as E
    SC = E.scenarios()
    T = E.M.T
    with plt.rc_context(STYLE_B):
        fig = plt.figure(figsize=(7.2, 5.6))
        gs = fig.add_gridspec(8, 1, height_ratios=[0.12, 1, 0.42, 0.12, 1, 0.42, 0.12, 1], hspace=0.08)
        axes = []
        for i, k in enumerate('abc'):
            title, z, rec = SC[k]
            axs = fig.add_subplot(gs[3 * i]); axb = fig.add_subplot(gs[3 * i + 1], sharex=axs)
            axes.append(axb)
            for t, u in enumerate(rec['u']):
                axs.add_patch(Rectangle((t, 0), 1, 1, facecolor=ACT_COL[u], edgecolor='white', lw=0.3))
            axs.set_ylim(0, 1); axs.set_yticks([]); axs.tick_params(labelbottom=False, length=0)
            for s in axs.spines.values():
                s.set_visible(False)
            axs.set_title(title, loc='left', pad=3)
            letter_b(axs, k, dx=-0.07, dy=1.2)
            zz = np.array(z[:T + 1])
            for t in range(T):
                if zz[t] == 2:
                    axb.axvspan(t, t + 1, color='#eceff3', lw=0)
            tt = np.arange(len(rec['beta']))
            axb.step(tt, rec['beta'], where='post', color='#1f2933', lw=1.4)
            axb.step(tt, rec['q'][:, 2], where='post', color='#c4561c', lw=1.2, ls=(0, (4, 2)))
            for t, (u, y) in enumerate(zip(rec['u'], rec['y'])):
                if u == R.U_RTX and y == R.Y_ACK:
                    axb.plot(t + 0.5, 1.0, marker='*', ms=7, color='#257de0', mec='white', mew=0.4, zorder=5, clip_on=False)
                if u == R.U_RTX and y == R.Y_ANR:
                    axb.plot(t + 0.5, 1.0, marker='x', ms=5, color='#257de0', mew=1.2, zorder=5, clip_on=False)
            axb.set_xlim(0, T + 1); axb.set_ylim(-0.03, 1.05)
            axb.set_yticks([0, 0.5, 1]); axb.set_ylabel('probability')
            axb.axvline(T, color='#9aa0a6', lw=0.8, ls=':')
            if i < 2:
                axb.tick_params(labelbottom=False)
            else:
                axb.set_xlabel('slot t (20 ms each)')
        axes[0].text(T - 0.5, 0.5, 'deadline', rotation=90, ha='right', va='center', fontsize=7, color='#6b7280')
        handles = ([Patch(facecolor=ACT_COL[u], label=ACT_NAME[u]) for u in (R.U_WAIT, R.U_CCA, R.U_RTX, R.U_ABT)]
                   + [Line2D([], [], color='#1f2933', lw=1.4, label='P(frame delivered)'),
                      Line2D([], [], color='#c4561c', lw=1.2, ls=(0, (4, 2)), label='P(bad regime)'),
                      Patch(facecolor='#eceff3', label='true regime bad'),
                      Line2D([], [], ls='', marker='*', ms=7, color='#257de0', label='ACK received'),
                      Line2D([], [], ls='', marker='x', ms=5, mew=1.2, color='#257de0', label='no ACK')])
        fig.legend(handles=handles, loc='lower center', ncol=5, fontsize=7, bbox_to_anchor=(0.5, -0.005),
                   handlelength=1.6, columnspacing=1.0)
        fig.subplots_adjust(left=0.09, right=0.99, top=0.95, bottom=0.165)
        fig.savefig(path); plt.close(fig)


def fig_map(path='fig6.pdf'):
    """Fig. 6: loss of the static-regime design in the true switching environment (exp_map.py)."""
    maps = {T0: pickle.load(open(HERE / f'rev_map_T0_{T0}.pkl', 'rb')) for T0 in (150, 40)}
    XS = [20, 50, 100, 200]; TZ = [20, 50, 100, 200, 300, 500, 1000]

    def grid(recs, key, tkey):
        M = np.full((len(XS), len(TZ)), np.nan); Tm = np.full_like(M, np.nan)
        for r in recs:
            i, j = XS.index(r['X']), TZ.index(r['Tz2'])
            M[i, j] = 100 * r[key]; Tm[i, j] = r[tkey]
        return M, Tm

    cmap = LinearSegmentedColormap.from_list('blue', ['#f2f7fd', '#9dc8f7', '#338ced', '#1757ac', '#0e3d7e'])
    vmax = {0: 20, 1: 70}
    x_dl = 1 + np.log(75 / 50) / np.log(2)          # deadline (75 slots) on the log-spaced column axis
    rowname = {150: 'sparse interference\n(clear spells 3 s)', 40: 'dense interference\n(clear spells 0.8 s)'}
    with plt.rc_context(STYLE_B):
        fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.0), sharex=True, sharey=True)
        for r, T0 in enumerate((150, 40)):
            for c, (key, tkey) in enumerate((('d_rel', 't'), ('bad_rel', 'bad_t'))):
                ax = axs[r, c]
                M, Tm = grid(maps[T0], key, tkey)
                im = ax.imshow(np.clip(M, 0, None), cmap=cmap, vmin=0, vmax=vmax[c], aspect='auto', origin='lower')
                for i in range(len(XS)):
                    for j in range(len(TZ)):
                        v = M[i, j]
                        txt = f'{v:.0f}' if abs(v) >= 9.5 else f'{v:.1f}'
                        if txt in ('-0.0', '0.0'):
                            txt = '0'
                        sig = abs(Tm[i, j]) >= 2
                        dark = np.clip(v, 0, None) / vmax[c] > 0.55
                        ax.text(j, i, txt, ha='center', va='center', fontsize=7,
                                color=('white' if dark else '#1f2933') if sig else '#9aa0a6')
                ax.set_xticks(range(len(TZ))); ax.set_xticklabels([f'{t}\n{t*0.02:g} s' for t in TZ])
                ax.set_yticks(range(len(XS))); ax.set_yticklabels([str(x) for x in XS])
                ax.tick_params(length=0)
                for s in ax.spines.values():
                    s.set_visible(False)
                ax.axvline(x_dl, color='#f47230', lw=1.0, ls=(0, (3, 2)))
                if r == 0:
                    ax.set_title('average over all episodes' if c == 0 else 'episodes that start inside a burst', loc='left', pad=13)
                    ax.text(x_dl, 3.56, 'deadline 1.5 s', color='#c4561c', fontsize=7, va='bottom', ha='center', clip_on=False)
                if c == 0:
                    ax.set_ylabel(f'{rowname[T0]}\n\nstakes X')
                if r == 1:
                    ax.set_xlabel('mean burst length $T_{z_2}$ (slots, seconds)')
                cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
                cb.ax.tick_params(length=2); cb.outline.set_visible(False)
                cb.set_label('loss without the\nswitching model, %' if c == 1 else '%')
                letter_b(ax, 'abcd'[2 * r + c], dx=-0.12 if c else -0.30)
        fig.tight_layout(h_pad=1.0, w_pad=0.6)
        fig.savefig(path); plt.close(fig)


if __name__ == '__main__':
    which = sys.argv[1:] or ['1', '2', '3', '4', '5', '6']
    make = {'1': fig_bounds, '2': fig_policy, '3': fig_episodes, '4': fig_pareto, '5': fig_grid, '6': fig_map}
    for w in which:
        make[w]()
        print(f'fig{w}.pdf written')
