"""Regenerate four figures with resolved overlaps, legends, and clean spacing.
Reads data strictly read-only from revision_predictive_20261212; writes only to
revision_nature_20261213/figures/.
"""
from pathlib import Path
import sys
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

SRC = Path(r'd:\Project\Python\Blackdoor\paper22\track1_circuit_budget_assurance\revision_predictive_20261212')
OUT_DIR = Path(r'd:\Project\Python\Blackdoor\paper22\track1_circuit_budget_assurance\revision_nature_20261213\figures')
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SRC / 'code'))
from analysis import loadall, TAB
from prospective import OUT

blue = '#155C91'
ink = '#142F49'
teal = '#08786E'
rust = '#B94F25'
slate = '#667985'
purple = '#7E5095'

mpl.rcParams.update({
    'font.size': 9,
    'axes.spines.right': False,
    'axes.spines.top': False,
    'axes.edgecolor': '#95A2AB',
    'text.color': ink,
    'axes.labelcolor': ink,
    'xtick.color': ink,
    'ytick.color': ink,
    'axes.titleweight': 'bold',
    'axes.titlesize': 10,
    'legend.frameon': False,
    'legend.fontsize': 8,
    'pdf.fonttype': 42,
    'font.family': 'DejaVu Sans',
    'axes.labelsize': 9,
})


def canvas(title1, title2, h=2.85, w=7.1, ratios=(1, 1)):
    f, (a, b) = plt.subplots(1, 2, figsize=(w, h), width_ratios=ratios)
    for ax, s in zip([a, b], [title1, title2]):
        ax.set_title(s, loc='left', pad=10)
        ax.tick_params(length=2.5)
        ax.set_axisbelow(True)
        ax.grid(axis='y', lw=0.55, color='#DDE4E7')
    return f, a, b


def save(f, name, rect=None):
    if rect is not None:
        f.tight_layout(pad=0.35, w_pad=1.75, rect=rect)
    else:
        f.tight_layout(pad=0.35, w_pad=1.75)
    f.savefig(OUT_DIR / f'{name}.pdf', bbox_inches='tight', pad_inches=0.05, metadata={'CreationDate': None})
    plt.close(f)


def main():
    v, z, r, m, df = loadall()

    # 1. contrast.pdf — move legend to unobstructed lower-right white space; show all 12 integer ticks
    f, a, b = canvas('a   Linear contrast retained in Z', 'b   Same Z counts, different tests', 3.00)
    q = df.sort_values('r1')
    x = np.arange(1, 13)
    a.vlines(x, q.r1, q.r2, color='#ADB8C0', lw=1.5, zorder=2)
    a.scatter(x, q.r2, color=teal, label='Singles + pairs', s=25, marker='s',
              edgecolor='white', lw=0.35, zorder=3)
    a.scatter(x, q.r1, color=blue, label='Singles', s=24, marker='o',
              edgecolor='white', lw=0.4, zorder=4)
    a.set(ylim=(-0.05, 1.07), xticks=np.arange(1, 13),
          xlabel='Circuit rank by single-site fraction', ylabel=r'$J_f\,/\,J$')
    a.tick_params(axis='x', labelsize=8.2)
    a.legend(loc='lower right', facecolor='white', frameon=True, framealpha=0.96,
             edgecolor='#DDE4E7', borderpad=0.45, handletextpad=0.45)

    zz = z.drop(columns=['rep', 'seed']).groupby(['case', 'B']).mean()
    labels = ['Singles', '+ pairs', 'Histogram', 'Energy', '9 bases']
    ix = np.arange(5)
    for k, offset, c, la in [('compile', -0.18, blue, 'Compilation'), ('phase', 0.18, rust, 'Phase')]:
        b.bar(ix + offset, zz.loc[k, 50][['single', 'parity', 'hist', 'energy', 'oa']],
              width=0.345, color=c, label=la)
    b.axvline(2.5, color=slate, linestyle=':', lw=1.0)
    b.axhline(0.05, ls='--', color=ink, lw=0.7)
    b.set_xticks(ix, labels, rotation=22, ha='right')
    b.set(ylim=(0, 1.17), ylabel='Rejection rate at 8,000 preparations',
          yticks=np.arange(0, 1.01, 0.25))
    b.legend(loc='upper center', ncol=2, columnspacing=0.9, handlelength=1.25, borderaxespad=0.15)
    save(f, 'contrast')

    # 2. allocation.pdf — horizontal dodge on Panel b error bars so they never overlap
    f, a, b = canvas('a   Reuse of compatible measurements', 'b   Input allocation at fixed total cost', 2.92)
    g = v[v.N == 80].groupby(['n', 'seed', 'method']).alt.mean().unstack()
    for i, n in enumerate([6, 8]):
        w = g.loc[n]
        xx = np.array([i * 2.6, i * 2.6 + 1])
        for u in w[['assigned', 'reuse']].to_numpy():
            a.plot(xx, u, marker='o', ms=3, color=slate, alpha=0.43, lw=0.86)
        a.plot(xx, w[['assigned', 'reuse']].mean(), color=blue, lw=2.25, marker='D', ms=5)
        a.text(xx.mean(), 1.044, f'{n} qubits', ha='center', weight='bold', fontsize=8.5)
    a.set(xticks=[0, 1, 2.6, 3.6], xticklabels=['Assigned', 'Reuse', 'Assigned', 'Reuse'],
          xlim=(-0.42, 4.02), ylim=(-0.04, 1.15), ylabel='Rejection rate under deviation')
    a.tick_params(axis='x', labelsize=8)

    w = v[v.n == 8].groupby(['method', 'N', 'seed']).alt.mean()
    base_x = np.array([0.0, 1.0, 2.0])
    for k, dx, c, marker, l in [('fixed', -0.055, blue, 'o', 'Independent'),
                                ('paired', +0.055, teal, 's', 'Paired')]:
        u = w.loc[k].unstack()
        b.errorbar(base_x + dx, u.mean(axis=1), yerr=2.201 * u.std(axis=1) / np.sqrt(12),
                   lw=1.85, marker=marker, ms=5, color=c, label=l, capsize=3.5)
    b.set(xticks=[0, 1, 2], xticklabels=['20 × 4,000', '40 × 2,000', '80 × 1,000'],
          xlim=(-0.28, 2.28), ylim=(0, 1.06),
          xlabel='Rows × shots per arm (8 qubits)', ylabel='Rejection rate under deviation')
    b.legend(loc='lower right', ncol=1)
    save(f, 'allocation')

    # 3. matching.pdf — slight horizontal dodge in Panel a so Known rates (×) and Cross-calibrated (□) separate cleanly
    f, a, b = canvas('a   No circuit change', 'b   Approximate compilation', 2.85)
    gr = r[r.p == 0.02].groupby(['mode', 'B'])[['null', 'alt']].mean()
    series = [
        ('raw', rust, 'o', '-', 'Raw', 0.0),
        ('known', slate, 'x', '--', 'Known rates', -0.045),
        ('bias', purple, '^', ':', 'Biased calibration', 0.0),
        ('cross', teal, 's', '-', 'Cross-calibrated', +0.045),
    ]
    for i, ax in enumerate([a, b]):
        for k, c, marker, ls, label, dx in series:
            x_pos = base_x + (dx if i == 0 else 0.0)
            ax.plot(x_pos, gr.loc[k].iloc[:, i], color=c, ls=ls, marker=marker,
                    ms=5.2 if marker != 'x' else 5.8,
                    mew=1.5 if marker == 'x' else 0.8,
                    lw=1.6, label=label, zorder=4 if marker == 'x' else 3)
        ax.set(xticks=[0, 1, 2], xticklabels=['8,000', '32,000', '160,000'],
               xlabel='Total preparations', xlim=(-0.18, 2.18), ylabel='Rejection rate')
    a.set(ylim=(-0.02, 1.06), yticks=[0, 0.25, 0.5, 0.75, 1])
    a.axhline(0.05, color=ink, ls='--', lw=0.75, zorder=1)
    b.set(ylim=(0.775, 1.025), yticks=[0.8, 0.85, 0.9, 0.95, 1.0])
    b.legend(loc='lower right', fontsize=8.1, handlelength=1.7, labelspacing=0.32)
    save(f, 'matching')

    # 4. breakeven.pdf — add shared legend, Above threshold label, softer alpha & breathing room at y=0,1
    s = pd.read_csv(OUT / 'selection.csv')
    s = s[(s.N == 80) & (s.case != 'omit')]
    f, a, b = canvas('a   Internal validation', 'b   Joint transfer shift', 3.22)
    for ax, k in [(a, 'test'), (b, 'stress')]:
        q = s[s.cohort == k]
        cost = 1.0 / q.paid
        xx = np.arange(0.001, 1.001, 0.001)
        ax.fill_between(xx, xx, 1.0, color='#E7F5EE', zorder=0)
        ax.plot(xx, xx, color=ink, lw=1.0, ls='--', zorder=2)
        for flag, c, marker in [(1, blue, 'o'), (0, rust, 'x')]:
            idx = q.correct == flag
            if flag == 1:
                ax.scatter(cost[idx], q.retention[idx], s=8, alpha=0.20,
                           marker=marker, color=c, lw=0.2, edgecolor='none', zorder=3)
            else:
                ax.scatter(cost[idx], q.retention[idx], s=12, alpha=0.50,
                           marker=marker, color=c, lw=0.65, zorder=4)
        ax.text(0.965, 0.11, 'Below threshold', ha='right', fontsize=8, color=ink,
                transform=ax.transAxes,
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.82, pad=1.5), zorder=5)
        ax.text(0.045, 0.855, 'Above threshold', ha='left', fontsize=8, color=ink,
                transform=ax.transAxes,
                bbox=dict(facecolor='#E7F5EE', edgecolor='none', alpha=0.88, pad=1.5), zorder=5)
        ax.set(xlim=(-0.02, 1.54), ylim=(-0.065, 1.08), xticks=[0, 0.3, 0.6, 0.9, 1.2, 1.5],
               xlabel='Required retention after pilot cost', ylabel='Selected signal fraction')

    handles = [
        Line2D([0], [0], marker='o', color='none', markerfacecolor=blue, markeredgecolor=blue,
               markersize=5.5, alpha=0.85, label='Correct sign'),
        Line2D([0], [0], marker='x', color='none', markeredgecolor=rust,
               markersize=6.0, markeredgewidth=1.4, label='Reversed sign'),
    ]
    f.legend(handles=handles, loc='upper center', ncol=2, frameon=False,
             fontsize=8.5, columnspacing=1.6, handletextpad=0.45, bbox_to_anchor=(0.5, 1.015))
    save(f, 'breakeven', rect=(0, 0, 1, 0.94))

    print('Regenerated contrast.pdf, allocation.pdf, matching.pdf, breakeven.pdf')


if __name__ == '__main__':
    main()
