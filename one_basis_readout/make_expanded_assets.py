"""Generate publication-grade vector figures (mechanisms.pdf, landscape.pdf)
and main-text LaTeX tables (strata_main.tex, bounds_main.tex, deploy_main.tex)."""
import csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE = Path(r"d:\Project\Python\Blackdoor\paper22\track1_circuit_budget_assurance")
STUDY = BASE / "readout_full_20261219" / "work" / "Analysis" / "study"
REV_CHK = BASE / "readout_full_20261219" / "checks"
LOC_CHK = BASE / "readout_qst_20261218" / "checks"
FDIR = BASE / "readout_qst_20261218" / "source" / "figures"
TDIR = BASE / "readout_qst_20261218" / "source" / "tables"

def load_csv(p):
    with p.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))

rates = {(r['family'], int(r['m']), r['action']): float(r['power']) for r in load_csv(REV_CHK / 'rates.csv')}
sameh = {(r['family'], int(r['m']), r['contrast']): r for r in load_csv(LOC_CHK / 'same_record_histogram.csv')}
strata = {(r['family'], int(r['m']), r['stratum']): r for r in load_csv(STUDY / 'article' / 'strata.csv')}
canc = load_csv(LOC_CHK / 'cancellation_diagnostic.csv')
mix = load_csv(REV_CHK / 'mixture.csv')
bounds = {(r['family'], int(r['m']), r['set']): r for r in load_csv(STUDY / 'results' / 'bounds.csv')}
wbounds = {(r['family'], int(r['m']), r['broad'], r['set']): r for r in load_csv(STUDY / 'results' / 'wide_bounds.csv')}
contr = {(r['family'], int(r['m']), r['contrast']): r for r in load_csv(REV_CHK / 'contrasts.csv')}

mpl.rcParams.update({
    'pdf.fonttype': 42,
    'font.family': 'DejaVu Sans',
    'font.size': 8.2,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.edgecolor': '#8396a4',
    'text.color': '#172f45',
    'axes.labelcolor': '#172f45',
    'xtick.color': '#315061',
    'ytick.color': '#19374a',
})
blue = '#194f7a'
teal = '#00786b'
rust = '#be5326'
slate = '#5c7688'

# ==============================================================================
# FIGURE 2: mechanisms.pdf (Panel a: Studentised vs Unstandardised; Panel b: Strata)
# ==============================================================================
fig = plt.figure(figsize=(7.0, 3.25))
ax1 = fig.add_axes([0.135, 0.16, 0.305, 0.62])
ax2 = fig.add_axes([0.625, 0.16, 0.350, 0.62])

fig.text(0.015, 0.91, 'a', weight='bold', fontsize=11)
fig.text(0.042, 0.91, 'Standardised vs. 64-cell tests (m = 20)', weight='bold', fontsize=8.8)
fig.text(0.485, 0.91, 'b', weight='bold', fontsize=11)
fig.text(0.512, 0.91, 'Rescue by invariance stratum (m = 20)', weight='bold', fontsize=8.8)

# Panel a: 6 statistics on identical confirmation records at m=20 for CX and CZ
stat_labels = ['$F$ (1-sided)', '$J_1$ (1 parity)', '$U_{21}$ (raw 21)', '$J_{21}$ (stud. 21)', '$H_{63}$ (64-cell)', '$J_{63}$ (stud. 63)']
cx_vals = [
    rates['CX', 20, 'F'],
    rates['CX', 20, 'J1'],
    float(sameh['CX', 20, 'H63-U21']['U21']),
    rates['CX', 20, 'J21'],
    float(sameh['CX', 20, 'J63-H63']['H63']),
    rates['CX', 20, 'J63'],
]
cz_vals = [
    rates['CZ', 20, 'F'],
    rates['CZ', 20, 'J1'],
    float(sameh['CZ', 20, 'H63-U21']['U21']),
    rates['CZ', 20, 'J21'],
    float(sameh['CZ', 20, 'J63-H63']['H63']),
    rates['CZ', 20, 'J63'],
]
y_pos = np.arange(len(stat_labels))[::-1]
ax1.spines['left'].set_visible(False)
ax1.set_yticks(y_pos, stat_labels, fontsize=7.8)
ax1.tick_params(axis='y', length=0, pad=4)
ax1.set_xlim(45, 103)
ax1.set_xticks([50, 65, 80, 95])
ax1.grid(axis='x', color='#d5e0e5', linewidth=0.55)
ax1.set_axisbelow(True)
ax1.set_xlabel('Detection rate (%)')

for i, y in enumerate(y_pos):
    ax1.plot(cx_vals[i], y + 0.15, marker='o', ms=4.8, color=blue, zorder=4)
    ax1.plot(cz_vals[i], y - 0.15, marker='s', ms=4.6, color=rust, mfc='white', mew=1.2, zorder=4)
    ax1.text(cx_vals[i] + 1.1, y + 0.16, f'{cx_vals[i]:.1f}', va='center', ha='left', fontsize=6.9, color=blue, weight='bold')
    ax1.text(cz_vals[i] + 1.1, y - 0.18, f'{cz_vals[i]:.1f}', va='center', ha='left', fontsize=6.9, color=rust)

leg1 = [
    Line2D([0], [0], color=blue, marker='o', lw=0, ms=4.8, label='CX chains'),
    Line2D([0], [0], color=rust, marker='s', mfc='white', mew=1.2, lw=0, ms=4.6, label='CZ ladders'),
]
ax1.legend(handles=leg1, frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.48, 1.14),
           fontsize=7.5, columnspacing=1.1, handletextpad=0.25)

# Panel b: Stratum breakdown at m=20 (CX & CZ for parity_only, sensitive, basis)
stratum_rows = [
    ('chain', 'basis', 'CX: blind basis ($r=0$)'),
    ('ladder', 'basis', 'CZ: blind basis ($r=0$)'),
    ('chain', 'parity_only', 'CX: blind $k$, $r\\geq 1$'),
    ('ladder', 'parity_only', 'CZ: blind $k$, $r\\geq 1$'),
    ('chain', 'sensitive', 'CX: responsive $k$'),
    ('ladder', 'sensitive', 'CZ: responsive $k$'),
]
y2 = np.arange(len(stratum_rows))[::-1]
ax2.spines['left'].set_visible(False)
ax2.set_yticks(y2, [r[2] for r in stratum_rows], fontsize=7.8)
ax2.tick_params(axis='y', length=0, pad=4)
ax2.set_xlim(0, 105)
ax2.set_xticks([0, 20, 40, 60, 80, 100])
ax2.axvline(5.0, color='#385464', lw=0.85, ls='--', zorder=1)
ax2.grid(axis='x', color='#d5e0e5', linewidth=0.55)
ax2.set_axisbelow(True)
ax2.set_xlabel('Detection / rejection rate (%)')

for idx_r, (fam_key, st_key, _) in enumerate(stratum_rows):
    yv = y2[idx_r]
    sr = strata[fam_key, 20, st_key]
    v1, v21, v63 = float(sr['J1']), float(sr['J21']), float(sr['J63'])
    ax2.plot([min(v1, v21, v63), max(v1, v21, v63)], [yv, yv], color='#aac0cc', lw=1.5, zorder=2)
    for val, lo_k, hi_k, col, mk in [
        (v1, 'J1lo', 'J1hi', rust, 's'),
        (v21, 'J21lo', 'J21hi', teal, 'o'),
        (v63, 'J63lo', 'J63hi', blue, 'D'),
    ]:
        lo_v, hi_v = float(sr[lo_k]), float(sr[hi_k])
        ax2.errorbar(val, yv, xerr=[[max(0, val - lo_v)], [max(0, hi_v - val)]],
                     color=col, marker=mk, ms=4.5, mfc='white' if mk == 's' else col,
                     mew=1.1, lw=1.2, capsize=2.3, zorder=4)

leg2 = [
    Line2D([0], [0], color=rust, marker='s', mfc='white', mew=1.1, lw=0, ms=4.6, label='$J_1$ (1 parity)'),
    Line2D([0], [0], color=teal, marker='o', lw=0, ms=4.6, label='$J_{21}$ (low-order)'),
    Line2D([0], [0], color=blue, marker='D', lw=0, ms=4.4, label='$J_{63}$ (all 63)'),
]
ax2.legend(handles=leg2, frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.48, 1.14),
           fontsize=7.4, columnspacing=0.8, handletextpad=0.25)

fig.savefig(FDIR / 'mechanisms.pdf', metadata={'CreationDate': None, 'ModDate': None})
fig.savefig(LOC_CHK / 'mechanisms_preview.png', dpi=200)
plt.close(fig)

# ==============================================================================
# FIGURE 4: landscape.pdf (Panel a: 15-basis blind-spot map; Panel b: Mixture sensitivity)
# ==============================================================================
fig = plt.figure(figsize=(7.0, 3.95))
ax_a = fig.add_axes([0.115, 0.13, 0.305, 0.68])
ax_b1 = fig.add_axes([0.555, 0.51, 0.415, 0.30])
ax_b2 = fig.add_axes([0.555, 0.13, 0.415, 0.30])

fig.text(0.015, 0.925, 'a', weight='bold', fontsize=11)
fig.text(0.042, 0.925, 'Whole-basis blind rate ($r=0$)', weight='bold', fontsize=9.0)
fig.text(0.465, 0.925, 'b', weight='bold', fontsize=11)
fig.text(0.492, 0.925, 'Fault-class contrasts ($m=20$, percentage points)', weight='bold', fontsize=9.0)

bases = 'ZZZZZZ ZZXXXX ZZYYYY XXZZXX XXXXYY XXYYZZ YYZZYY YYXXZZ YYYYXX ZXZXZX ZYZYZY XZXZXZ XYXYXY YZYZYZ YXYXYX'.split()
cx_b = np.array([5, 4, 1, 4, 0, 1, 1, 1, 0, 0, 0, 6, 0, 0, 0]) / 25.0 * 100.0
cz_b = np.array([0, 9, 0, 8, 6, 5, 3, 2, 5, 4, 9, 3, 3, 12, 4]) / 35.0 * 100.0
yb = np.arange(len(bases))[::-1]

ax_a.spines['left'].set_visible(False)
ax_a.set_yticks(yb, bases, fontfamily='monospace', fontsize=7.6)
ax_a.tick_params(axis='y', length=0, pad=4)
ax_a.set_xlim(-1.5, 37.5)
ax_a.set_xticks([0, 10, 20, 30])
ax_a.grid(axis='x', color='#d5e0e5', linewidth=0.55)
ax_a.set_axisbelow(True)
ax_a.set_xlabel('Blind templates (%)')
ax_a.axvline(23 / 375 * 100, color=blue, lw=0.85, ls=':', alpha=0.85)
ax_a.axvline(73 / 525 * 100, color=rust, lw=0.85, ls='--', alpha=0.85)

for i, yv in enumerate(yb):
    ax_a.barh(yv + 0.16, cx_b[i], height=0.28, color=blue, alpha=0.88)
    ax_a.barh(yv - 0.16, cz_b[i], height=0.28, color=rust, alpha=0.82)

leg_a = [
    Line2D([0], [0], color=blue, lw=4, label='CX (mean 6.1%)'),
    Line2D([0], [0], color=rust, lw=4, label='CZ (mean 13.9%)'),
]
ax_a.legend(handles=leg_a, frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.48, 1.13),
            fontsize=7.1, columnspacing=0.8, handlelength=0.9, handletextpad=0.3)

# Panel b: CX (top) and CZ (bottom) across Change 1..5 only and Omit Change 1
mix_lookup = {(r['family'], int(r['m']), int(r['case']), r['group']): r for r in mix}
subsets = [
    (1, 'only', 'Chg 1 (weak)'),
    (2, 'only', 'Chg 2 (mid)'),
    (3, 'only', 'Chg 3 (strong)'),
    (4, 'only', 'Chg 4 (2-site)'),
    (5, 'only', 'Chg 5 (1-site)'),
    (1, 'omit', 'Omit Chg 1'),
]
ym = np.arange(len(subsets))[::-1]

for ax_m, fam_lbl, title_txt in [(ax_b1, 'CX', 'CX chains'), (ax_b2, 'CZ', 'CZ ladders')]:
    ax_m.spines['left'].set_visible(False)
    ax_m.set_yticks(ym, [s[2] for s in subsets], fontsize=7.5)
    ax_m.tick_params(axis='y', length=0, pad=4)
    ax_m.set_xlim(-24, 69)
    ax_m.set_xticks([-20, 0, 20, 40, 60])
    ax_m.axvline(0, color='#385464', lw=0.9, ls='--')
    ax_m.grid(axis='x', color='#d5e0e5', linewidth=0.55)
    ax_m.set_axisbelow(True)
    ax_m.text(0.98, 0.06, title_txt, transform=ax_m.transAxes, ha='right', va='bottom', weight='bold', fontsize=8.4)
    for idx_s, (case_id, grp, _) in enumerate(subsets):
        yv = ym[idx_s]
        mr = mix_lookup[fam_lbl, 20, case_id, grp]
        for key, off, col, mk in [
            ('J63-J1', 0.18, blue, 'D'),
            ('J63-Q763', 0.0, rust, 's'),
            ('E63-dual', -0.18, teal, 'o'),
        ]:
            val = float(mr[key])
            lo_v = float(mr[key + '_lo'])
            hi_v = float(mr[key + '_hi'])
            ax_m.errorbar(val, yv + off, xerr=[[max(0, val - lo_v)], [max(0, hi_v - val)]],
                          color=col, marker=mk, ms=3.9, mfc='white' if mk == 's' else col,
                          mew=1.0, lw=1.1, capsize=2.0, zorder=4)

ax_b1.set_xticklabels([])
ax_b2.set_xlabel('Paired detection difference (pp)')
leg_b = [
    Line2D([0], [0], color=blue, marker='D', lw=1.1, ms=4.0, label='$J_{63}-J_1$ (same record)'),
    Line2D([0], [0], color=rust, marker='s', mfc='white', mew=1.0, lw=1.1, ms=4.0, label='$J_{63}-Q_{763}$'),
    Line2D([0], [0], color=teal, marker='o', lw=1.1, ms=4.0, label='$E_{63}-\\mathrm{Dual}$'),
]
ax_b1.legend(handles=leg_b, frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.45, 1.24),
             fontsize=7.3, columnspacing=0.9, handletextpad=0.3, handlelength=1.2)

fig.savefig(FDIR / 'landscape.pdf', metadata={'CreationDate': None, 'ModDate': None})
fig.savefig(LOC_CHK / 'landscape_preview.png', dpi=200)
plt.close(fig)

# ==============================================================================
# MAIN-TEXT TABLES: strata_main.tex, bounds_main.tex, deploy_main.tex
# ==============================================================================
# Table 1: strata_main.tex
lines = [
    r"\begin{tabular}{lrrrrrrr}\toprule",
    r"Circuit & $m$ & Blind basis & \multicolumn{3}{c}{Blind $k$, responsive basis ($r\ge 1$)} & Responsive $k$ & Overall\\",
    r"\cmidrule(lr){4-6}",
    r" &  & ($r=0$) & Trials & $J_1$ (\%) & $J_{63}$ (\%) & $J_{63}-J_1$ (pp) & $J_{63}-J_1$ (pp)\\\midrule",
]
for idx_f, (fam_key, fam_lbl) in enumerate([('chain', 'CX'), ('ladder', 'CZ')]):
    if idx_f == 1:
        lines.append(r"\addlinespace[3pt]")
    for m in (20, 30, 40):
        sb = strata[fam_key, m, 'basis']
        sp = strata[fam_key, m, 'parity_only']
        ss = strata[fam_key, m, 'sensitive']
        tot_r = contr[fam_lbl, m, 'J63-J1']
        lines.append(
            f"{fam_lbl} & {m} & {int(float(sb['pilots']))} ({float(sb['share']):.1f}\\%) "
            f"& {int(float(sp['pilots']))} ({float(sp['share']):.1f}\\%) & ${float(sp['J1']):.2f}$ & ${float(sp['J63']):.2f}$ "
            f"& ${float(ss['gain']):+.2f}\\;[{float(ss['lo']):.2f},{float(ss['hi']):.2f}]$ "
            f"& ${float(tot_r['delta']):+.2f}\\;[{float(tot_r['lo']):.2f},{float(tot_r['hi']):.2f}]$\\\\"
        )
lines.append(r"\bottomrule\end{tabular}")
(TDIR / 'strata_main.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')

# Table 3: bounds_main.tex
lines = [
    r"\begin{tabular}{lrrrrrrr}\toprule",
    r"Circuit & $m$ & Bound: $F{+}Q$ & Exec.\ $J_{63}-Q_{153}$ & Exec.\ $E_{63}-Q_{153}$ & Bound: both${+}Q$ & Bound: wide & Exec.\ $E_{63}-Q_{763}$\\\midrule",
]
for idx_f, (fam_key, fam_lbl) in enumerate([('chain', 'CX'), ('ladder', 'CZ')]):
    if idx_f == 1:
        lines.append(r"\addlinespace[3pt]")
    for m in (20, 30, 40):
        b_orig = float(bounds[fam_key, m, 'original']['upper6'])
        b_both = float(bounds[fam_key, m, 'both_all']['upper36'])
        b_wide = float(wbounds[fam_key, m, 'wide', 'first_J63']['upper12'])
        ej153 = contr[fam_lbl, m, 'J63-Q153']
        ee153 = contr[fam_lbl, m, 'E63-Q153']
        ee763 = contr[fam_lbl, m, 'E63-Q763']
        lines.append(
            f"{fam_lbl} & {m} & ${b_orig:+.2f}$ "
            f"& ${float(ej153['delta']):+.2f}\\;({float(ej153['lower48']):+.2f})$ "
            f"& ${float(ee153['delta']):+.2f}\\;({float(ee153['lower48']):+.2f})$ "
            f"& ${b_both:+.2f}$ & ${b_wide:+.2f}$ "
            f"& ${float(ee763['delta']):+.2f}\\;({float(ee763['lower24']):+.2f})$\\\\"
        )
lines.append(r"\bottomrule\end{tabular}")
(TDIR / 'bounds_main.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')

# Table 4: deploy_main.tex
deploy_tex = r"""\begin{tabular}{lrrrlp{4.7cm}}\toprule
Schedule & Settings & Feedback & Blind $\pi$ (CX/CZ) & Exported record & Operational regime at 72,000 preparations\\\midrule
Single fixed (\texttt{ZZZZZZ}) & 240 & None & 20.0\% / 0.0\% & $2^q$ counts/pair & Optimal when fault family is known to alter $Z$ populations (99.15\% CZ; 73.93\% CX).\\
Uniform random ($R_0$) & 240 & None & 6.1\% / 13.9\% & $2^q$ counts/pair & Low-control baseline; capped at $1-0.95\pi$ (91.88\% CX; 86.38\% CZ).\\
Complementary Dual & 480 & None & 0.0\% / 0.0\% & $2\times 2^q$ counts/pair & Default batch-submitted choice without fault priors (93.38\% CX; 97.69\% CZ).\\
Two-stage $J_{63}/E_{63}$ & 800--1,360 & 1 round & 1.6--4.6\% / 5.6--8.5\% & Pilot + $2^q$ counts/pair & Competitive on weak gate offsets; does not beat Dual by $+1$~pp under equal weights.\\
15-basis broad ($Q_{763}$) & 3,600 & None & 0.0\% / 0.0\% & $15\times 2^q$ counts/pair & Strong on large multi-axis rotations; lower shots per basis dilute weak offsets (89.55\% / 87.54\%).\\
\bottomrule\end{tabular}
"""
(TDIR / 'deploy_main.tex').write_text(deploy_tex, encoding='utf-8')

print("Generated mechanisms.pdf, landscape.pdf, strata_main.tex, bounds_main.tex, deploy_main.tex.")
