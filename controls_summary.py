"""Aggregate control_baselines.csv and control_noise.csv
using the exact whole-circuit cluster bootstrap (96 circuits, 100,000 draws).
"""
import csv
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
res_dir = root / 'results'

def load_csv(path):
    with path.open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))

def circuit_means(rows, cols, cond_fn):
    # Group by (family, seed, edge, case, rep) -> average over draw (3 continuations for case>0, 1 for case==0)
    # Then average over (edge, case, rep) within each circuit (family, seed)
    out = {}
    for fam in ('chain', 'ladder'):
        start = 281700 if fam == 'chain' else 281900
        # trial dict: (seed, edge, case, rep) -> list of arrays
        trials = {}
        for r in rows:
            if r['family'] != fam or not cond_fn(r):
                continue
            k = (int(r['seed']), int(r['edge']), int(r['case']), int(r['rep']))
            vals = np.array([float(r[c]) <= 50.0 for c in cols], float) * 100.0
            trials.setdefault(k, []).append(vals)
        circs = {s: [] for s in range(start, start + 96)}
        for (s, edge, case, rep), arrs in trials.items():
            circs[s].append(np.mean(arrs, axis=0))
        out[fam] = np.array([np.mean(circs[s], axis=0) for s in range(start, start + 96)])
    return out

def boot_summary(arr_dict, pairs):
    # arr_dict[fam] has shape (96, n_cols)
    res = {}
    for fam, tag in (('chain', 'CX'), ('ladder', 'CZ')):
        start = 281700 if fam == 'chain' else 281900
        w = np.random.default_rng([20261220, start]).multinomial(96, [1/96]*96, 100000) / 96.0
        M = arr_dict[fam]
        means = M.mean(0)
        pair_res = []
        for name, i, j in pairs:
            d = M[:, i] - M[:, j]
            lo, hi = np.quantile(w @ d, [0.025, 0.975])
            pair_res.append((name, d.mean(), lo, hi))
        res[tag] = (means, pair_res)
    return res

base_rows = load_csv(res_dir / 'control_baselines.csv')
b_cols = [
    'D6', 'D21', 'D63', 'HD63', 'D21_xi', 'D63_xi', 'HD63_xi',
    'ZX_D21', 'ZX_D63', 'ZX_H63', 'ZX_D63_xi',
    'M3_D21', 'M3_D63', 'M3_H63', 'M3_D63_xi',
    'F', 'J1', 'J6', 'J21', 'J63', 'JH63',
    'EF', 'E1', 'E6', 'E21', 'E63', 'EH63'
]
idx = {c: i for i, c in enumerate(b_cols)}

alt_circ = circuit_means(base_rows, b_cols, lambda r: int(r['case']) > 0)
null_circ = circuit_means(base_rows, b_cols, lambda r: int(r['case']) == 0)

pairs = [
    ('D63 - D21', idx['D63'], idx['D21']),
    ('D6 - D21', idx['D6'], idx['D21']),
    ('HD63 - D63', idx['HD63'], idx['D63']),
    ('D63_xi - D63', idx['D63_xi'], idx['D63']),
    ('D63_xi - D21_xi', idx['D63_xi'], idx['D21_xi']),
    ('HD63_xi - HD63', idx['HD63_xi'], idx['HD63']),
    ('ZX_D63 - ZX_D21', idx['ZX_D63'], idx['ZX_D21']),
    ('ZX_D63 - D63', idx['ZX_D63'], idx['D63']),
    ('M3_D63 - M3_D21', idx['M3_D63'], idx['M3_D21']),
    ('M3_D63 - D63', idx['M3_D63'], idx['D63']),
    ('E63 - ZX_D63', idx['E63'], idx['ZX_D63']),
    ('E63 - M3_D63', idx['E63'], idx['M3_D63']),
    ('J1 - F', idx['J1'], idx['F']),
    ('J6 - J1', idx['J6'], idx['J1']),
    ('J63 - J6', idx['J63'], idx['J6']),
    ('J21 - J6', idx['J21'], idx['J6']),
    ('J63 - J21', idx['J63'], idx['J21']),
    ('E6 - E1', idx['E6'], idx['E1']),
    ('E21 - E6', idx['E21'], idx['E6']),
    ('E63 - E21', idx['E63'], idx['E21']),
    ('JH63 - J63', idx['JH63'], idx['J63']),
    ('EH63 - E63', idx['EH63'], idx['E63']),
]

alt_sum = boot_summary(alt_circ, pairs)
null_sum = boot_summary(null_circ, [])

print('=== BASELINE CONTROLS (ALT POWER % & NULL FPR %) ===')
for tag in ('CX', 'CZ'):
    print(f'\n--- {tag} ---')
    am, ap = alt_sum[tag]
    nm, _ = null_sum[tag]
    for c in b_cols:
        i = idx[c]
        print(f'  {c:12s}: power={am[i]:6.2f}%  null={nm[i]:5.2f}%')
    print('  Paired diffs (pp):')
    for name, val, lo, hi in ap:
        print(f'    {name:18s}: {val:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]')

# Within-input L2 (rank <= 5 out of 100)
print('\n=== WITHIN-INPUT SHOT-PERMUTATION L2 (subset s%24==0) ===')
for fam, tag in (('chain', 'CX'), ('ladder', 'CZ')):
    sub_alt = [int(r['within_l2_rank']) <= 5 for r in base_rows if r['family'] == fam and int(r['within_l2_rank']) > 0 and int(r['case']) > 0]
    sub_null = [int(r['within_l2_rank']) <= 5 for r in base_rows if r['family'] == fam and int(r['within_l2_rank']) > 0 and int(r['case']) == 0]
    sub_d63 = [int(r['D63']) <= 50 for r in base_rows if r['family'] == fam and int(r['within_l2_rank']) > 0 and int(r['case']) > 0]
    print(f'  {tag}: within_L2_alt={np.mean(sub_alt)*100:.2f}% (n={len(sub_alt)}), within_L2_null={np.mean(sub_null)*100:.2f}% (n={len(sub_null)}), matched_D63_alt={np.mean(sub_d63)*100:.2f}%')

# Noise sweep
noise_rows = load_csv(res_dir / 'control_noise.csv')
n_cols = ['D21', 'D63', 'HD63', 'E1', 'E6', 'E21', 'E63', 'EH63']
n_idx = {c: i for i, c in enumerate(n_cols)}
n_pairs = [
    ('D63 - D21', n_idx['D63'], n_idx['D21']),
    ('HD63 - D63', n_idx['HD63'], n_idx['D63']),
    ('E63 - E21', n_idx['E63'], n_idx['E21']),
    ('EH63 - E63', n_idx['EH63'], n_idx['E63']),
]
print('\n=== READOUT BIT-FLIP NOISE SWEEP ===')
summary_csv = []
for e_val in ('0.0', '0.01', '0.03', '0.05'):
    a_c = circuit_means(noise_rows, n_cols, lambda r: r['e'] == e_val and int(r['case']) > 0)
    n_c = circuit_means(noise_rows, n_cols, lambda r: r['e'] == e_val and int(r['case']) == 0)
    a_s = boot_summary(a_c, n_pairs)
    n_s = boot_summary(n_c, [])
    print(f'\n--- e = {e_val} ---')
    for tag in ('CX', 'CZ'):
        am, ap = a_s[tag]
        nm, _ = n_s[tag]
        line = f'  {tag}: ' + ', '.join(f'{c}={am[n_idx[c]]:.2f}% (null {nm[n_idx[c]]:.2f}%)' for c in n_cols)
        print(line)
        for name, val, lo, hi in ap:
            print(f'      {name:12s}: {val:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]')
        summary_csv.append([
            tag, e_val,
            *[f'{am[n_idx[c]]:.2f}' for c in n_cols],
            *[f'{nm[n_idx[c]]:.2f}' for c in n_cols],
            *[f'{val:.2f} [{lo:.2f}, {hi:.2f}]' for _, val, lo, hi in ap]
        ])

with (res_dir / 'control_noise_summary.csv').open('w', newline='') as fp:
    w = csv.writer(fp)
    w.writerow(['family', 'e', *[f'{c}_alt' for c in n_cols], *[f'{c}_null' for c in n_cols], 'D63_D21', 'HD63_D63', 'E63_E21', 'EH63_E63'])
    w.writerows(summary_csv)

# Write LaTeX table fragments for Tables S16 and S17
tab_dir = res_dir / 'tables'
tab_dir.mkdir(parents=True, exist_ok=True)
cx_am, _ = alt_sum['CX']; cx_nm, _ = null_sum['CX']
cz_am, _ = alt_sum['CZ']; cz_nm, _ = null_sum['CZ']
base_specs = [
    ('$F$ (directional selected parity, $m=20$)', 'F'),
    ('$J_1$ (quadratic selected parity, $m=20$)', 'J1'),
    ('$J_6$ (weight-1 marginals, $m=20$)', 'J6'),
    ('$J_{21}$ (weights 1--2, $m=20$)', 'J21'),
    ('$J_{63}$ (all 63 parities, $m=20$)', 'J63'),
    ('$H_{63}$ (unweighted histogram, rule $J$)', 'JH63'),
    ('$E_{63}$ (all 63 parities, rule $E$, $m=20$)', 'E63'),
    ('$H_{E,63}$ (unweighted histogram, rule $E$)', 'EH63'),
    None,
    ('$D_6$ (Dual weight-1 marginals)', 'D6'),
    ('$D_{21}$ (Dual weights 1--2)', 'D21'),
    ('$D_{63}$ (Dual all 126 parities)', 'D63'),
    ('$H_{D,63}$ (Dual unweighted histogram)', 'HD63'),
    (r'$D_{63,\xi}$ ($\operatorname{sign}(\bar x_i)$-stratified Dual)', 'D63_xi'),
    (r'$H_{D,63,\xi}$ ($\operatorname{sign}(\bar x_i)$-stratified Dual hist.)', 'HD63_xi'),
    None,
    (r'$\mathrm{Dual}_{ZX}$ (\texttt{ZZZZZZ}+\texttt{XXXXXX})', 'ZX_D63'),
    (r'$\mathrm{MUB}_3$ (\texttt{ZZZZZZ}+\texttt{XXXXXX}+\texttt{YYYYYY})', 'M3_D63'),
    (r'$H_{\mathrm{MUB}_3}$ ($\mathrm{MUB}_3$ unweighted hist.)', 'M3_H63'),
    (r'$\mathrm{MUB}_{3,\xi}$ ($\operatorname{sign}(\bar x_i)$-stratified $\mathrm{MUB}_3$)', 'M3_D63_xi'),
]
t16 = [r'\begin{tabular}{lrrrr}\toprule', r'Method / Baseline & CX Power (\%) & CX Null (\%) & CZ Power (\%) & CZ Null (\%)\\ \midrule']
for item in base_specs:
    if item is None:
        t16.append(r'\addlinespace[3pt]')
    else:
        lbl, col = item
        i = idx[col]
        t16.append(f'{lbl} & {cx_am[i]:.2f} & {cx_nm[i]:.2f} & {cz_am[i]:.2f} & {cz_nm[i]:.2f}\\\\')
t16.append(r'\bottomrule\end{tabular}')
(tab_dir / 'controls_baselines.tex').write_text('\n'.join(t16), encoding='utf8')

def fmt_ci(s):
    v, rest = s.split(' ', 1)
    lo, hi = rest.strip('[]').split(', ')
    return f'${float(v):+.2f}\\;[{float(lo):+.2f},{float(hi):+.2f}]$'

t17 = [r'\begin{tabular}{llrrrrrr}\toprule', r'Family & $e$ & $D_{21}$ (\%) & $D_{63}$ (\%) & $H_{D,63}$ (\%) & $D_{63}-D_{21}$ (points) & $E_{63}$ (\%) & $E_{63}-E_{21}$ (points)\\ \midrule']
for i, row in enumerate(summary_csv):
    if i == 4:
        t17.append(r'\addlinespace[3pt]')
    tag, ev = row[0], float(row[1])
    d21 = f'{row[2]} ({row[10]})'
    d63 = f'{row[3]} ({row[11]})'
    hd = f'{row[4]} ({row[12]})'
    e63 = f'{row[8]} ({row[16]})'
    t17.append(f'{tag} & {ev:.2f} & {d21} & {d63} & {hd} & {fmt_ci(row[18])} & {e63} & {fmt_ci(row[20])}\\\\')
t17.append(r'\bottomrule\end{tabular}')
(tab_dir / 'controls_noise.tex').write_text('\n'.join(t17), encoding='utf8')
