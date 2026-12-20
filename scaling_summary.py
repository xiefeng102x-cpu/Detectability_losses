"""Aggregate budget_sweep.csv, fault_depth.csv, and qubit_scaling.csv
with whole-circuit cluster bootstrap (100,000 draws) and write summary CSVs.
"""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
RES = ROOT / 'results'

def load_csv(path):
    with path.open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))

def boot_ci(vals_by_circ, seed_tag):
    n_c = len(vals_by_circ)
    w = np.random.default_rng([20261220, seed_tag]).multinomial(n_c, [1.0 / n_c] * n_c, 100000) / float(n_c)
    lo, hi = np.quantile(w @ vals_by_circ, [0.025, 0.975])
    return float(vals_by_circ.mean()), float(lo), float(hi)

# 1. BUDGET SWEEP
b_rows = load_csv(RES / 'budget_sweep.csv')
print('=== 1. BUDGET SENSITIVITY SWEEP (192 circuits, h=0) ===')
b_out = []
for fam, tag, st in (('chain', 'CX', 281700), ('ladder', 'CZ', 281900)):
    for B in (14400, 36000, 72000, 144000):
        alt_c = {s: [] for s in range(st, st + 96)}
        nul_c = {s: [] for s in range(st, st + 96)}
        for r in b_rows:
            if r['family'] == fam and int(r['budget']) == B:
                s = int(r['seed'])
                v = np.array([int(r[k]) <= 50 for k in ('D6', 'D21', 'D63', 'HD63')], float) * 100.0
                (alt_c if int(r['case']) > 0 else nul_c)[s].append(v)
        A = np.array([np.mean(alt_c[s], axis=0) for s in range(st, st + 96)])
        N = np.array([np.mean(nul_c[s], axis=0) for s in range(st, st + 96)])
        dm, dlo, dhi = boot_ci(A[:, 2] - A[:, 1], st + B)
        hm, hlo, hhi = boot_ci(A[:, 3] - A[:, 2], st + B + 1)
        am = A.mean(0); nm = N.mean(0)
        print(f'  {tag} B={B:6d}: D6={am[0]:5.2f}%, D21={am[1]:5.2f}%, D63={am[2]:5.2f}% (null {nm[2]:4.2f}%), HD63={am[3]:5.2f}% (null {nm[3]:4.2f}%) | D63-D21={dm:+5.2f} [{dlo:+5.2f},{dhi:+5.2f}] | HD-D63={hm:+5.2f} [{hlo:+5.2f},{hhi:+5.2f}]')
        b_out.append([tag, B, *[f'{x:.2f}' for x in am], *[f'{x:.2f}' for x in nm], f'{dm:.2f}', f'{dlo:.2f}', f'{dhi:.2f}', f'{hm:.2f}', f'{hlo:.2f}', f'{hhi:.2f}'])

with (RES / 'budget_sweep_summary.csv').open('w', newline='') as fp:
    w = csv.writer(fp)
    w.writerow(['family', 'budget', 'D6', 'D21', 'D63', 'HD63', 'D6_null', 'D21_null', 'D63_null', 'HD63_null', 'D63_D21', 'lo', 'hi', 'HD_D63', 'hlo', 'hhi'])
    w.writerows(b_out)

# 2. FAULT DEPTH & HIGH BINARY RANK (r >= 3)
d_rows = load_csv(RES / 'fault_depth.csv')
print('\n=== 2. EARLY/MIDDLE-LAYER FAULT PROPAGATION & BINARY RANK r (64 circuits) ===')
d_out = []
for fam, tag, st, nL in (('chain', 'CX', 281700, 3), ('ladder', 'CZ', 281900, 4)):
    # Rank distribution across layers
    for l_idx in range(nL):
        alt_c = {s: [] for s in range(st, st + 32)}
        nul_c = {s: [] for s in range(st, st + 32)}
        ranks_seen = []
        r_ge3_cnt = 0
        tot_alt = 0
        for r in d_rows:
            if r['family'] == fam and int(r['layer']) == l_idx:
                s = int(r['seed'])
                v = np.array([int(r[k]) <= 50 for k in ('D6', 'D21', 'D63', 'HD63')], float) * 100.0
                if int(r['case']) > 0:
                    alt_c[s].append(v)
                    rm = int(r['r_max'])
                    ranks_seen.append(rm)
                    tot_alt += 1
                    if rm >= 3:
                        r_ge3_cnt += 1
                else:
                    nul_c[s].append(v)
        A = np.array([np.mean(alt_c[s], axis=0) for s in range(st, st + 32)])
        N = np.array([np.mean(nul_c[s], axis=0) for s in range(st, st + 32)])
        dm, dlo, dhi = boot_ci(A[:, 2] - A[:, 1], st + 100 + l_idx)
        am = A.mean(0); nm = N.mean(0)
        rcounts = {rk: ranks_seen.count(rk) for rk in sorted(set(ranks_seen))}
        r_ge3_pct = 100.0 * r_ge3_cnt / max(1, tot_alt)
        print(f'  {tag} Layer {l_idx+1}/{nL}: r_max dist={rcounts} (r>=3: {r_ge3_pct:5.1f}%) | D6={am[0]:5.2f}%, D21={am[1]:5.2f}%, D63={am[2]:5.2f}% (null {nm[2]:4.2f}%), HD63={am[3]:5.2f}% | D63-D21={dm:+5.2f} [{dlo:+5.2f},{dhi:+5.2f}]')
        d_out.append([tag, f'Layer {l_idx+1}', f'{r_ge3_pct:.1f}', str(rcounts), *[f'{x:.2f}' for x in am], f'{nm[2]:.2f}', f'{dm:.2f}', f'{dlo:.2f}', f'{dhi:.2f}'])

    # Subset specifically with r_max >= 3 across non-final layers
    r3_c = []
    for s in range(st, st + 32):
        sub = [np.array([int(r[k]) <= 50 for k in ('D6', 'D21', 'D63', 'HD63')], float) * 100.0
               for r in d_rows if r['family'] == fam and int(r['seed']) == s and int(r['case']) > 0 and int(r['r_max']) >= 3]
        if sub:
            r3_c.append(np.mean(sub, axis=0))
    if r3_c:
        R3 = np.array(r3_c)
        dm, dlo, dhi = boot_ci(R3[:, 2] - R3[:, 1], st + 999)
        am = R3.mean(0)
        print(f'  {tag} High-rank (r_max >= 3 only, {len(R3)} circuits): D6={am[0]:5.2f}%, D21={am[1]:5.2f}%, D63={am[2]:5.2f}%, HD63={am[3]:5.2f}% | D63-D21={dm:+5.2f} [{dlo:+5.2f},{dhi:+5.2f}]')
        d_out.append([tag, 'r_max >= 3', '100.0', '>=3', *[f'{x:.2f}' for x in am], '--', f'{dm:.2f}', f'{dlo:.2f}', f'{dhi:.2f}'])

with (RES / 'fault_depth_summary.csv').open('w', newline='') as fp:
    w = csv.writer(fp)
    w.writerow(['family', 'stratum', 'r_ge3_pct', 'r_dist', 'D6', 'D21', 'D63', 'HD63', 'D63_null', 'D63_D21', 'lo', 'hi'])
    w.writerows(d_out)

# 3. QUBIT-COUNT SCALING q in {4, 6, 8, 10}
s_rows = load_csv(RES / 'qubit_scaling.csv')
print('\n=== 3. QUBIT-COUNT SCALING q in {4, 6, 8, 10} (24 circuits/family/q, B=72,000) ===')
s_out = []
for fam, tag in (('chain', 'CX'), ('ladder', 'CZ')):
    for q in (4, 6, 8, 10):
        alt_c = {i: [] for i in range(24)}
        nul_c = {i: [] for i in range(24)}
        occ_list, ms_all_list, ms_h_list = [], [], []
        for r in s_rows:
            if r['family'] == fam and int(r['q']) == q:
                i = int(r['circuit_idx'])
                v = np.array([int(r[k]) <= 50 for k in ('Dw1', 'Dw12', 'Dall', 'HD')], float) * 100.0
                (alt_c if int(r['case']) > 0 else nul_c)[i].append(v)
                occ_list.append(float(r['occupied_words']))
                ms_all_list.append(float(r['ms_all']))
                ms_h_list.append(float(r['ms_hist']))
        A = np.array([np.mean(alt_c[i], axis=0) for i in range(24)])
        N = np.array([np.mean(nul_c[i], axis=0) for i in range(24)])
        dm, dlo, dhi = boot_ci(A[:, 2] - A[:, 1], (1000 if fam == 'chain' else 2000) + q)
        hm, hlo, hhi = boot_ci(A[:, 3] - A[:, 1], (3000 if fam == 'chain' else 4000) + q)
        hd_vs_all, hd_lo, hd_hi = boot_ci(A[:, 3] - A[:, 2], (5000 if fam == 'chain' else 6000) + q)
        am = A.mean(0); nm = N.mean(0)
        occ_m = float(np.mean(occ_list))
        ms_a = float(np.mean(ms_all_list)); ms_h = float(np.mean(ms_h_list))
        print(f'  {tag} q={q:2d} (2^q={1<<q:4d}, occ={occ_m:5.1f}): Dw1={am[0]:5.2f}%, Dw12={am[1]:5.2f}%, Dall={am[2]:5.2f}% (null {nm[2]:4.2f}%), HD={am[3]:5.2f}% (null {nm[3]:4.2f}%) | Dall-Dw12={dm:+5.2f} [{dlo:+5.2f},{dhi:+5.2f}] | HD-Dw12={hm:+5.2f} [{hlo:+5.2f},{hhi:+5.2f}] | HD-Dall={hd_vs_all:+5.2f} | time all={ms_a:.2f}ms vs hist={ms_h:.2f}ms')
        s_out.append([tag, q, (1 << q) - 1, f'{occ_m:.1f}', *[f'{x:.2f}' for x in am], f'{nm[2]:.2f}', f'{nm[3]:.2f}', f'{dm:.2f}', f'{dlo:.2f}', f'{dhi:.2f}', f'{hm:.2f}', f'{hlo:.2f}', f'{hhi:.2f}', f'{ms_a:.2f}', f'{ms_h:.2f}'])

with (RES / 'qubit_scaling_summary.csv').open('w', newline='') as fp:
    w = csv.writer(fp)
    w.writerow(['family', 'q', 'parities', 'occ_words', 'Dw1', 'Dw12', 'Dall', 'HD', 'Dall_null', 'HD_null', 'Dall_Dw12', 'lo', 'hi', 'HD_Dw12', 'hlo', 'hhi', 'ms_all', 'ms_hist'])
    w.writerows(s_out)
