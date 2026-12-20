"""1) Check Table S20 empirical 5%-matched power for qubit_scaling.csv
2) Run Hamming-kernel MMD and L1 (Total Variation) two-sample baselines on all 192 circuits (Dual).
"""
import csv, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import model as M

ROOT = Path(__file__).resolve().parent
RES = ROOT / 'results'

def boot_ci(vals, seed_tag):
    n_c = len(vals)
    w = np.random.default_rng([20261220, seed_tag]).multinomial(n_c, [1.0 / n_c] * n_c, 100000) / float(n_c)
    lo, hi = np.quantile(w @ vals, [0.025, 0.975])
    return float(vals.mean()), float(lo), float(hi)

# --- Part 1: Empirical 5% calibration check on qubit_scaling.csv ---
print('=== PART 1: TABLE S20 EMPIRICAL 5% MATCHED CALIBRATION ===')
with (RES / 'qubit_scaling.csv').open(encoding='utf8', newline='') as f:
    s_rows = list(csv.DictReader(f))

for fam, tag in (('chain', 'CX'), ('ladder', 'CZ')):
    for q in (4, 6, 8, 10):
        # Collect null ranks and alt ranks per circuit
        nulls = {c: [] for c in ('Dw1', 'Dw12', 'Dall', 'HD')}
        alt_by_circ = {i: [] for i in range(24)}
        for r in s_rows:
            if r['family'] == fam and int(r['q']) == q:
                if int(r['case']) == 0:
                    for c in nulls:
                        nulls[c].append(int(r[c]))
                else:
                    alt_by_circ[int(r['circuit_idx'])].append([int(r[c]) for c in ('Dw1', 'Dw12', 'Dall', 'HD')])
        cuts = {}
        for c in nulls:
            arr = np.sort(np.array(nulls[c]))
            goal = len(arr) * 0.05
            k_idx = max(0, int(np.ceil(goal)) - 1)
            q_cut = int(arr[k_idx])
            gamma = (goal - float((arr < q_cut).sum())) / float((arr == q_cut).sum())
            cuts[c] = (q_cut, gamma)
        # Compute empirically matched power per circuit
        circ_pow = []
        for i in range(24):
            M_alt = np.array(alt_by_circ[i])  # (n_alt, 4)
            row_p = []
            for j, c in enumerate(('Dw1', 'Dw12', 'Dall', 'HD')):
                qc, gam = cuts[c]
                p = ((M_alt[:, j] < qc).mean() + gam * (M_alt[:, j] == qc).mean()) * 100.0
                row_p.append(p)
            circ_pow.append(row_p)
        P = np.array(circ_pow)
        dm, dlo, dhi = boot_ci(P[:, 2] - P[:, 1], 7000 + q + (0 if fam == 'chain' else 100))
        hm, hlo, hhi = boot_ci(P[:, 3] - P[:, 1], 8000 + q + (0 if fam == 'chain' else 100))
        print(f'  {tag} q={q:2d}: matched Dw12={P[:,1].mean():.2f}%, Dall={P[:,2].mean():.2f}%, HD={P[:,3].mean():.2f}% | Dall-Dw12={dm:+.2f} [{dlo:+.2f},{dhi:+.2f}] | HD-Dw12={hm:+.2f} [{hlo:+.2f},{hhi:+.2f}]')

# --- Part 2: Hamming-kernel MMD and L1 (TV) baselines on all 192 circuits (Dual) ---
def make_rot(bstr):
    return np.ascontiguousarray(M.tensor([M.rot[a] for a in bstr]).T, complex)

ROT_Z = make_rot('ZZZZZZ')
ROT_XY = make_rot('XXXXYY')

# Precompute 64x64 Hamming RBF kernel K_{y,y'} = exp(-0.5 * Hamming(y,y'))
idx64 = np.arange(64)
HAMM = np.array([[bin(int(a ^ b)).count('1') for b in idx64] for a in idx64], float)
K_MMD = np.exp(-0.5 * HAMM)  # bandwidth parameter 0.5 per site

def mmd_job(job):
    f, s = job
    rows = []
    for edge, c, u, v in M.make(f, s):
        for rep in range(3 if c else 10):
            key = (s, edge, c, rep)
            blocks = [M.inputs(key, t, n) for t, n in ((20, 20), (30, 10), (40, 10), (100, 80))]
            x_all = np.vstack(blocks)
            a_all = x_all @ u.T
            b_all = x_all @ v.T
            sig = M.rng(key, 200, 0).choice([-1., 1.], (1000, 120))
            sig[0] = 1.
            paz = abs(a_all @ ROT_Z)**2; paz /= paz.sum(1, keepdims=True)
            pbz = abs(b_all @ ROT_Z)**2; pbz /= pbz.sum(1, keepdims=True)
            paxy = abs(a_all @ ROT_XY)**2; paxy /= paxy.sum(1, keepdims=True)
            pbxy = abs(b_all @ ROT_XY)**2; pbxy /= pbxy.sum(1, keepdims=True)
            g1 = np.random.default_rng([91001, *key, 0])
            g2 = np.random.default_rng([91002, *key, 0])
            caz = g1.multinomial(150, paz); cbz = g1.multinomial(150, pbz)
            caxy = g2.multinomial(150, paxy); cbxy = g2.multinomial(150, pbxy)
            rdz = cbz.astype(float) - caz
            rdxy = cbxy.astype(float) - caxy
            # Pooled-input Hamming-kernel MMD^2: ((sig @ rd) @ K_MMD * (sig @ rd)).sum(1)
            sz = sig @ rdz; sxy = sig @ rdxy
            stat_mmd = np.einsum('sy,yz,sz->s', sz, K_MMD, sz) + np.einsum('sy,yz,sz->s', sxy, K_MMD, sxy)
            # Pooled-input L1 (Total Variation): sum_y |sum_i sigma_i rd_{iy}|
            stat_l1 = np.abs(sz).sum(1) + np.abs(sxy).sum(1)
            # Unweighted L2 (HD63) on exact same stream for direct comparison
            stat_hd = (sz * sz).sum(1) + (sxy * sxy).sum(1)
            rows.append([f, s, edge, c, rep, M.rank(stat_mmd), M.rank(stat_l1), M.rank(stat_hd)])
    return rows

if __name__ == '__main__':
    print('\n=== PART 2: HAMMING-KERNEL MMD & L1 (TV) BASELINES (192 CIRCUITS, DUAL) ===')
    t0 = time.time()
    m_rows = []
    with ProcessPoolExecutor() as ex:
        for r in ex.map(mmd_job, M.jobs):
            m_rows.extend(r)
    with (RES / 'mmd_tv_baselines.csv').open('w', newline='') as fp:
        w = csv.writer(fp)
        w.writerow(['family', 'seed', 'edge', 'case', 'rep', 'MMD', 'L1_TV', 'HD63'])
        w.writerows(m_rows)
    for fam, tag, st in (('chain', 'CX', 281700), ('ladder', 'CZ', 281900)):
        alt_c = {s: [] for s in range(st, st + 96)}
        nul_c = {s: [] for s in range(st, st + 96)}
        for r in m_rows:
            if r[0] == fam:
                v = np.array([int(r[k]) <= 50 for k in (5, 6, 7)], float) * 100.0
                (alt_c if r[3] > 0 else nul_c)[r[1]].append(v)
        A = np.array([np.mean(alt_c[s], axis=0) for s in range(st, st + 96)])
        N = np.array([np.mean(nul_c[s], axis=0) for s in range(st, st + 96)])
        hm, hlo, hhi = boot_ci(A[:, 2] - A[:, 0], st + 301)
        lm, llo, lhi = boot_ci(A[:, 2] - A[:, 1], st + 302)
        print(f'  {tag}: MMD={A[:,0].mean():.2f}% (null {N[:,0].mean():.2f}%), L1_TV={A[:,1].mean():.2f}% (null {N[:,1].mean():.2f}%), HD63={A[:,2].mean():.2f}% (null {N[:,2].mean():.2f}%) | HD63-MMD={hm:+.2f} [{hlo:+.2f},{hhi:+.2f}] | HD63-L1={lm:+.2f} [{llo:+.2f},{lhi:+.2f}]')
    print(f'Done in {time.time()-t0:.1f}s')
