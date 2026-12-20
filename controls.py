"""Additional baseline and readout-noise controls:
1) x_i-stratified and within-input shot-permutation baselines (eliminating cross-input cancellation)
2) Symmetric fixed baselines (ZZZZZZ+XXXXXX, ZZZZZZ+XXXXXX+YYYYYY), Dual H_D63, and J_6
3) Symmetric readout bit-flip noise sweep e in {0.0, 0.01, 0.03, 0.05}
"""
import os, sys, csv, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[k] = '1'
import numpy as np
import model as M

d = M.d

def make_rot(basis_str):
    return np.ascontiguousarray(M.tensor([M.rot[a] for a in basis_str]).T, complex)

ROT_Z = make_rot('ZZZZZZ')
ROT_X = make_rot('XXXXXX')
ROT_Y = make_rot('YYYYYY')
ROT_XY = make_rot('XXXXYY')

def confusion_matrix(e):
    c1 = np.array([[1.0 - e, e], [e, 1.0 - e]])
    m = c1
    for _ in range(5):
        m = np.kron(m, c1)
    return m

CMAT = {e: confusion_matrix(e) for e in (0.0, 0.01, 0.03, 0.05)}

def input_signs(key, b, n):
    g = M.rng(key, b, 1)
    x = g.normal(g.choice([-.65, .65], size=(n, 1)), .35, (n, 6))
    return (x.mean(axis=1) > 0)

def calc(x, N, sig):
    v = sig @ x
    return v**2 / ((x * x).sum(0) + len(x) * (len(x) - 1) * (N * 1e-3)**2)

def calc_strat(x, N, sig, pos_mask):
    res = 0.0
    for mask in (pos_mask, ~pos_mask):
        if mask.any():
            res = res + calc(x[mask], N, sig[:, mask])
    return res

def hist_rank_strat(rd, sig, pos_mask):
    tot = 0.0
    for mask in (pos_mask, ~pos_mask):
        if mask.any():
            tot = tot + ((sig[:, mask] @ rd[mask])**2).sum(1)
    return M.rank(tot)

def index(name, s, fields):
    return {(v['id'], *(int(v[k]) for k in fields)): v for v in M.load(d / name / f'{s}.csv')}

def run_job(job_arg):
    if len(job_arg) == 3:
        f, s, baselines_only = job_arg
    else:
        f, s = job_arg
        baselines_only = False
    P = index('paths', s, ['m', 'draw'])
    out_rows = []
    noise_rows = []
    for edge, c, u, v in M.make(f, s):
        for rep in range(3 if c else 10):
            key = (s, edge, c, rep)
            uid = M.tag(*key)
            def part_states(t, n):
                x = M.inputs(key, t, n)
                sg = input_signs(key, t, n)
                return x, sg, x @ u.T, x @ v.T
            pre = [part_states(m, n) for m, n in ((20, 20), (30, 10), (40, 10))]
            for h in range(3 if c else 1):
                tail = part_states(100 + h, 80)
                blocks = pre + [tail]
                sg_all = np.concatenate([b[1] for b in blocks])
                a_all = np.vstack([b[2] for b in blocks])
                b_all = np.vstack([b[3] for b in blocks])
                sig = M.rng(key, 200, h).choice([-1., 1.], (1000, 120))
                sig[0] = 1.

                def sample_probs(rot, e=0.0):
                    pa = abs(a_all @ rot)**2; pa /= pa.sum(1, keepdims=True)
                    pb = abs(b_all @ rot)**2; pb /= pb.sum(1, keepdims=True)
                    if e > 0.0:
                        cm = CMAT[e]
                        pa = pa @ cm
                        pb = pb @ cm
                    return pa, pb

                def draw_counts(pa, pb, shots, seed_tag):
                    g = np.random.default_rng([seed_tag, *key, h])
                    ca = g.multinomial(shots, pa)
                    cb = g.multinomial(shots, pb)
                    return ca, cb

                # 1. Fixed baselines at e=0 (72,000 total preps => 120*2*300 = 72,000)
                pa_z, pb_z = sample_probs(ROT_Z, 0.0)
                pa_xy, pb_xy = sample_probs(ROT_XY, 0.0)
                pa_x, pb_x = sample_probs(ROT_X, 0.0)
                pa_y, pb_y = sample_probs(ROT_Y, 0.0)

                # Dual (ZZZZZZ + XXXXYY), 150 shots/basis
                ca_dz, cb_dz = draw_counts(pa_z, pb_z, 150, 91001)
                ca_dxy, cb_dxy = draw_counts(pa_xy, pb_xy, 150, 91002)
                rd_dz = cb_dz.astype(float) - ca_dz
                rd_dxy = cb_dxy.astype(float) - ca_dxy
                z_dz = rd_dz @ M.wal; z_dxy = rd_dxy @ M.wal
                T_d = calc(z_dz, 150, sig) + calc(z_dxy, 150, sig)
                D6 = M.rank(T_d[:, :6].sum(1))
                D21 = M.rank(T_d[:, :21].sum(1))
                D63 = M.rank(T_d.sum(1))
                HD63 = M.rank(((sig @ rd_dz)**2).sum(1) + ((sig @ rd_dxy)**2).sum(1))

                # x_i-stratified Dual
                T_d_xi = calc_strat(z_dz, 150, sig, sg_all) + calc_strat(z_dxy, 150, sig, sg_all)
                D21_xi = M.rank(T_d_xi[:, :21].sum(1))
                D63_xi = M.rank(T_d_xi.sum(1))
                HD63_xi = M.rank(
                    sum(((sig[:, msk] @ rd_dz[msk])**2).sum(1) + ((sig[:, msk] @ rd_dxy[msk])**2).sum(1)
                        for msk in (sg_all, ~sg_all) if msk.any())
                )

                # Within-input shot-level L2 permutation on Dual (99 perms -> rank <= 5 for alpha=0.05)
                # Run on 1-in-24 circuits (8 circuits = 4 CX + 4 CZ, ~940 trials) for speed
                if (s % 24 == 0):
                    g_perm = np.random.default_rng([91050, *key, h])
                    obs_l2 = ((rd_dz)**2).sum() + ((rd_dxy)**2).sum()
                    tot_dz = ca_dz + cb_dz
                    tot_dxy = ca_dxy + cb_dxy
                    perm_ge = 0
                    for _p in range(99):
                        s_l2 = 0.0
                        for tot in (tot_dz, tot_dxy):
                            ca_p = np.zeros_like(tot)
                            rem = np.full(120, 150)
                            pop = np.full(120, 300)
                            for col in range(63):
                                k_col = tot[:, col]
                                nz = (k_col > 0) & (rem > 0) & (pop > rem)
                                if nz.any():
                                    ca_p[nz, col] = g_perm.hypergeometric(k_col[nz], pop[nz] - k_col[nz], rem[nz])
                                all_take = (pop == rem) & (k_col > 0)
                                if all_take.any():
                                    ca_p[all_take, col] = k_col[all_take]
                                rem -= ca_p[:, col]
                                pop -= k_col
                            ca_p[:, 63] = rem
                            diff_p = tot - 2.0 * ca_p
                            s_l2 += (diff_p * diff_p).sum()
                        if s_l2 >= obs_l2 - 1e-12:
                            perm_ge += 1
                    within_l2_rank = 1 + perm_ge
                else:
                    within_l2_rank = -1

                # Dual_ZX (ZZZZZZ + XXXXXX), 150 shots/basis
                ca_zx_x, cb_zx_x = draw_counts(pa_x, pb_x, 150, 91003)
                rd_zx_x = cb_zx_x.astype(float) - ca_zx_x
                z_zx_x = rd_zx_x @ M.wal
                T_zx = calc(z_dz, 150, sig) + calc(z_zx_x, 150, sig)
                ZX_D21 = M.rank(T_zx[:, :21].sum(1))
                ZX_D63 = M.rank(T_zx.sum(1))
                ZX_H63 = M.rank(((sig @ rd_dz)**2).sum(1) + ((sig @ rd_zx_x)**2).sum(1))
                T_zx_xi = calc_strat(z_dz, 150, sig, sg_all) + calc_strat(z_zx_x, 150, sig, sg_all)
                ZX_D63_xi = M.rank(T_zx_xi.sum(1))

                # MUB3 (ZZZZZZ + XXXXXX + YYYYYY), 100 shots/basis
                ca_m_z, cb_m_z = draw_counts(pa_z, pb_z, 100, 91004)
                ca_m_x, cb_m_x = draw_counts(pa_x, pb_x, 100, 91005)
                ca_m_y, cb_m_y = draw_counts(pa_y, pb_y, 100, 91006)
                rd_mz = cb_m_z.astype(float) - ca_m_z
                rd_mx = cb_m_x.astype(float) - ca_m_x
                rd_my = cb_m_y.astype(float) - ca_m_y
                T_m3 = calc(rd_mz @ M.wal, 100, sig) + calc(rd_mx @ M.wal, 100, sig) + calc(rd_my @ M.wal, 100, sig)
                M3_D21 = M.rank(T_m3[:, :21].sum(1))
                M3_D63 = M.rank(T_m3.sum(1))
                M3_H63 = M.rank(((sig @ rd_mz)**2).sum(1) + ((sig @ rd_mx)**2).sum(1) + ((sig @ rd_my)**2).sum(1))
                T_m3_xi = calc_strat(rd_mz @ M.wal, 100, sig, sg_all) + calc_strat(rd_mx @ M.wal, 100, sig, sg_all) + calc_strat(rd_my @ M.wal, 100, sig, sg_all)
                M3_D63_xi = M.rank(T_m3_xi.sum(1))

                # Single-qubit marginal J_6 at m=20 (first & energy) using exact saved pilot path
                path = P[uid, 20, h]
                ix = M.coords[int(path['k'])]
                sgn = int(path['sign'])
                S20 = np.ascontiguousarray(sig[:, 20:])
                state20 = np.vstack([a_all[20:], b_all[20:]])
                res_j = {}
                for mode in ('first', 'energy'):
                    b_sel = int(path[mode])
                    cnts = M.sample(key, h, 20, b_sel, ix, state20)
                    aa, bb = cnts.reshape(2, -1, 64).astype(float)
                    rd_j = bb - aa
                    zz = rd_j @ M.wal
                    dot = S20 @ zz
                    f1 = M.rank(dot[:, ix] * sgn)
                    dot2 = dot * dot
                    dot2 /= np.sum(zz * zz, axis=0) + 100 * 99 * 0.09
                    j1 = M.rank(dot2[:, ix])
                    j6 = M.rank(dot2[:, :6].sum(1))
                    j21 = M.rank(dot2[:, :21].sum(1))
                    j63 = M.rank(dot2.sum(1))
                    h63 = M.rank(((S20 @ rd_j)**2).sum(1))
                    res_j[mode] = (f1, j1, j6, j21, j63, h63)

                out_rows.append([
                    f, s, edge, c, rep, h,
                    D6, D21, D63, HD63, D21_xi, D63_xi, HD63_xi, within_l2_rank,
                    ZX_D21, ZX_D63, ZX_H63, ZX_D63_xi,
                    M3_D21, M3_D63, M3_H63, M3_D63_xi,
                    *res_j['first'], *res_j['energy']
                ])

                if baselines_only:
                    continue

                # 2. Readout noise sweep e in {0.0, 0.01, 0.03, 0.05}
                for e in (0.0, 0.01, 0.03, 0.05):
                    paz_e, pbz_e = sample_probs(ROT_Z, e)
                    paxy_e, pbxy_e = sample_probs(ROT_XY, e)
                    caz_e, cbz_e = draw_counts(paz_e, pbz_e, 150, 92001 + int(e * 1000))
                    caxy_e, cbxy_e = draw_counts(paxy_e, pbxy_e, 150, 92101 + int(e * 1000))
                    rdz_e = cbz_e.astype(float) - caz_e
                    rdxy_e = cbxy_e.astype(float) - caxy_e
                    Te = calc(rdz_e @ M.wal, 150, sig) + calc(rdxy_e @ M.wal, 150, sig)
                    e_D21 = M.rank(Te[:, :21].sum(1))
                    e_D63 = M.rank(Te.sum(1))
                    e_HD63 = M.rank(((sig @ rdz_e)**2).sum(1) + ((sig @ rdxy_e)**2).sum(1))

                    # Also J (energy, m=20) under readout noise e
                    b_sel = int(path['energy'])
                    rot_e = M.rotators[b_sel]
                    pa_je = abs(a_all[20:] @ rot_e)**2; pa_je /= pa_je.sum(1, keepdims=True)
                    pb_je = abs(b_all[20:] @ rot_e)**2; pb_je /= pb_je.sum(1, keepdims=True)
                    if e > 0.0:
                        cm = CMAT[e]
                        pa_je = pa_je @ cm
                        pb_je = pb_je @ cm
                    g_je = np.random.default_rng([93001 + int(e * 1000), *key, h])
                    ca_je = g_je.multinomial(300, pa_je)
                    cb_je = g_je.multinomial(300, pb_je)
                    rd_je = cb_je.astype(float) - ca_je
                    zz_e = rd_je @ M.wal
                    dot_e = S20 @ zz_e
                    e_E1 = M.rank(dot_e[:, ix] * sgn)
                    dot2_e = dot_e * dot_e
                    dot2_e /= np.sum(zz_e * zz_e, axis=0) + 100 * 99 * 0.09
                    e_E6 = M.rank(dot2_e[:, :6].sum(1))
                    e_E21 = M.rank(dot2_e[:, :21].sum(1))
                    e_E63 = M.rank(dot2_e.sum(1))
                    e_EH63 = M.rank(((S20 @ rd_je)**2).sum(1))

                    noise_rows.append([
                        f, s, edge, c, rep, h, e,
                        e_D21, e_D63, e_HD63,
                        e_E1, e_E6, e_E21, e_E63, e_EH63
                    ])
    return out_rows, noise_rows

if __name__ == '__main__':
    t0 = time.time()
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    baselines_only = '--baselines-only' in sys.argv[1:]
    n_jobs = int(args[0]) if args else len(M.jobs)
    jobs = [(f, s, baselines_only) for f, s in M.jobs[:n_jobs]]
    all_out, all_noise = [], []
    with ProcessPoolExecutor() as ex:
        for o, n in ex.map(run_job, jobs):
            all_out.extend(o)
            all_noise.extend(n)
    out_dir = M.r / 'results'
    with (out_dir / 'control_baselines.csv').open('w', newline='') as fp:
        w = csv.writer(fp)
        w.writerow([
            'family', 'seed', 'edge', 'case', 'rep', 'draw',
            'D6', 'D21', 'D63', 'HD63', 'D21_xi', 'D63_xi', 'HD63_xi', 'within_l2_rank',
            'ZX_D21', 'ZX_D63', 'ZX_H63', 'ZX_D63_xi',
            'M3_D21', 'M3_D63', 'M3_H63', 'M3_D63_xi',
            'F', 'J1', 'J6', 'J21', 'J63', 'JH63',
            'EF', 'E1', 'E6', 'E21', 'E63', 'EH63'
        ])
        w.writerows(all_out)
    if not baselines_only:
        with (out_dir / 'control_noise.csv').open('w', newline='') as fp:
            w = csv.writer(fp)
            w.writerow([
                'family', 'seed', 'edge', 'case', 'rep', 'draw', 'e',
                'D21', 'D63', 'HD63', 'E1', 'E6', 'E21', 'E63', 'EH63'
            ])
            w.writerows(all_noise)
    print(f'Done {n_jobs} jobs in {time.time() - t0:.2f}s: {len(all_out)} baseline rows, {len(all_noise)} noise rows')
