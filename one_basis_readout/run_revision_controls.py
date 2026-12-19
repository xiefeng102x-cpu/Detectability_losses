"""Exact same-record direct 64-cell histogram (H63) & input-cancellation check.
Verifies blake2b digests against stored paths/*.csv and uses identical row signs."""
import os, sys, csv, hashlib
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k] = '1'
from concurrent.futures import ProcessPoolExecutor
import numpy as np

BASE = Path(r"d:\Project\Python\Blackdoor\paper22\track1_circuit_budget_assurance")
STUDY = BASE / "readout_full_20261219" / "work" / "Analysis" / "study"
OUT_DIR = BASE / "readout_qst_20261218" / "checks"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(STUDY))
import simulate as src

def one_circuit(job):
    f, s = job
    fixed = {(x['id'], int(x['m'])): x for x in src.load(STUDY / 'selection' / f'{s}.csv')}
    stored = {(x['id'], int(x['m']), int(x['draw'])): x for x in src.load(STUDY / 'paths' / f'{s}.csv')}
    # Output accumulators: for m in (20,30,40), alt vs null: [J63, H63, U21, J21]
    alt = {20: [], 30: [], 40: []}
    nul = {20: [], 30: [], 40: []}
    # Cancellation diagnostic on 256 deterministic mixture inputs per (e, c>0) in basis ZZZZZZ and scheduled 15 bases
    g_in = np.random.default_rng([20261219, s])
    x_ang = g_in.normal(g_in.choice([-.65, .65], size=(256, 1)), .35, (256, 6)) * .5
    vin = np.ones((256, 1))
    for col in x_ang.T:
        vin = np.einsum('ij,ik->ijk', vin, np.stack((np.cos(col), np.sin(col)), axis=1)).reshape(256, -1)

    canc = []  # (r_dim, mean_sq_low, sq_mean_low, mean_sq_hi, sq_mean_hi)
    for e, c, u, v in src.make(f, s):
        if c > 0:
            y0 = vin @ u.T
            y1 = vin @ v.T
            W_raw = v @ u.conj().T
            for jb, rot in enumerate(src.rotators):
                # Check responsive masks via W = B V U^\dagger B^\dagger
                # rot is B^T so B = rot.T -> W = rot.conj().T @ W_raw @ rot ? Let's check p = |y @ rot|^2:
                # If state row is psi, psi @ rot gives amplitudes in basis, so U_basis = rot.T, meaning D_s in computational basis corresponds to rot^* D_s rot^T
                W = rot.conj().T @ W_raw @ rot
                nz = np.argwhere(np.abs(W) > 1e-10)
                xors = set(int(a ^ b) for a, b in nz if a != b)
                # responsive masks among src.masks (63 nonempty)
                resp = np.array([any(((int(mk) & x).bit_count() % 2) == 1 for x in xors) for mk in src.masks], bool)
                n_resp = int(resp.sum())
                if n_resp > 0:
                    p0 = np.abs(y0 @ rot) ** 2
                    p1 = np.abs(y1 @ rot) ** 2
                    delta = (p1 - p0) @ src.wal  # (256, 63)
                    sq_mean = (delta.mean(0)) ** 2
                    mean_sq = (delta ** 2).mean(0)
                    lo_mask = resp[:21]
                    hi_mask = resp[21:]
                    canc.append((
                        n_resp,
                        float(sq_mean[:21][lo_mask].sum()),
                        float(mean_sq[:21][lo_mask].sum()),
                        float(sq_mean[21:][hi_mask].sum()),
                        float(mean_sq[21:][hi_mask].sum()),
                    ))

        for j in range(3 if c else 10):
            key = (s, e, c, j)
            ident = src.tag(*key)
            prefix = np.vstack([src.inputs(key, 30, 10), src.inputs(key, 40, 10)])
            for h in range(3 if c else 1):
                z = np.vstack([prefix, src.inputs(key, 100 + h, 80)])
                a_st = z @ u.T
                b_st = z @ v.T
                S = src.rng(key, 200, h).choice([-1., 1.], (1000, 120))
                S[0] = 1.0
                for m in (20, 30, 40):
                    x = fixed[ident, m]
                    ix = src.coords[int(x['k'])]
                    st_row = stored[ident, m, h]
                    states = np.vstack([a_st[m - 20:], b_st[m - 20:]])
                    sign = np.ascontiguousarray(S[:, m:])
                    b_first = int(x['first'])
                    counts = src.sample(key, h, m, b_first, ix, states)
                    digest = hashlib.blake2b(counts.tobytes(), digest_size=12).hexdigest()
                    assert digest == st_row['first_digest'], (s, ident, m, h)

                    ca, cb = counts.reshape(2, -1, 64).astype(float)
                    diff_h = cb - ca  # (n, 64)
                    # Direct 64-cell unstandardized histogram quadratic test
                    h63_stat = ((sign @ diff_h) ** 2).sum(1)
                    r_h63 = int(src.rank(h63_stat))
                    # Unstandardized 21-parity test
                    z_par = diff_h @ src.wal
                    dot_raw = (sign @ z_par) ** 2
                    r_u21 = int(src.rank(dot_raw[:, :21].sum(1)))
                    # Note: by Parseval, dot_raw.sum(1) + (sign @ diff_h.sum(1))**2 == 64 * h63_stat, and diff_h.sum(1)==0 since both arms have 300 shots!
                    r_u63 = int(src.rank(dot_raw.sum(1)))
                    assert r_u63 == r_h63, (r_u63, r_h63)

                    r_j63 = int(st_row['first_J63'])
                    r_j21 = int(st_row['first_J21'])
                    rec = (r_j63 <= 50, r_h63 <= 50, r_u21 <= 50, r_j21 <= 50)
                    (alt if c else nul)[m].append(rec)
    return f, s, {m: np.mean(alt[m], axis=0) * 100 for m in (20, 30, 40)}, {m: np.mean(nul[m], axis=0) * 100 for m in (20, 30, 40)}, canc

if __name__ == '__main__':
    with ProcessPoolExecutor(6) as ex:
        outs = list(ex.map(one_circuit, src.jobs))
    rows = []
    canc_rows = []
    for fam, start in [('chain', 281700), ('ladder', 281900)]:
        label = 'CX' if fam == 'chain' else 'CZ'
        sub = [o for o in outs if o[0] == fam]
        sub.sort(key=lambda o: o[1])
        weights = np.random.default_rng([181227, 1 if fam == 'chain' else 2]).multinomial(96, [1/96]*96, 100000) / 96
        for m in (20, 30, 40):
            A = np.array([o[2][m] for o in sub])  # (96, 4): J63, H63, U21, J21
            N = np.array([o[3][m] for o in sub])
            for idx, nm in enumerate(['J63', 'H63', 'U21', 'J21']):
                print(f"{label} m={m} {nm}: power={A[:,idx].mean():.2f}% fpr={N[:,idx].mean():.2f}%")
            for c_name, diff_vec in [
                ('J63-H63', A[:, 0] - A[:, 1]),
                ('H63-U21', A[:, 1] - A[:, 2]),
                ('J63-J21', A[:, 0] - A[:, 3]),
            ]:
                q = weights @ diff_vec
                lo, hi = np.quantile(q, [0.025, 0.975])
                lo6 = np.quantile(q, 0.05 / 6)
                rows.append(dict(
                    family=label, m=m, contrast=c_name,
                    delta=round(float(diff_vec.mean()), 4),
                    lo=round(float(lo), 4), hi=round(float(hi), 4),
                    lower6=round(float(lo6), 4),
                    J63=round(float(A[:,0].mean()), 4),
                    H63=round(float(A[:,1].mean()), 4),
                    U21=round(float(A[:,2].mean()), 4),
                    H63_fpr=round(float(N[:,1].mean()), 4),
                    U21_fpr=round(float(N[:,2].mean()), 4),
                ))
                print(f"  {c_name}: {diff_vec.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] (adj lo6={lo6:+.2f})")
        all_c = [item for o in sub for item in o[4]]
        for nr in sorted(set(x[0] for x in all_c)):
            grp = np.array([x[1:] for x in all_c if x[0] == nr])
            lo_rat = grp[:, 0].sum() / grp[:, 1].sum()
            hi_rat = grp[:, 2].sum() / grp[:, 3].sum()
            tot_sq_mean = grp[:, 0].mean() + grp[:, 2].mean()
            hi_share_sq_mean = grp[:, 2].sum() / (grp[:, 0].sum() + grp[:, 2].sum())
            hi_share_mean_sq = grp[:, 3].sum() / (grp[:, 1].sum() + grp[:, 3].sum())
            canc_rows.append(dict(
                family=label, n_responsive=nr, count=len(grp),
                low_retention=round(float(lo_rat), 4),
                high_retention=round(float(hi_rat), 4),
                high_share_signed_sq=round(float(hi_share_sq_mean), 4),
                high_share_pointwise_sq=round(float(hi_share_mean_sq), 4),
            ))
            print(f"  {label} r_masks={nr} (n={len(grp)}): low_ret={lo_rat:.3f}, high_ret={hi_rat:.3f}, hi_share_signed={hi_share_sq_mean:.3f}, hi_share_ptwise={hi_share_mean_sq:.3f}")

    with (OUT_DIR / 'same_record_histogram.csv').open('w', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    with (OUT_DIR / 'cancellation_diagnostic.csv').open('w', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=list(canc_rows[0]))
        w.writeheader(); w.writerows(canc_rows)
