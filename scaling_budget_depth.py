"""Supplementary scaling, budget-sensitivity and fault-depth experiments:
1) Total preparation budget sweep B in {14400, 36000, 72000, 144000} across all 192 six-qubit circuits
2) Early- and middle-layer fault propagation (binary rank r in {0..6}, testing r >= 3) across 64 six-qubit circuits
3) Qubit-count scaling q in {4, 6, 8, 10} at fixed budget B = 72,000 (24 CX chains + 24 CZ ladders per q)
"""
import os, sys, csv, json, time, itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[k] = '1'
import numpy as np
from scipy.optimize import minimize
import model as M

ROOT = Path(__file__).resolve().parent
REC = ROOT / 'records'
RES = ROOT / 'results'

def make_rot6(bstr):
    return np.ascontiguousarray(M.tensor([M.rot[a] for a in bstr]).T, complex)

ROT6_Z = make_rot6('ZZZZZZ')
ROT6_XY = make_rot6('XXXXYY')

def calc(x, N, sig):
    v = sig @ x
    return v**2 / ((x * x).sum(0) + len(x) * (len(x) - 1) * (N * 1e-3)**2)

# ==============================================================================
# 1. BUDGET SENSITIVITY SWEEP (all 192 six-qubit circuits, h=0)
# ==============================================================================
def budget_job(job):
    f, s = job
    rows = []
    for edge, c, u, v in M.make(f, s):
        for rep in range(1 if c else 2):
            key = (s, edge, c, rep)
            blocks = [M.inputs(key, t, n) for t, n in ((20, 20), (30, 10), (40, 10), (100, 80))]
            x_all = np.vstack(blocks)
            a_all = x_all @ u.T
            b_all = x_all @ v.T
            sig = M.rng(key, 200, 0).choice([-1., 1.], (1000, 120))
            sig[0] = 1.
            paz = abs(a_all @ ROT6_Z)**2; paz /= paz.sum(1, keepdims=True)
            pbz = abs(b_all @ ROT6_Z)**2; pbz /= pbz.sum(1, keepdims=True)
            paxy = abs(a_all @ ROT6_XY)**2; paxy /= paxy.sum(1, keepdims=True)
            pbxy = abs(b_all @ ROT6_XY)**2; pbxy /= pbxy.sum(1, keepdims=True)

            for shots_per_basis in (30, 75, 150, 300):  # B = 14400, 36000, 72000, 144000
                g1 = np.random.default_rng([94000 + shots_per_basis, *key, 0])
                g2 = np.random.default_rng([95000 + shots_per_basis, *key, 0])
                caz = g1.multinomial(shots_per_basis, paz)
                cbz = g1.multinomial(shots_per_basis, pbz)
                caxy = g2.multinomial(shots_per_basis, paxy)
                cbxy = g2.multinomial(shots_per_basis, pbxy)
                rdz = cbz.astype(float) - caz
                rdxy = cbxy.astype(float) - caxy
                Td = calc(rdz @ M.wal, shots_per_basis, sig) + calc(rdxy @ M.wal, shots_per_basis, sig)
                d6 = M.rank(Td[:, :6].sum(1))
                d21 = M.rank(Td[:, :21].sum(1))
                d63 = M.rank(Td.sum(1))
                hd63 = M.rank(((sig @ rdz)**2).sum(1) + ((sig @ rdxy)**2).sum(1))
                rows.append([f, s, edge, c, rep, shots_per_basis * 480, d6, d21, d63, hd63])
    return rows

# ==============================================================================
# 2. EARLY- AND MIDDLE-LAYER FAULT PROPAGATION (r in {0..6}, 32 CX + 32 CZ)
# ==============================================================================
def gf2_rank(vecs, nbits=6):
    basis = []
    for v in vecs:
        x = int(v)
        for b in basis:
            x = min(x, x ^ b)
        if x:
            basis.append(x)
            basis.sort(reverse=True)
    return len(basis)

DIAG6 = np.array([M.wal[:, i] for i in range(63)])  # (63, 64)

DIFF_MASK6 = (DIAG6[:, :, None] != DIAG6[:, None, :])  # (63, 64, 64)

def binary_rank_and_verify(W):
    nz = np.argwhere(np.abs(W) > 1e-9)
    xors = set(int(y ^ z) for y, z in nz if y != z)
    r = gf2_rank(xors, 6)
    # Direct nonnegative commutator norm ||[D_s, W]||_F^2 = 4 sum_{chi_s(y)!=chi_s(z)} |W_{yz}|^2 (no cancellation)
    W2 = np.abs(W)**2
    comm_sq = 4.0 * np.einsum('syz,yz->s', DIFF_MASK6, W2)
    comm_norm = np.sqrt(comm_sq)
    resp = int(np.count_nonzero(comm_norm > 1e-8))
    expected = (1 << 6) - (1 << (6 - r))
    assert resp == expected, (r, resp, expected, float(comm_norm.min()), float(comm_norm.max()))
    return r

def make_layered(f, s):
    t = np.array(json.loads((REC / 'parameters' / f'{s}.json').read_bytes())).reshape(-1, 6, 2)
    L = len(t)
    def one(row, site=-1):
        return M.tensor([M.axis('Z', z) @ M.axis('Y', y + 0.2 * (j == site)) for j, (y, z) in enumerate(row)])
    def block(u, index=-1, c=0):
        for i, (a, b) in enumerate(M.gates[f]):
            u = M.ent(f, i, c if i == index else 0) @ u
            if f == 'ladder' and i == index and c in [1, 2, 3]:
                v = [0, .18, .38, .65][c] / 2
                u = np.cos(v) * u - 1j * np.sin(v) * (M.duo(a, b, 'YZ') @ u)
        return u

    # Reference unitary
    ref = np.eye(64, dtype=complex)
    for l in range(L):
        ref = block(one(t[l]) @ ref)

    for l_idx in range(L):
        for i, (a, b) in enumerate(M.gates[f]):
            for c in range(6):
                if c == 0:
                    v = ref
                else:
                    u_cur = np.eye(64, dtype=complex)
                    for l in range(L):
                        if l != l_idx:
                            u_cur = block(one(t[l]) @ u_cur)
                        else:
                            if c <= 3:
                                u_cur = block(one(t[l]) @ u_cur, i, c)
                            elif c == 4:
                                u_cur = block(one(t[l]) @ u_cur)
                                z = 0.2 if f == 'chain' else 0.175
                                u_cur = np.cos(z) * u_cur - 1j * np.sin(z) * M.duo(a, b, 'ZZ' if f == 'chain' else 'XX') @ u_cur
                            elif f == 'chain':
                                u_cur = block(one(t[l], a) @ u_cur)
                            else:
                                u_cur = block(one(t[l]) @ u_cur)
                                u_cur = np.cos(0.095) * u_cur - 1j * np.sin(0.095) * M.duo(a, b, 'IX') @ u_cur
                    v = u_cur
                assert abs(v.conj().T @ v - np.eye(64)).max() < 1e-10
                yield l_idx, i, c, ref, v

def depth_job(job):
    f, s = job
    BZ = ROT6_Z.T
    BXY = ROT6_XY.T
    assert abs(BZ @ BZ.conj().T - np.eye(64)).max() < 1e-12
    assert abs(BXY @ BXY.conj().T - np.eye(64)).max() < 1e-12
    rows = []
    for l_idx, edge, c, u, v in make_layered(f, s):
        rel = v @ u.conj().T
        rz = binary_rank_and_verify(BZ @ rel @ BZ.conj().T) if c > 0 else 0
        rxy = binary_rank_and_verify(BXY @ rel @ BXY.conj().T) if c > 0 else 0
        n_reps = 1 if c > 0 else 2
        for rep in range(n_reps):
            key = (s, 1000 + l_idx * 100 + edge, c, rep)
            blocks = [M.inputs(key, t, n) for t, n in ((20, 20), (30, 10), (40, 10), (100, 80))]
            x_all = np.vstack(blocks)
            a_all = x_all @ u.T
            b_all = x_all @ v.T
            sig = M.rng(key, 200, 0).choice([-1., 1.], (1000, 120))
            sig[0] = 1.
            paz = abs(a_all @ ROT6_Z)**2; paz /= paz.sum(1, keepdims=True)
            pbz = abs(b_all @ ROT6_Z)**2; pbz /= pbz.sum(1, keepdims=True)
            paxy = abs(a_all @ ROT6_XY)**2; paxy /= paxy.sum(1, keepdims=True)
            pbxy = abs(b_all @ ROT6_XY)**2; pbxy /= pbxy.sum(1, keepdims=True)
            g1 = np.random.default_rng([96001, *key, 0])
            g2 = np.random.default_rng([96002, *key, 0])
            caz = g1.multinomial(150, paz); cbz = g1.multinomial(150, pbz)
            caxy = g2.multinomial(150, paxy); cbxy = g2.multinomial(150, pbxy)
            rdz = cbz.astype(float) - caz; rdxy = cbxy.astype(float) - caxy
            Td = calc(rdz @ M.wal, 150, sig) + calc(rdxy @ M.wal, 150, sig)
            rows.append([
                f, s, l_idx, edge, c, rep, rz, rxy, max(rz, rxy),
                M.rank(Td[:, :6].sum(1)),
                M.rank(Td[:, :21].sum(1)),
                M.rank(Td.sum(1)),
                M.rank(((sig @ rdz)**2).sum(1) + ((sig @ rdxy)**2).sum(1))
            ])
    return rows

# ==============================================================================
# 3. QUBIT-COUNT SCALING q in {4, 6, 8, 10} at FIXED BUDGET B = 72,000
# ==============================================================================
def get_gates_q(f, q):
    if f == 'chain':
        evens = [(i, i + 1) for i in range(0, q - 1, 2)]
        odds = [(i, i + 1) for i in range(1, q - 1, 2)]
        return evens + odds
    else:
        h = q // 2
        rungs = [(i, i + h) for i in range(h)]
        # Match q=6 order: (0,3),(1,4),(2,5), (0,1),(4,5), (1,2),(3,4)
        evens = [(i, i + 1) for i in range(0, h - 1, 2)] + [(h + i + 1, h + i + 2) if (h % 2 == 1 and i == 0 and h == 3) else (h + i, h + i + 1) for i in range(0, h - 1, 2)]
        # Clean general two-rail ladder edges (for q=6 we use exact M.gates['ladder']!)
        if q == 6:
            return M.gates['ladder']
        rail1 = [(i, i + 1) for i in range(0, h - 1, 2)] + [(i, i + 1) for i in range(1, h - 1, 2)]
        rail2 = [(h + i, h + i + 1) for i in range(0, h - 1, 2)] + [(h + i, h + i + 1) for i in range(1, h - 1, 2)]
        return rungs + rail1 + rail2

def apply_1q(states, U2, q, site):
    # states: (N, 2^q)
    N = states.shape[0]
    st = states.reshape([N] + [2] * q)
    st = np.moveaxis(st, 1 + site, -1)
    st = st @ U2.T
    st = np.moveaxis(st, -1, 1 + site)
    return st.reshape(N, 1 << q)

def apply_2q(states, U4, q, a, b):
    N = states.shape[0]
    st = states.reshape([N] + [2] * q)
    st = np.moveaxis(st, [1 + a, 1 + b], [-2, -1])
    shp = st.shape[:-2]
    st = (st.reshape(*shp, 4) @ U4.T).reshape(*shp, 2, 2)
    st = np.moveaxis(st, [-2, -1], [1 + a, 1 + b])
    return st.reshape(N, 1 << q)

def gate_2q_matrix(f, c=0):
    if f == 'ladder':
        cz = np.diag([1., 1., 1., -1.]).astype(complex)
        if c in [1, 2, 3]:
            v = [0, .18, .38, .65][c] / 2
            yz = np.kron(M.P['Y'], M.P['Z'])
            return (np.cos(v) * np.eye(4) - 1j * np.sin(v) * yz) @ cz
        return cz
    else:
        cx = np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]], dtype=complex)
        if c in [1, 2, 3]:
            ph = np.exp(1j * [0, .2, .5, .8][c])
            # ctrl=1 subspace (indices 2,3): cx + ((1-ph)/2)*(I2 - X)
            sub = np.array([[0,1],[1,0]], complex) + ((1 - ph) / 2) * np.array([[1,-1],[-1,1]], complex)
            out = np.eye(4, dtype=complex)
            out[2:, 2:] = sub
            return out
        return cx

def inputs_q(rng_obj, n, q):
    x = rng_obj.normal(rng_obj.choice([-.65, .65], size=(n, 1)), .35, (n, q)) * 0.5
    v = np.ones((n, 1), dtype=complex)
    for col in x.T:
        v = np.einsum('ij,ik->ijk', v, np.stack((np.cos(col), np.sin(col)), axis=1)).reshape(n, -1)
    return v

def forward_states(x_states, params, f, q, glist, fault_edge=-1, fault_c=0):
    L = params.shape[0]
    st = x_states.copy()
    for l in range(L):
        is_last = (l == L - 1)
        for j in range(q):
            y, z = params[l, j]
            if is_last and fault_c == 5 and f == 'chain' and j == glist[fault_edge][0]:
                y = y + 0.2
            U1 = M.axis('Z', z) @ M.axis('Y', y)
            st = apply_1q(st, U1, q, j)
        for ei, (a, b) in enumerate(glist):
            use_c = fault_c if (is_last and ei == fault_edge and fault_c in [1, 2, 3]) else 0
            st = apply_2q(st, gate_2q_matrix(f, use_c), q, a, b)
        if is_last and fault_c == 4:
            a, b = glist[fault_edge]
            z = 0.2 if f == 'chain' else 0.175
            gen = np.kron(M.P['Z'], M.P['Z']) if f == 'chain' else np.kron(M.P['X'], M.P['X'])
            U4 = np.cos(z) * np.eye(4) - 1j * np.sin(z) * gen
            st = apply_2q(st, U4, q, a, b)
        elif is_last and fault_c == 5 and f == 'ladder':
            a, b = glist[fault_edge]
            U1 = np.cos(0.095) * np.eye(2) - 1j * np.sin(0.095) * M.P['X']
            st = apply_1q(st, U1, q, b)
    return st

def fit_or_load_params(f, q, idx_i):
    if q == 6:
        s = (281700 if f == 'chain' else 281900) + idx_i
        return np.array(json.loads((REC / 'parameters' / f'{s}.json').read_bytes())).reshape(-1, 6, 2)
    g = np.random.default_rng([20261220, q, 1 if f == 'chain' else 2, idx_i])
    if f == 'ladder':
        return g.uniform(-np.pi, np.pi, (4, q, 2))
    # Train 3-layer CX chain classifier with L-BFGS-B (up to 50 iterations) using exact reverse-mode adjoint gradient
    glist = get_gates_q('chain', q)
    x_neg = g.normal(-0.65, 0.35, (60, q)) * 0.5
    x_pos = g.normal(+0.65, 0.35, (60, q)) * 0.5
    x_tr = np.vstack([x_neg, x_pos])
    y_tr = np.concatenate([np.zeros(60), np.ones(60)])
    sgn_y = 2.0 * y_tr - 1.0
    v_tr = np.ones((120, 1), dtype=complex)
    for col in x_tr.T:
        v_tr = np.einsum('ij,ik->ijk', v_tr, np.stack((np.cos(col), np.sin(col)), axis=1)).reshape(120, -1)
    z0_diag = np.where((np.arange(1 << q) >> (q - 1)) & 1, -1.0, 1.0)
    cx_mat = gate_2q_matrix('chain', 0)
    gen_y = -0.5j * M.P['Y']
    gen_z = -0.5j * M.P['Z']
    theta0 = g.normal(0.0, 0.4, 3 * q * 2)

    def loss_and_grad(th):
        pars = th.reshape(3, q, 2)
        psi = forward_states(v_tr, pars, 'chain', q, glist)
        probs = np.abs(psi)**2
        exp_z0 = probs @ z0_diag
        u_arg = -4.0 * sgn_y * exp_z0
        loss = float(np.mean(np.logaddexp(0.0, u_arg)))
        sigm = 1.0 / (1.0 + np.exp(-np.clip(u_arg, -40.0, 40.0)))
        w_n = (-4.0 * sgn_y / 120.0) * sigm
        lam = (w_n[:, None] * z0_diag[None, :]) * psi
        grads = np.zeros((3, q, 2), dtype=float)
        for l in (2, 1, 0):
            for a, b in reversed(glist):
                psi = apply_2q(psi, cx_mat, q, a, b)
                lam = apply_2q(lam, cx_mat, q, a, b)
            for j in range(q - 1, -1, -1):
                y, z = pars[l, j]
                dpsi_z = apply_1q(psi, gen_z, q, j)
                grads[l, j, 1] = 2.0 * float(np.real(np.vdot(lam, dpsi_z)))
                uz_inv = M.axis('Z', -z)
                psi = apply_1q(psi, uz_inv, q, j)
                lam = apply_1q(lam, uz_inv, q, j)
                dpsi_y = apply_1q(psi, gen_y, q, j)
                grads[l, j, 0] = 2.0 * float(np.real(np.vdot(lam, dpsi_y)))
                uy_inv = M.axis('Y', -y)
                psi = apply_1q(psi, uy_inv, q, j)
                lam = apply_1q(lam, uy_inv, q, j)
        return loss, grads.ravel()

    res = minimize(loss_and_grad, theta0, method='L-BFGS-B', jac=True, options={'maxiter': 50})
    return res.x.reshape(3, q, 2)

def fwht_rows(arr):
    # In-place-style Fast Walsh-Hadamard Transform along axis 1: (N, 2^q) -> (N, 2^q)
    # Column m corresponds to chi_m(y) = (-1)^{popcount(m & y)}
    h = arr.copy()
    d = h.shape[1]
    step = 1
    while step < d:
        h = h.reshape(h.shape[0], -1, 2, step)
        u = h[:, :, 0, :].copy()
        v = h[:, :, 1, :].copy()
        h[:, :, 0, :] = u + v
        h[:, :, 1, :] = u - v
        h = h.reshape(arr.shape[0], d)
        step <<= 1
    return h

def rotate_basis_probs(states, basis_str, q):
    st = states.copy()
    for j, ax in enumerate(basis_str):
        if ax != 'Z':
            # In model.py: p = abs(states @ rotators[b])**2 where rotators[b] = tensor(rot[a]).T
            # So row vector states @ rot[a].T => apply_1q with U2 = rot[a]
            st = apply_1q(st, M.rot[ax], q, j)
    p = np.abs(st)**2
    p /= p.sum(axis=1, keepdims=True)
    return p

def scaling_job(job):
    f, q, idx_i = job
    params = fit_or_load_params(f, q, idx_i)
    glist = get_gates_q(f, q)
    # Dual bases for general q: Z^q and X^{ceil(2q/3)} Y^{floor(q/3)} (exact ZZZZZZ + XXXXYY at q=6)
    nx = (2 * q + 2) // 3
    b1 = 'Z' * q
    b2 = 'X' * nx + 'Y' * (q - nx)
    # Precompute mask weights for 1..2^q-1
    dim = 1 << q
    popcounts = np.array([m.bit_count() for m in range(dim)])
    w1_idx = np.flatnonzero(popcounts == 1)
    w12_idx = np.flatnonzero((popcounts >= 1) & (popcounts <= 2))
    wall_idx = np.flatnonzero(popcounts >= 1)

    # Evaluate up to 5 edges (all edges if <=5, or first 5 edges / evenly spaced? Use all edges for q<=6, 5 representative edges for q>=8)
    edge_indices = list(range(len(glist))) if len(glist) <= 5 else np.linspace(0, len(glist) - 1, 5, dtype=int).tolist()
    rows = []
    for ei in edge_indices:
        for c in range(6):
            n_reps = 1 if c > 0 else 2
            for rep in range(n_reps):
                g_in = np.random.default_rng([97000, q, 1 if f == 'chain' else 2, idx_i, ei, c, rep])
                x_st = inputs_q(g_in, 120, q)
                st_ref = forward_states(x_st, params, f, q, glist, -1, 0)
                st_cand = st_ref if c == 0 else forward_states(x_st, params, f, q, glist, ei, c)

                p1a = rotate_basis_probs(st_ref, b1, q); p1b = rotate_basis_probs(st_cand, b1, q)
                p2a = rotate_basis_probs(st_ref, b2, q); p2b = rotate_basis_probs(st_cand, b2, q)

                g_s = np.random.default_rng([97100, q, 1 if f == 'chain' else 2, idx_i, ei, c, rep])
                c1a = g_s.multinomial(150, p1a); c1b = g_s.multinomial(150, p1b)
                c2a = g_s.multinomial(150, p2a); c2b = g_s.multinomial(150, p2b)
                occ = 0.25 * ((c1a > 0).sum(1).mean() + (c1b > 0).sum(1).mean() + (c2a > 0).sum(1).mean() + (c2b > 0).sum(1).mean())

                sig = g_s.choice([-1., 1.], (1000, 120)); sig[0] = 1.
                rd1 = c1b.astype(float) - c1a
                rd2 = c2b.astype(float) - c2a

                t0_all = time.perf_counter()
                z1 = fwht_rows(rd1)[:, wall_idx]
                z2 = fwht_rows(rd2)[:, wall_idx]
                Td = calc(z1, 150, sig) + calc(z2, 150, sig)
                r_all = M.rank(Td.sum(1))
                dt_all_ms = (time.perf_counter() - t0_all) * 1000.0

                # Weight-1 and weight<=2 positions inside wall_idx (since wall_idx is 1..dim-1, index m-1)
                r_w1 = M.rank(Td[:, w1_idx - 1].sum(1))
                r_w12 = M.rank(Td[:, w12_idx - 1].sum(1))

                t0_h = time.perf_counter()
                # Sparse/occupied-column histogram statistic
                nz1 = np.any(rd1 != 0, axis=0)
                nz2 = np.any(rd2 != 0, axis=0)
                r_hd = M.rank(((sig @ rd1[:, nz1])**2).sum(1) + ((sig @ rd2[:, nz2])**2).sum(1))
                dt_h_ms = (time.perf_counter() - t0_h) * 1000.0

                rows.append([
                    f, q, idx_i, ei, c, rep,
                    r_w1, r_w12, r_all, r_hd,
                    round(float(occ), 3), round(dt_all_ms, 4), round(dt_h_ms, 4)
                ])
    return rows

if __name__ == '__main__':
    t_start = time.time()
    only_scaling = '--only-scaling' in sys.argv[1:]
    if not only_scaling and '--skip-budget' not in sys.argv[1:]:
        # 1. Budget sweep (192 circuits)
        print('Running 1/3: Budget sweep across 192 circuits...', flush=True)
        t0 = time.time()
        b_rows = []
        with ProcessPoolExecutor() as ex:
            for r in ex.map(budget_job, M.jobs):
                b_rows.extend(r)
        with (RES / 'budget_sweep.csv').open('w', newline='') as fp:
            w = csv.writer(fp)
            w.writerow(['family', 'seed', 'edge', 'case', 'rep', 'budget', 'D6', 'D21', 'D63', 'HD63'])
            w.writerows(b_rows)
        print(f'  Budget sweep done in {time.time()-t0:.1f}s ({len(b_rows)} rows)', flush=True)

    if not only_scaling:
        # 2. Early/middle-layer fault propagation (32 CX + 32 CZ = 64 circuits)
        print('Running 2/3: Early/middle-layer fault propagation across 64 circuits...', flush=True)
        t0 = time.time()
        d_jobs = [(a, st + i) for i in range(32) for a, st in [('chain', 281700), ('ladder', 281900)]]
        d_rows = []
        with ProcessPoolExecutor() as ex:
            for r in ex.map(depth_job, d_jobs):
                d_rows.extend(r)
        with (RES / 'fault_depth.csv').open('w', newline='') as fp:
            w = csv.writer(fp)
            w.writerow(['family', 'seed', 'layer', 'edge', 'case', 'rep', 'r_Z', 'r_XY', 'r_max', 'D6', 'D21', 'D63', 'HD63'])
            w.writerows(d_rows)
        print(f'  Fault depth done in {time.time()-t0:.1f}s ({len(d_rows)} rows)', flush=True)

    # 3. Qubit-count scaling q in {4, 6, 8, 10} (24 CX + 24 CZ per q = 192 circuits)
    print('Running 3/3: Qubit scaling q in {4, 6, 8, 10} across 192 circuits...', flush=True)
    t0 = time.time()
    s_jobs = [(f, q, i) for q in (4, 6, 8, 10) for f in ('chain', 'ladder') for i in range(24)]
    s_rows = []
    with ProcessPoolExecutor() as ex:
        for r in ex.map(scaling_job, s_jobs):
            s_rows.extend(r)
    with (RES / 'qubit_scaling.csv').open('w', newline='') as fp:
        w = csv.writer(fp)
        w.writerow(['family', 'q', 'circuit_idx', 'edge', 'case', 'rep', 'Dw1', 'Dw12', 'Dall', 'HD', 'occupied_words', 'ms_all', 'ms_hist'])
        w.writerows(s_rows)
    print(f'  Qubit scaling done in {time.time()-t0:.1f}s ({len(s_rows)} rows)', flush=True)
    print(f'ALL DONE in {time.time()-t_start:.1f}s', flush=True)
