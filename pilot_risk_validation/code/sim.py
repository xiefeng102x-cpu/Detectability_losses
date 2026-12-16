"""Simulation kernels adapted from the Track 1 phase 2 and 3 scripts.
Pure-state classifier, QWC measurement schedules, Monte Carlo permutation test,
Qiskit ansatz and big-endian density-matrix propagation. No file I/O.
"""
from __future__ import annotations
import math
from typing import List, Tuple, Sequence
import numpy as np
import numba as nb
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score
from qiskit import QuantumCircuit


# Single-qubit Pauli matrices
I2 = np.array([[1, 0], [0, 1]], dtype=np.complex128)
X2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Y2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
Z2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
H2 = (1.0 / math.sqrt(2.0)) * np.array([[1, 1], [1, -1]], dtype=np.complex128)
S_DAG2 = np.array([[1, 0], [0, -1j]], dtype=np.complex128)
HS_DAG2 = H2 @ S_DAG2
PAULI_MAP = {"I": I2, "X": X2, "Y": Y2, "Z": Z2}


def ry(theta: float) -> np.ndarray:
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def rz(theta: float) -> np.ndarray:
    return np.array(
        [[np.exp(-0.5j * theta), 0.0], [0.0, np.exp(0.5j * theta)]],
        dtype=np.complex128,
    )


def rx(theta: float) -> np.ndarray:
    c = math.cos(theta / 2.0)
    s = -1j * math.sin(theta / 2.0)
    return np.array([[c, s], [s, c]], dtype=np.complex128)


def kron_all(mats: Sequence[np.ndarray]) -> np.ndarray:
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def embed_single_qubit_op(n_qubits: int, target: int, op: np.ndarray) -> np.ndarray:
    mats = [op if i == target else I2 for i in range(n_qubits)]
    return kron_all(mats)


def build_cnot_matrix(n_qubits: int, control: int, target: int) -> np.ndarray:
    dim = 2 ** n_qubits
    mat = np.zeros((dim, dim), dtype=np.complex128)
    for basis in range(dim):
        c_bit = (basis >> (n_qubits - 1 - control)) & 1
        if c_bit == 1:
            flipped = basis ^ (1 << (n_qubits - 1 - target))
            mat[flipped, basis] = 1.0
        else:
            mat[basis, basis] = 1.0
    return mat


def build_approx_cnot_matrix(
    n_qubits: int, control: int, target: int, delta: float
) -> np.ndarray:
    """Approximate CNOT(control, target) via CZ decomposition with phase deviation delta."""
    dim = 2 ** n_qubits
    h_target = embed_single_qubit_op(n_qubits, target, H2)
    diag = np.ones(dim, dtype=np.complex128)
    for basis in range(dim):
        c_bit = (basis >> (n_qubits - 1 - control)) & 1
        t_bit = (basis >> (n_qubits - 1 - target)) & 1
        if c_bit == 1 and t_bit == 1:
            diag[basis] = np.exp(1j * (math.pi + delta))
    return h_target @ np.diag(diag) @ h_target


def build_rzz_matrix(n_qubits: int, q1: int, q2: int, phi: float) -> np.ndarray:
    """exp(-i * phi/2 * Z_q1 Z_q2) diagonal unitary."""
    dim = 2 ** n_qubits
    diag = np.empty(dim, dtype=np.complex128)
    for basis in range(dim):
        b1 = 1 - 2 * ((basis >> (n_qubits - 1 - q1)) & 1)
        b2 = 1 - 2 * ((basis >> (n_qubits - 1 - q2)) & 1)
        diag[basis] = np.exp(-0.5j * phi * b1 * b2)
    return np.diag(diag)


def qwc_commute(p1: str, p2: str) -> bool:
    for a, b in zip(p1, p2):
        if a != "I" and b != "I" and a != b:
            return False
    return True


def build_qwc_groups(
    pauli_names: Sequence[str],
) -> List[Tuple[str, List[int], np.ndarray]]:
    """Greedy QWC grouping returning (common_basis_str, obs_indices, eig_mat) per group."""
    if not pauli_names:
        return []
    n_qubits = len(pauli_names[0])
    dim = 2 ** n_qubits
    basis_idx = np.arange(dim, dtype=np.int64)

    groups_names: List[List[str]] = []
    groups_indices: List[List[int]] = []
    for idx, p in enumerate(pauli_names):
        placed = False
        for g_names, g_idx in zip(groups_names, groups_indices):
            if all(qwc_commute(p, q) for q in g_names):
                g_names.append(p)
                g_idx.append(idx)
                placed = True
                break
        if not placed:
            groups_names.append([p])
            groups_indices.append([idx])

    qwc_groups: List[Tuple[str, List[int], np.ndarray]] = []
    for g_names, g_idx in zip(groups_names, groups_indices):
        basis_chars = ["I"] * n_qubits
        eig_mat = np.empty((dim, len(g_names)), dtype=np.float64)
        for j, p in enumerate(g_names):
            mask = 0
            for q, ch in enumerate(p):
                if ch != "I":
                    basis_chars[q] = ch
                    mask |= 1 << (n_qubits - 1 - q)
            pc = np.zeros(dim, dtype=np.int64)
            tmp = basis_idx & mask
            while np.any(tmp):
                pc += tmp & 1
                tmp >>= 1
            eig_mat[:, j] = np.where((pc & 1) == 1, -1.0, 1.0)
        qwc_groups.append(("".join(basis_chars), g_idx, eig_mat))
    return qwc_groups



def build_w2_names(qubits: Sequence[int], n_total: int) -> List[str]:
    """Build all weight<=2 Pauli labels supported on `qubits` within an `n_total`-qubit system."""
    q_sorted = sorted(qubits)
    names: List[str] = []
    for i in q_sorted:
        for p in ("X", "Y", "Z"):
            label = ["I"] * n_total
            label[i] = p
            names.append("".join(label))
    for idx_i in range(len(q_sorted)):
        for idx_j in range(idx_i + 1, len(q_sorted)):
            i, j = q_sorted[idx_i], q_sorted[idx_j]
            for pi in ("X", "Y", "Z"):
                for pj in ("X", "Y", "Z"):
                    label = ["I"] * n_total
                    label[i] = pi
                    label[j] = pj
                    names.append("".join(label))
    return names


class QuantumSystem:
    """Hardware-efficient VQC simulator for n qubits."""

    def __init__(self, n_qubits: int, n_layers: int = 3):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.dim = 2 ** n_qubits

        self.ring_cnots = [
            build_cnot_matrix(n_qubits, i, (i + 1) % n_qubits)
            for i in range(n_qubits)
        ]
        self.entangler = np.eye(self.dim, dtype=np.complex128)
        for cnot in self.ring_cnots:
            self.entangler = cnot @ self.entangler
        # CNOT ring is a pure computational-basis permutation: precompute target index map
        self.entangler_perm = np.argmax(np.abs(self.entangler), axis=0)
        self.entangler_inv_perm = np.argsort(self.entangler_perm)

        self.z0_mat = embed_single_qubit_op(n_qubits, 0, Z2)

        self.single_z_names = [
            "".join("Z" if j == i else "I" for j in range(n_qubits))
            for i in range(n_qubits)
        ]
        self.w2_full_names = build_w2_names(range(n_qubits), n_qubits)
        self.w2_nhood_names = build_w2_names([0, 1, 2], n_qubits)
        self.w2_pair_names = build_w2_names([1, 2], n_qubits)

        self.qwc_groups = {
            "single_z": build_qwc_groups(self.single_z_names),
            "w2_full": build_qwc_groups(self.w2_full_names),
            "w2_nhood": build_qwc_groups(self.w2_nhood_names),
            "w2_pair": build_qwc_groups(self.w2_pair_names),
        }
        self.qwc_counts = {k: len(v) for k, v in self.qwc_groups.items()}

    def generate_dataset(
        self, rng: np.random.Generator, n_per_class: int = 100
    ) -> Tuple[np.ndarray, np.ndarray]:
        mu = np.full(self.n_qubits, 0.65, dtype=np.float64)
        sigma = 0.35
        x0 = rng.normal(loc=-mu, scale=sigma, size=(n_per_class, self.n_qubits))
        x1 = rng.normal(loc=+mu, scale=sigma, size=(n_per_class, self.n_qubits))
        X = np.vstack([x0, x1])
        y = np.concatenate(
            [np.zeros(n_per_class, dtype=int), np.ones(n_per_class, dtype=int)]
        )
        perm = rng.permutation(len(y))
        return X[perm], y[perm]

    def encode_batch(self, X: np.ndarray) -> np.ndarray:
        states = np.empty((len(X), self.dim), dtype=np.complex128)
        for idx, x in enumerate(X):
            gates = [ry(float(x[i])) for i in range(self.n_qubits)]
            u_enc = kron_all(gates)
            states[idx] = u_enc[:, 0]
        return states

    def build_variational_unitary(
        self,
        theta: np.ndarray,
        rzz_phi: float = 0.0,
        theta_perturb: np.ndarray | None = None,
        approx_cnot_delta: float | None = None,
    ) -> np.ndarray:
        params = theta.reshape(self.n_layers, self.n_qubits, 2).copy()
        if theta_perturb is not None:
            params = params + theta_perturb.reshape(self.n_layers, self.n_qubits, 2)

        u_total = np.eye(self.dim, dtype=np.complex128)
        for l in range(self.n_layers):
            single_gates = [
                rz(float(params[l, i, 1])) @ ry(float(params[l, i, 0]))
                for i in range(self.n_qubits)
            ]
            u_total = kron_all(single_gates) @ u_total

            if approx_cnot_delta is not None and l == self.n_layers - 1:
                approx_cnot12 = build_approx_cnot_matrix(
                    self.n_qubits, 1, 2, float(approx_cnot_delta)
                )
                for idx_c, cnot in enumerate(self.ring_cnots):
                    gate = approx_cnot12 if idx_c == 1 else cnot
                    u_total = gate @ u_total
            else:
                u_total = self.entangler @ u_total

        if abs(rzz_phi) > 1e-12:
            u_total = build_rzz_matrix(self.n_qubits, 1, 2, rzz_phi) @ u_total
        return u_total

    def train_vqc(
        self, X_train: np.ndarray, y_train: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        init_theta = rng.normal(0.0, 0.4, size=self.n_layers * self.n_qubits * 2)
        y_signed = 2.0 * y_train - 1.0
        encoded_train = self.encode_batch(X_train)

        def apply_1q_layer(states: np.ndarray, layer_params: np.ndarray) -> np.ndarray:
            n_st = states.shape[0]
            st_t = states.reshape([n_st] + [2] * self.n_qubits)
            for q in range(self.n_qubits):
                g = rz(float(layer_params[q, 1])) @ ry(float(layer_params[q, 0]))
                st_t = np.moveaxis(np.tensordot(g, st_t, axes=([1], [1 + q])), 0, 1 + q)
            return st_t.reshape(n_st, self.dim)

        def loss_fn(theta: np.ndarray) -> float:
            params = theta.reshape(self.n_layers, self.n_qubits, 2)
            states = encoded_train
            for l in range(self.n_layers):
                states = apply_1q_layer(states, params[l])
                states = states[:, self.entangler_inv_perm]
            # Z_0 expectation: +1 for first half of basis states, -1 for second half
            half = self.dim // 2
            prob0 = np.sum(np.abs(states[:, :half]) ** 2, axis=1)
            prob1 = np.sum(np.abs(states[:, half:]) ** 2, axis=1)
            z0_vals = prob0 - prob1
            logits = 4.0 * z0_vals * y_signed
            return float(np.mean(np.logaddexp(0.0, -logits)))

        maxiter = 25 if self.n_qubits >= 8 else 50
        res = minimize(loss_fn, init_theta, method="L-BFGS-B", options={"maxiter": maxiter})
        return res.x

    def run_pure_batch(
        self,
        X: np.ndarray,
        theta: np.ndarray,
        rzz_phi: float = 0.0,
        theta_perturb: np.ndarray | None = None,
        approx_cnot_delta: float | None = None,
    ) -> np.ndarray:
        encoded = self.encode_batch(X)
        u_v = self.build_variational_unitary(
            theta,
            rzz_phi=rzz_phi,
            theta_perturb=theta_perturb,
            approx_cnot_delta=approx_cnot_delta,
        )
        return encoded @ u_v.T

    def clean_accuracy_pure(self, states: np.ndarray, y: np.ndarray) -> float:
        z0 = np.real(np.einsum("ni,ij,nj->n", states.conj(), self.z0_mat, states))
        preds = (z0 >= 0.0).astype(int)
        return float(accuracy_score(y, preds))


def build_heisenberg_xxz_hamiltonian(
    n_qubits: int = 4, j_xy: float = 1.0, delta_zz: float = 1.5, h_z: float = 0.2
) -> Tuple[np.ndarray, List[Tuple[float, str]]]:
    """4-qubit open-chain Heisenberg XXZ Hamiltonian:
    H = sum_{i=0}^{n-2} (J (X_i X_{i+1} + Y_i Y_{i+1}) + Delta Z_i Z_{i+1}) + h_z sum_i Z_i.
    """
    dim = 2 ** n_qubits
    H = np.zeros((dim, dim), dtype=np.complex128)
    terms: List[Tuple[float, str]] = []

    for i in range(n_qubits - 1):
        for p_char, coeff in (("X", j_xy), ("Y", j_xy), ("Z", delta_zz)):
            label = ["I"] * n_qubits
            label[i] = p_char
            label[i + 1] = p_char
            s_lbl = "".join(label)
            terms.append((coeff, s_lbl))
            H += coeff * kron_all([PAULI_MAP[c] for c in s_lbl])

    for i in range(n_qubits):
        label = ["I"] * n_qubits
        label[i] = "Z"
        s_lbl = "".join(label)
        terms.append((h_z, s_lbl))
        H += h_z * kron_all([PAULI_MAP[c] for c in s_lbl])

    return H, terms


def precompute_qwc_probs(
    states: np.ndarray,
    qwc_groups: Sequence[Tuple[str, List[int], np.ndarray]],
) -> List[Tuple[List[int], np.ndarray, np.ndarray]]:
    """Precompute rotated basis probabilities (N, dim) for each QWC group."""
    n_states, dim = states.shape
    n_qubits = int(round(math.log2(dim)))
    prepared: List[Tuple[List[int], np.ndarray, np.ndarray]] = []
    for basis_str, g_idx, eig_mat in qwc_groups:
        rot = states.reshape([n_states] + [2] * n_qubits)
        for q, ch in enumerate(basis_str):
            if ch == "X":
                rot = np.moveaxis(np.tensordot(H2, rot, axes=([1], [1 + q])), 0, 1 + q)
            elif ch == "Y":
                rot = np.moveaxis(np.tensordot(HS_DAG2, rot, axes=([1], [1 + q])), 0, 1 + q)
        rot = rot.reshape(n_states, dim)
        probs = np.real(rot * rot.conj())
        probs = np.clip(probs, 0.0, None)
        probs /= np.sum(probs, axis=1, keepdims=True)
        prepared.append((g_idx, eig_mat, probs))
    return prepared


def build_overlapping_tomography_bases(n_qubits: int) -> List[str]:
    """Construct fixed local Pauli bases covering all w<=2 Paulis via overlapping tomography.

    - n <= 4: OA(9, 4, 3, 2) orthogonal array -> 9 fixed bases.
    - 4 < n <= 8: Partition n qubits into 4 groups of size <= 2, apply OA(9, 4, 3, 2)
      across groups (9 bases) + 6 off-diagonal pairs across within-group qubits (6 bases)
      -> 15 fixed bases total.
    """
    alphabet = ("Z", "X", "Y")
    # OA(9, 4, 3, 2): rows (a, b, a+b mod 3, a+2b mod 3) for a, b in {0, 1, 2}
    oa9_4 = [
        (a, b, (a + b) % 3, (a + 2 * b) % 3)
        for a in range(3)
        for b in range(3)
    ]

    if n_qubits <= 4:
        return ["".join(alphabet[row[q]] for q in range(n_qubits)) for row in oa9_4]

    if n_qubits <= 8:
        # Assign each qubit q to one of 4 groups of size <= 2: group_id = q // 2, slot = q % 2
        bases: List[str] = []
        for row in oa9_4:
            bases.append("".join(alphabet[row[q // 2]] for q in range(n_qubits)))
        # 6 off-diagonal pairs cover all within-group pairs simultaneously
        off_diag = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]
        for c0, c1 in off_diag:
            bases.append("".join(alphabet[c0 if (q % 2 == 0) else c1] for q in range(n_qubits)))
        return bases

    raise ValueError(f"Unsupported n_qubits={n_qubits} for overlapping tomography")


def build_overlapping_groups(
    pauli_names: Sequence[str],
    bases: Sequence[str],
) -> Tuple[List[Tuple[str, List[int], np.ndarray]], np.ndarray]:
    """Map each fixed overlapping basis to all compatible w<=2 observables and its eig_mat."""
    n_qubits = len(pauli_names[0])
    dim = 2 ** n_qubits
    basis_idx = np.arange(dim, dtype=np.int64)
    compat_counts = np.zeros(len(pauli_names), dtype=np.int64)
    groups: List[Tuple[str, List[int], np.ndarray]] = []

    for basis_str in bases:
        g_idx: List[int] = []
        g_names: List[str] = []
        for idx, p in enumerate(pauli_names):
            if all(p[q] == "I" or p[q] == basis_str[q] for q in range(n_qubits)):
                g_idx.append(idx)
                g_names.append(p)
                compat_counts[idx] += 1

        eig_mat = np.empty((dim, len(g_names)), dtype=np.float64)
        for j, p in enumerate(g_names):
            mask = 0
            for q, ch in enumerate(p):
                if ch != "I":
                    mask |= 1 << (n_qubits - 1 - q)
            pc = np.zeros(dim, dtype=np.int64)
            tmp = basis_idx & mask
            while np.any(tmp):
                pc += tmp & 1
                tmp >>= 1
            eig_mat[:, j] = np.where((pc & 1) == 1, -1.0, 1.0)
        groups.append((basis_str, g_idx, eig_mat))

    assert np.all(compat_counts >= 1), "Overlapping tomography failed to cover all w<=2 Paulis!"
    return groups, compat_counts

def build_shadow_pauli_tables(n_qubits: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build index tables mapping basis u in [0, 3^n) to w<=2 Pauli indices.

    Basis digit encoding at qubit q: 0->Z, 1->X, 2->Y.
    Observable ordering matches build_w2_names(range(n_qubits), n_qubits):
      - First 3*n weight-1 Paulis: for q in 0..n-1, for p in (X, Y, Z) -> basis code (1, 2, 0)
      - Next 9*n*(n-1)/2 weight-2 Paulis: for i<j, for pi in (X,Y,Z), for pj in (X,Y,Z)
    """
    n_bases = 3 ** n_qubits
    # Decode each basis u into digits (n_bases, n_qubits) with 0:Z, 1:X, 2:Y
    basis_digits = np.empty((n_bases, n_qubits), dtype=np.int32)
    for u in range(n_bases):
        tmp = u
        for q in range(n_qubits - 1, -1, -1):
            basis_digits[u, q] = tmp % 3
            tmp //= 3

    # Map basis code (0:Z, 1:X, 2:Y) to (X, Y, Z) order (0:X, 1:Y, 2:Z)
    code_to_xyz = np.array([2, 0, 1], dtype=np.int32)

    w1_obs_idx = np.empty((n_bases, n_qubits), dtype=np.int32)
    n_pairs = n_qubits * (n_qubits - 1) // 2
    w2_obs_idx = np.empty((n_bases, n_pairs), dtype=np.int32)
    pair_i = np.empty(n_pairs, dtype=np.int32)
    pair_j = np.empty(n_pairs, dtype=np.int32)

    p_idx = 0
    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            pair_i[p_idx] = i
            pair_j[p_idx] = j
            p_idx += 1

    w1_offset = 3 * n_qubits
    for u in range(n_bases):
        for q in range(n_qubits):
            xyz_q = code_to_xyz[basis_digits[u, q]]
            w1_obs_idx[u, q] = 3 * q + xyz_q
        for k in range(n_pairs):
            qi = pair_i[k]
            qj = pair_j[k]
            xyz_i = code_to_xyz[basis_digits[u, qi]]
            xyz_j = code_to_xyz[basis_digits[u, qj]]
            w2_obs_idx[u, k] = w1_offset + 9 * k + 3 * xyz_i + xyz_j

    return w1_obs_idx, w2_obs_idx, np.vstack([pair_i, pair_j]).T

def two_sample_max_t(A: np.ndarray, B: np.ndarray, eps: float = 1e-6) -> Tuple[float, np.ndarray]:
    """Compute standardized two-sample max-t statistic and per-observable |t_k|."""
    na = A.shape[0]
    nb_ = B.shape[0]
    mu_a = np.mean(A, axis=0)
    mu_b = np.mean(B, axis=0)
    va = np.var(A, axis=0, ddof=1)
    vb = np.var(B, axis=0, ddof=1)
    se = np.sqrt(va / float(na) + vb / float(nb_) + eps)
    t_abs = np.abs(mu_a - mu_b) / se
    return float(np.max(t_abs)), t_abs


def permutation_two_sample_max_t(
    A: np.ndarray,
    B: np.ndarray,
    rng: np.random.Generator,
    n_perm: int = 250,
    alpha: float = 0.05,
    eps: float = 1e-6,
) -> Tuple[bool, float, float, np.ndarray]:
    """Random-permutation two-sample test on max-t statistic.

    Under H_0 (A and B exchangeable), (1 + #{t_perm >= t_obs}) / (n_perm + 1) <= alpha
    guarantees finite-sample Type-I error <= alpha for any n_A, n_B, and dimension d.
    """
    t_obs, t_abs = two_sample_max_t(A, B, eps=eps)
    n_a = A.shape[0]
    n_b = B.shape[0]
    n_tot = n_a + n_b

    z = np.vstack([A, B])
    z_sq = z * z
    sum_tot = np.sum(z, axis=0)
    sum_sq_tot = np.sum(z_sq, axis=0)

    # Vectorized random partitions of size n_a from n_tot
    idx_a = np.argpartition(rng.random((n_perm, n_tot)), n_a, axis=1)[:, :n_a]
    mask_a = np.zeros((n_perm, n_tot), dtype=np.float64)
    row_idx = np.arange(n_perm)[:, None]
    mask_a[row_idx, idx_a] = 1.0

    sum_a = mask_a @ z
    sum_b = sum_tot[None, :] - sum_a
    mean_a = sum_a / float(n_a)
    mean_b = sum_b / float(n_b)

    sum_sq_a = mask_a @ z_sq
    sum_sq_b = sum_sq_tot[None, :] - sum_sq_a
    var_a = np.maximum(0.0, sum_sq_a - float(n_a) * (mean_a * mean_a)) / float(max(1, n_a - 1))
    var_b = np.maximum(0.0, sum_sq_b - float(n_b) * (mean_b * mean_b)) / float(max(1, n_b - 1))

    se = np.sqrt(var_a / float(n_a) + var_b / float(n_b) + eps)
    t_perm = np.max(np.abs(mean_a - mean_b) / se, axis=1)

    p_val = (1.0 + float(np.sum(t_perm >= t_obs - 1e-12))) / (float(n_perm) + 1.0)
    return bool(p_val <= alpha), float(p_val), t_obs, t_abs

def build_variational_unitary_at_pair(
    sys: QuantumSystem,
    theta: np.ndarray,
    q_a: int,
    approx_cnot_delta: float,
) -> np.ndarray:
    """Build unitary with approximate CNOT(q_a, q_a+1) deviation in the last layer."""
    params = theta.reshape(sys.n_layers, sys.n_qubits, 2)
    u_total = np.eye(sys.dim, dtype=np.complex128)
    for l in range(sys.n_layers):
        single_gates = [
            rz(float(params[l, i, 1])) @ ry(float(params[l, i, 0]))
            for i in range(sys.n_qubits)
        ]
        u_total = kron_all(single_gates) @ u_total

        if l == sys.n_layers - 1:
            approx_gate = build_approx_cnot_matrix(
                sys.n_qubits, q_a, q_a + 1, float(approx_cnot_delta)
            )
            for idx_c, cnot in enumerate(sys.ring_cnots):
                gate = approx_gate if idx_c == q_a else cnot
                u_total = gate @ u_total
        else:
            u_total = sys.entangler @ u_total
    return u_total


def build_xxz_vqe_circuit(theta: np.ndarray, n_qubits: int = 4, n_layers: int = 2) -> QuantumCircuit:
    """Build parameterized 4-qubit XXZ variational circuit with RXX, RYY, RZZ entanglers."""
    # Per layer: 2*n_qubits single-qubit params + 3*(n_qubits-1) two-qubit params
    per_layer = 2 * n_qubits + 3 * (n_qubits - 1)
    p = theta.reshape(n_layers, per_layer)
    qc = QuantumCircuit(n_qubits)
    for l in range(n_layers):
        off = 0
        for q in range(n_qubits):
            qc.ry(float(p[l, off + 2 * q]), q)
            qc.rz(float(p[l, off + 2 * q + 1]), q)
        off += 2 * n_qubits
        for q in range(n_qubits - 1):
            qc.rxx(float(p[l, off + 3 * q]), q, q + 1)
            qc.ryy(float(p[l, off + 3 * q + 1]), q, q + 1)
            qc.rzz(float(p[l, off + 3 * q + 2]), q, q + 1)
    return qc


def qiskit_state_to_big_endian(sv_data: np.ndarray, n_qubits: int) -> np.ndarray:
    """Convert Qiskit little-endian statevector to big-endian ordering."""
    return sv_data.reshape([2] * n_qubits).transpose(list(range(n_qubits - 1, -1, -1))).reshape(-1)


_SX2 = 0.5 * np.array([[1.0 + 1.0j, 1.0 - 1.0j], [1.0 - 1.0j, 1.0 + 1.0j]], dtype=np.complex128)
_X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_Y2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)


def _rz_mat(theta: float) -> np.ndarray:
    return np.array(
        [[np.exp(-0.5j * theta), 0.0], [0.0, np.exp(0.5j * theta)]],
        dtype=np.complex128,
    )


def _apply_1q_unitary_dm(rho: np.ndarray, u: np.ndarray, q: int, n_q: int) -> np.ndarray:
    """Apply 1-qubit unitary u on big-endian qubit q to density matrix rho (dim x dim)."""
    r_t = rho.reshape([2] * (2 * n_q))
    r_t = np.tensordot(u, r_t, axes=([1], [q]))
    r_t = np.moveaxis(r_t, 0, q)
    r_t = np.tensordot(r_t, u.conj().T, axes=([n_q + q], [0]))
    r_t = np.moveaxis(r_t, -1, n_q + q)
    return r_t.reshape(2 ** n_q, 2 ** n_q)


def _apply_1q_depolarizing_dm(rho: np.ndarray, q: int, n_q: int, p: float) -> np.ndarray:
    if p <= 0.0:
        return rho
    out = (1.0 - p) * rho
    for pauli in (_X2, _Y2, _Z2):
        out = out + (p / 3.0) * _apply_1q_unitary_dm(rho, pauli, q, n_q)
    return out


def _apply_cx_dm(rho: np.ndarray, ctrl: int, tgt: int, n_q: int) -> np.ndarray:
    """Apply CX(ctrl, tgt) on big-endian density matrix rho."""
    dim = 2 ** n_q
    perm = np.arange(dim, dtype=np.int64)
    c_mask = 1 << (n_q - 1 - ctrl)
    t_mask = 1 << (n_q - 1 - tgt)
    active = (perm & c_mask) != 0
    perm[active] ^= t_mask
    return rho[np.ix_(perm, perm)]


def _apply_2q_depolarizing_dm(
    rho: np.ndarray, q1: int, q2: int, n_q: int, p: float
) -> np.ndarray:
    """Apply 2-qubit depolarizing channel: (1 - 16/15*p)*rho + (16/15*p)*(I_4/4) x Tr_{q1,q2}(rho)."""
    if p <= 0.0:
        return rho
    p_mix = min(1.0, (16.0 / 15.0) * p)
    rem = [q for q in range(n_q) if q not in (q1, q2)]
    r_t = rho.reshape([2] * (2 * n_q))

    # Permute so (rem_ket, rem_bra, q1_ket, q2_ket, q1_bra, q2_bra)
    order = (
        rem
        + [n_q + q for q in rem]
        + [q1, q2, n_q + q1, n_q + q2]
    )
    inv_order = np.argsort(order)
    r_perm = np.transpose(r_t, order).reshape(2 ** len(rem), 2 ** len(rem), 4, 4)
    tr_rem = np.trace(r_perm, axis1=2, axis2=3)  # (2^rem, 2^rem)
    i4_over_4 = 0.25 * np.eye(4, dtype=np.complex128)
    mixed_perm = np.einsum("ij,kl->ijkl", tr_rem, i4_over_4).reshape(
        [2] * (2 * len(rem)) + [2, 2, 2, 2]
    )
    mixed_rho = np.transpose(mixed_perm, inv_order).reshape(2 ** n_q, 2 ** n_q)
    return (1.0 - p_mix) * rho + p_mix * mixed_rho


def simulate_transpiled_circuit_dm(
    tqc: QuantumCircuit,
    p_1q: float = 0.002,
    p_2q: float = 0.01,
) -> np.ndarray:
    """Evolve |0...0><0...0| through transpiled Qiskit circuit with 1q/2q depolarizing noise."""
    n_q = tqc.num_qubits
    dim = 2 ** n_q
    rho = np.zeros((dim, dim), dtype=np.complex128)
    rho[0, 0] = 1.0

    for inst in tqc.data:
        name = inst.operation.name
        q_indices = [tqc.find_bit(q).index for q in inst.qubits]
        if name == "barrier":
            continue
        if name == "rz":
            theta = float(inst.operation.params[0])
            rho = _apply_1q_unitary_dm(rho, _rz_mat(theta), q_indices[0], n_q)
            rho = _apply_1q_depolarizing_dm(rho, q_indices[0], n_q, p_1q)
        elif name == "sx":
            rho = _apply_1q_unitary_dm(rho, _SX2, q_indices[0], n_q)
            rho = _apply_1q_depolarizing_dm(rho, q_indices[0], n_q, p_1q)
        elif name == "x":
            rho = _apply_1q_unitary_dm(rho, _X2, q_indices[0], n_q)
            rho = _apply_1q_depolarizing_dm(rho, q_indices[0], n_q, p_1q)
        elif name == "cx":
            rho = _apply_cx_dm(rho, q_indices[0], q_indices[1], n_q)
            rho = _apply_2q_depolarizing_dm(rho, q_indices[0], q_indices[1], n_q, p_2q)
        else:
            raise ValueError(f"Unsupported gate in transpiled circuit: {name}")

    return 0.5 * (rho + rho.conj().T)


def apply_readout_bitflip(probs: np.ndarray, n_q: int, p_ro: float) -> np.ndarray:
    """Apply independent symmetric bit-flip readout error p_ro to each qubit of probability vector."""
    if p_ro <= 0.0:
        return probs
    m_1q = np.array([[1.0 - p_ro, p_ro], [p_ro, 1.0 - p_ro]], dtype=np.float64)
    p_t = probs.reshape([2] * n_q)
    for q in range(n_q):
        p_t = np.moveaxis(np.tensordot(m_1q, p_t, axes=([1], [q])), 0, q)
    out = np.clip(p_t.reshape(-1), 0.0, None)
    return out / np.sum(out)


@nb.njit(parallel=True, fastmath=False)
def sample_shadow_onthefly_numba(
    states_re: np.ndarray,
    states_im: np.ndarray,
    w1_obs_idx: np.ndarray,
    w2_obs_idx: np.ndarray,
    pairs: np.ndarray,
    n_shots: int,
    seeds_per_state: np.ndarray,
    schedule=None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return inverse-probability and hit means. Only use the latter for a fixed schedule."""
    n_states, dim = states_re.shape
    n_qubits = w1_obs_idx.shape[1]
    n_pairs = w2_obs_idx.shape[1]
    n_obs = 3 * n_qubits + 9 * n_pairs
    n_bases = 3 ** n_qubits
    out = np.zeros((n_states, n_obs), dtype=np.float64)
    inv_sqrt2 = 0.7071067811865475

    normalized = np.zeros_like(out)
    for st in nb.prange(n_states):
        np.random.seed(int(seeds_per_state[st]))
        acc = np.zeros(n_obs, dtype=np.float64)
        hits = np.zeros(n_obs,dtype=np.int64)
        psi_r = np.empty(dim, dtype=np.float64)
        psi_i = np.empty(dim, dtype=np.float64)
        signs = np.empty(n_qubits, dtype=np.float64)

        for shot in range(n_shots):
            u = np.random.randint(0, n_bases) if schedule is None else schedule[shot]
            for k in range(dim):
                psi_r[k] = states_re[st, k]
                psi_i[k] = states_im[st, k]

            tmp = u
            for q in range(n_qubits - 1, -1, -1):
                b_q = tmp % 3
                tmp //= 3
                if b_q != 0:
                    stride = 1 << (n_qubits - 1 - q)
                    step = stride << 1
                    for base in range(0, dim, step):
                        for off in range(stride):
                            i0 = base + off
                            i1 = i0 + stride
                            r0, im0 = psi_r[i0], psi_i[i0]
                            r1, im1 = psi_r[i1], psi_i[i1]
                            if b_q == 1:
                                psi_r[i0] = (r0 + r1) * inv_sqrt2
                                psi_i[i0] = (im0 + im1) * inv_sqrt2
                                psi_r[i1] = (r0 - r1) * inv_sqrt2
                                psi_i[i1] = (im0 - im1) * inv_sqrt2
                            else:
                                s1r, s1i = im1, -r1
                                psi_r[i0] = (r0 + s1r) * inv_sqrt2
                                psi_i[i0] = (im0 + s1i) * inv_sqrt2
                                psi_r[i1] = (r0 - s1r) * inv_sqrt2
                                psi_i[i1] = (im0 - s1i) * inv_sqrt2

            r = np.random.random()
            cum = 0.0
            bitstring = dim - 1
            for k in range(dim):
                cum += psi_r[k] * psi_r[k] + psi_i[k] * psi_i[k]
                if cum >= r:
                    bitstring = k
                    break

            for q in range(n_qubits):
                b = (bitstring >> (n_qubits - 1 - q)) & 1
                signs[q] = -1.0 if b == 1 else 1.0
                hits[w1_obs_idx[u,q]] += 1
                acc[w1_obs_idx[u, q]] += 3.0 * signs[q]

            for k in range(n_pairs):
                hits[w2_obs_idx[u,k]] += 1
                acc[w2_obs_idx[u, k]] += 9.0 * signs[pairs[k, 0]] * signs[pairs[k, 1]]

        inv_b = 1.0 / float(n_shots)
        for m in range(n_obs):
            out[st, m] = acc[m] * inv_b

            if hits[m] > 0:
                normalized[st,m] = acc[m] / hits[m] / (3 if m < 3*n_qubits else 9)
    return out, normalized

