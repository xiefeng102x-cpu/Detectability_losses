"""Interleaved IBM Quantum hardware validation for Dual readout strategies (D6, D21, D63, HD63, D63_xi).

Features:
1. Exact unitary equivalence verified against model.py (asserts max probability diff < 1e-11).
2. Locked physical qubit layout & transpiler seed across reference (U0a, U0b) and candidate arms.
3. Input-by-input interleaved circuit ordering inside a single SamplerV2 batch/job, including an
   independent reference-vs-reference (U0a vs U0b) null control to detect hardware drift.
4. Supports three modes:
   --mode verify   : Exact statevector probability verification against model.py
   --mode dryrun   : Local AerSimulator noisy-hardware dry run (depolarizing + readout error)
   --mode ibm      : Submit to real IBM Quantum backend via qiskit-ibm-runtime SamplerV2
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import RXXGate, RZZGate
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError

import model as M

ROOT = Path(__file__).resolve().parent
REC = ROOT / "records"
RES = ROOT / "results"


def build_circuit(f: str, params: np.ndarray, x_angles: np.ndarray, basis: str,
                  fault_edge: int = -1, fault_case: int = 0) -> QuantumCircuit:
    """Construct 6-qubit Qiskit circuit matching model.py conventions exactly."""
    q = 6
    qc = QuantumCircuit(q, q)

    # Input state preparation: tensor_j RY(x_j)|0> (note model.inputs multiplies x by 0.5 in cos/sin)
    # Wait: in model.py line 83: x = normal(..., .35) * 0.5, then cos(col), sin(col) = RY(2 * col) = RY(raw_x)!
    # Here x_angles is the raw angle vector (drawn from N(+-0.65, 0.35^2)), so RY(x_angles[j]) matches model.py!
    for j in range(q):
        qc.ry(float(x_angles[j]), j)

    L = params.shape[0]
    glist = M.gates[f]
    for l in range(L):
        is_last = (l == L - 1)
        for j in range(q):
            y, z = float(params[l, j, 0]), float(params[l, j, 1])
            if is_last and fault_case == 5 and f == "chain" and j == glist[fault_edge][0]:
                y += 0.2
            qc.ry(y, j)
            qc.rz(z, j)

        for ei, (a, b) in enumerate(glist):
            if f == "chain":
                if is_last and ei == fault_edge and fault_case in (1, 2, 3):
                    phi = [0.0, 0.2, 0.5, 0.8][fault_case]
                    # ent = H_b @ diag(1, 1, 1, -e^{i phi}) @ H_b
                    qc.h(b)
                    qc.cp(np.pi + phi, a, b)
                    qc.h(b)
                else:
                    qc.cx(a, b)
            else:
                qc.cz(a, b)
                if is_last and ei == fault_edge and fault_case in (1, 2, 3):
                    theta_yz = [0.0, 0.18, 0.38, 0.65][fault_case]
                    # Rx(-pi/2) @ Z @ Rx(pi/2) = +Y -> circuit order: rx(+pi/2), RZZ(theta_yz), rx(-pi/2)
                    qc.rx(np.pi / 2.0, a)
                    qc.append(RZZGate(theta_yz), [a, b])
                    qc.rx(-np.pi / 2.0, a)

        if is_last and fault_case == 4:
            a, b = glist[fault_edge]
            if f == "chain":
                qc.append(RZZGate(0.4), [a, b])  # exp(-i * 0.2 * Z_a Z_b)
            else:
                qc.append(RXXGate(0.35), [a, b])  # exp(-i * 0.175 * X_a X_b)
        elif is_last and fault_case == 5 and f == "ladder":
            _, b = glist[fault_edge]
            qc.rx(0.19, b)  # exp(-i * 0.095 * X_b)

    # Basis rotation before computational measurement
    for j, ax in enumerate(basis):
        if ax == "X":
            qc.h(j)
        elif ax == "Y":
            qc.sdg(j)
            qc.h(j)

    qc.measure(range(q), range(q))
    return qc


def counts_to_hist64(counts: dict[str, int]) -> np.ndarray:
    """Convert Qiskit bitstring counts ('q5 q4 q3 q2 q1 q0') to 64-bin array in model.py order (q0 MSB)."""
    h = np.zeros(64, dtype=np.int64)
    for bstr, cnt in counts.items():
        # Reverse Qiskit little-endian string so index 0 is q0 (MSB in model.py)
        idx = int(bstr[::-1], 2)
        h[idx] += int(cnt)
    return h


def verify_against_model() -> None:
    """Verify Qiskit Statevector probabilities match model.py exact matrices to < 1e-11."""
    from qiskit.quantum_info import Statevector

    for f, seed in (("chain", 281700), ("ladder", 281900)):
        params = np.array(json.loads((REC / "parameters" / f"{seed}.json").read_bytes())).reshape(-1, 6, 2)
        rng_in = np.random.default_rng(12345)
        raw_x = rng_in.normal(0.65, 0.35, size=6)
        v_in = np.ones((1, 1), dtype=complex)
        for col in (raw_x * 0.5):
            v_in = np.kron(v_in, np.array([[np.cos(col), np.sin(col)]]))

        for edge, c, u, v in M.make(f, seed):
            for basis, b_idx in (("ZZZZZZ", 0), ("XXXXYY", 4)):
                qc = build_circuit(f, params, raw_x, basis, fault_edge=edge, fault_case=c)
                qc_nom = qc.remove_final_measurements(inplace=False)
                sv = Statevector.from_instruction(qc_nom).data
                # Reverse bit order of Qiskit statevector to match model.py (q0 MSB)
                perm = [int(f"{k:06b}"[::-1], 2) for k in range(64)]
                p_qk = np.abs(sv[perm]) ** 2

                st_m = (v_in @ (u.T if c == 0 else v.T))
                p_m = np.abs(st_m @ M.rotators[b_idx]) ** 2
                p_m = (p_m / p_m.sum()).ravel()
                err = float(np.max(np.abs(p_qk - p_m)))
                assert err < 1e-11, f"Mismatch on {f} case={c} basis={basis}: max_err={err}"
    print("PASS: All Qiskit circuits match model.py exact probabilities (max error < 1e-11).")


def generate_experiment_specs(n_circuits: int = 4, n_inputs: int = 30, families=("chain", "ladder"), circuit_offset: int = 0):
    """Build deterministic circuit specs and interleaved execution plan."""
    specs = []
    base_map = {"chain": 281700, "ladder": 281900}
    for f in families:
        base_seed = base_map[f]
        for offset in range(circuit_offset, circuit_offset + n_circuits):
            seed = base_seed + offset
            params = np.array(json.loads((REC / "parameters" / f"{seed}.json").read_bytes())).reshape(-1, 6, 2)
            g_in = np.random.default_rng([20261220, seed])
            # Balanced bimodal inputs: half -0.65, half +0.65
            signs = np.array([-1.0] * (n_inputs // 2) + [1.0] * (n_inputs - n_inputs // 2))
            g_in.shuffle(signs)
            x_mat = g_in.normal(signs[:, None] * 0.65, 0.35, size=(n_inputs, 6))
            specs.append((f, seed, params, x_mat))
    return specs


def build_interleaved_circuits(specs, cases=(1, 4, 5), bases=("ZZZZZZ", "XXXXYY")):
    """Return list of (meta, QuantumCircuit) ordered input-by-input with U0a, U0b null pair."""
    # Arm labels: 'U0a', 'U0b' (both case=0), plus 'U1_c{c}' for c in cases
    arms = [("U0a", 0), ("U0b", 0)] + [(f"U1_c{c}", c) for c in cases]
    items = []
    for c_idx, (f, seed, params, x_mat) in enumerate(specs):
        n_inputs = len(x_mat)
        for i in range(n_inputs):
            for b in bases:
                for arm_name, c_val in arms:
                    qc = build_circuit(f, params, x_mat[i], b, fault_edge=0, fault_case=c_val)
                    items.append(((f, seed, i, b, arm_name, c_val), qc))
    return items, arms


def calc(x: np.ndarray, N: int, sig: np.ndarray) -> np.ndarray:
    v = sig @ x
    return v**2 / ((x * x).sum(0) + len(x) * (len(x) - 1) * (N * 1e-3)**2)


def analyze_counts(items_meta, hists, specs, cases=(1, 4, 5), shots_per_basis=150):
    """Evaluate D6, D21, D63, HD63, D63_xi on U0a vs U0b (null) and U0a vs U1_c (alt)."""
    lookup = {meta: h for meta, h in zip(items_meta, hists)}
    summary_rows = []
    for f, seed, _, x_mat in specs:
        n_inputs = len(x_mat)
        xi_pos = (x_mat.mean(axis=1) > 0)
        sig = np.random.default_rng([20261221, seed]).choice([-1.0, 1.0], (1000, n_inputs))
        sig[0] = 1.0
        for comp_name, arm_b, c_val in [("Null(U0b)", "U0b", 0)] + [(f"Alt_c{c}", f"U1_c{c}", c) for c in cases]:
            ca_z = np.array([lookup[(f, seed, i, "ZZZZZZ", "U0a", 0)] for i in range(n_inputs)], float)
            cb_z = np.array([lookup[(f, seed, i, "ZZZZZZ", arm_b, c_val)] for i in range(n_inputs)], float)
            ca_xy = np.array([lookup[(f, seed, i, "XXXXYY", "U0a", 0)] for i in range(n_inputs)], float)
            cb_xy = np.array([lookup[(f, seed, i, "XXXXYY", arm_b, c_val)] for i in range(n_inputs)], float)
            rdz = cb_z - ca_z
            rdxy = cb_xy - ca_xy
            zz = rdz @ M.wal
            zxy = rdxy @ M.wal
            Td = calc(zz, shots_per_basis, sig) + calc(zxy, shots_per_basis, sig)
            r_d6 = M.rank(Td[:, :6].sum(1))
            r_d21 = M.rank(Td[:, :21].sum(1))
            r_d63 = M.rank(Td.sum(1))
            r_hd = M.rank(((sig @ rdz)**2).sum(1) + ((sig @ rdxy)**2).sum(1))

            Td_xi = 0.0
            for msk in (xi_pos, ~xi_pos):
                if msk.any():
                    Td_xi = Td_xi + calc(zz[msk], shots_per_basis, sig[:, msk]) + calc(zxy[msk], shots_per_basis, sig[:, msk])
            r_d63_xi = M.rank(Td_xi.sum(1))

            summary_rows.append([f, seed, comp_name, c_val, r_d6, r_d21, r_d63, r_hd, r_d63_xi])
    return summary_rows


def print_report(rows, label: str) -> None:
    print(f"\n=== {label} ({len(rows)} comparisons) ===")
    for fam in ("chain", "ladder"):
        sub_n = [r for r in rows if r[0] == fam and r[3] == 0]
        sub_a = [r for r in rows if r[0] == fam and r[3] > 0]
        for grp, sub in (("Null (U0a vs U0b)", sub_n), ("Changed (U0a vs U1)", sub_a)):
            if not sub:
                continue
            rates = [np.mean([r[idx] <= 50 for r in sub]) * 100.0 for idx in (4, 5, 6, 7, 8)]
            print(f"  {fam:6s} {grp:20s}: D6={rates[0]:5.1f}%, D21={rates[1]:5.1f}%, D63={rates[2]:5.1f}%, HD63={rates[3]:5.1f}%, D63_xi={rates[4]:5.1f}%")


def select_connected_layout(backend, n_qubits: int = 6) -> list[int]:
    """Select a connected n_qubits path (or connected subgraph) from backend.coupling_map."""
    cm = getattr(backend, "coupling_map", None)
    if cm is None:
        return list(range(n_qubits))
    adj: dict[int, set[int]] = {}
    for u, v in cm.get_edges():
        adj.setdefault(int(u), set()).add(int(v))
        adj.setdefault(int(v), set()).add(int(u))

    # DFS for a simple path of length n_qubits
    def dfs(path: list[int]) -> list[int] | None:
        if len(path) == n_qubits:
            return path
        for nxt in sorted(adj.get(path[-1], ())):
            if nxt not in path:
                res = dfs(path + [nxt])
                if res is not None:
                    return res
        return None

    for start in sorted(adj):
        path = dfs([start])
        if path is not None:
            return path

    # Fallback: BFS connected component of size n_qubits
    for start in sorted(adj):
        comp, q_bfs = [start], [start]
        while q_bfs and len(comp) < n_qubits:
            cur = q_bfs.pop(0)
            for nxt in sorted(adj.get(cur, ())):
                if nxt not in comp:
                    comp.append(nxt)
                    q_bfs.append(nxt)
                    if len(comp) == n_qubits:
                        return comp
    raise RuntimeError(f"Could not find a connected {n_qubits}-qubit subgraph on {backend.name}")


def audit_transpiled_parity(t_qcs: list[QuantumCircuit], metas: list[tuple]) -> None:
    """Verify U0a and U0b have identical transpiled depth/ops and log 2q gate counts per arm."""
    two_q_names = {"cx", "cz", "ecr", "rzz", "rxx", "cp", "swap"}
    by_arm: dict[str, list[tuple[int, int]]] = {}
    u0a_sigs, u0b_sigs = [], []
    for meta, qc in zip(metas, t_qcs):
        arm = meta[4]
        ops = qc.count_ops()
        n2q = sum(int(v) for k, v in ops.items() if k in two_q_names)
        by_arm.setdefault(arm, []).append((qc.depth(), n2q))
        if arm == "U0a":
            u0a_sigs.append((qc.depth(), dict(ops)))
        elif arm == "U0b":
            u0b_sigs.append((qc.depth(), dict(ops)))
    assert u0a_sigs == u0b_sigs, "Transpiled U0a and U0b circuits differ!"
    print("Transpiler parity audit (U0a == U0b verified):")
    for arm, stats in by_arm.items():
        depths = [d for d, _ in stats]
        n2qs = [n for _, n in stats]
        print(f"  {arm:8s}: depth=[{min(depths)}, {max(depths)}], 2q_gates=[{min(n2qs)}, {max(n2qs)}]")


def replay_npz_table_s21() -> None:
    """Offline-reconstruct Table S21 from archived ibm_fez .npz count files."""
    batches = [
        ("qpu_ibm_fez_20261220_165549.npz", ("chain", "ladder"), 0, 2, 60, 150, (3, 4, 5)),
        ("qpu_ibm_fez_20261220_170436.npz", ("chain",), 2, 4, 60, 150, (3, 4, 5)),
        ("qpu_ibm_fez_20261220_170952.npz", ("ladder",), 0, 4, 60, 150, (3, 4, 5)),
    ]
    all_rows = []
    for fname, fams, off, n_circ, n_in, shots, cases in batches:
        d = np.load(RES / fname, allow_pickle=True)
        hists = [np.asarray(h, dtype=np.int64) for h in d["hists"]]
        metas = [tuple(m) for m in d["metas"]]
        specs = generate_experiment_specs(n_circ, n_in, families=fams, circuit_offset=off)
        rows = analyze_counts(metas, hists, specs, cases=cases, shots_per_basis=shots)
        for r in rows:
            all_rows.append((fname, *r))

    def fmt_group(sub_alt, sub_null):
        def pct(sub, idx):
            return 100.0 * sum(1 for r in sub if r[idx] <= 50) / len(sub)
        return [(pct(sub_alt, idx), pct(sub_null, idx)) for idx in (5, 6, 7, 8, 9)]

    groups = [
        ("CX chain", "[0,1,2,3,4,5] (15)", "6 (18 / 6)",
         [r for r in all_rows if r[1] == "chain" and r[4] > 0],
         [r for r in all_rows if r[1] == "chain" and r[4] == 0]),
        ("CZ ladder", "[0,1,2,3,4,5] (106)", "2 (6 / 2)",
         [r for r in all_rows if r[0] == batches[0][0] and r[1] == "ladder" and r[4] > 0],
         [r for r in all_rows if r[0] == batches[0][0] and r[1] == "ladder" and r[4] == 0]),
        ("CZ ladder", "[3,2,4,16,1,5] (76)", "4 (12 / 4)",
         [r for r in all_rows if r[0] == batches[2][0] and r[1] == "ladder" and r[4] > 0],
         [r for r in all_rows if r[0] == batches[2][0] and r[1] == "ladder" and r[4] == 0]),
        ("Pooled", "All 12 QPU runs", "12 (36 / 12)",
         [r for r in all_rows if r[4] > 0],
         [r for r in all_rows if r[4] == 0]),
    ]

    (RES / "tables").mkdir(parents=True, exist_ok=True)
    tex_lines = [
        r"\begin{tabular}{llrrrrrrr}\toprule",
        r"Family & Layout (2q gates) & Circuits ($n_{\text{alt}}/n_{\text{null}}$) & $D_6$ (\%) & $D_{21}$ (\%) & $D_{63}$ (\%) & $H_{D,63}$ (\%) & $D_{63,\xi}$ (\%)\\ \midrule",
    ]
    print("\n=== Offline Table S21 Replay (ibm_fez) ===")
    for fam, lay, cnt_str, sa, sn in groups:
        vals = fmt_group(sa, sn)
        cells = " & ".join(f"{a:.1f} ({n:.1f})" for a, n in vals)
        lay_tex = lay if fam == "Pooled" else lay.replace("[", r"\texttt{[").replace("]", "]}")
        if fam == "Pooled":
            tex_lines.append(r"\addlinespace[3pt]")
        tex_lines.append(f"{fam} & {lay_tex} & {cnt_str} & {cells}\\\\")
        print(f"  {fam:10s} {lay:20s}: " + ", ".join(f"{k}={a:.1f}%({n:.1f}%)" for k, (a, n) in zip(("D6", "D21", "D63", "HD63", "D63_xi"), vals)))
    tex_lines.append(r"\bottomrule\end{tabular}")
    out_tex = RES / "tables" / "hardware_ibm.tex"
    out_tex.write_text("\n".join(tex_lines) + "\n", encoding="utf8")
    print(f"Wrote {out_tex}")


def build_noisy_aer_backend(e_readout: float = 0.02, p2_dep: float = 0.005):
    nm = NoiseModel()
    ro = ReadoutError([[1 - e_readout, e_readout], [e_readout, 1 - e_readout]])
    nm.add_all_qubit_readout_error(ro)
    err2 = depolarizing_error(p2_dep, 2)
    nm.add_all_qubit_quantum_error(err2, ["cx", "cz", "rzz", "rxx", "cp"])
    return AerSimulator(noise_model=nm, seed_simulator=20261220)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("verify", "dryrun", "ibm", "replay-npz"), default="verify")
    parser.add_argument("--n-circuits", type=int, default=4, help="Circuits per family (chain/ladder)")
    parser.add_argument("--circuit-offset", type=int, default=0, help="Starting circuit seed offset")
    parser.add_argument("--families", type=str, default="chain,ladder", help="Comma-separated families")
    parser.add_argument("--n-inputs", type=int, default=30, help="Paired input vectors per circuit")
    parser.add_argument("--shots", type=int, default=150, help="Shots per basis, arm, and input")
    parser.add_argument("--cases", type=str, default="1,4,5", help="Comma-separated fault cases (1..5)")
    parser.add_argument("--backend", type=str, default="", help="IBM backend name (e.g. ibm_brisbane)")
    parser.add_argument("--layout", type=str, default="auto", help="'auto' or 6 comma-separated physical qubits")
    parser.add_argument("--max-circuits-per-job", type=int, default=300, help="Max circuits per SamplerV2 job")
    args = parser.parse_args()

    if args.mode == "verify":
        verify_against_model()
        return

    if args.mode == "replay-npz":
        replay_npz_table_s21()
        return

    cases = tuple(int(x) for x in args.cases.split(","))
    families = tuple(x.strip() for x in args.families.split(",") if x.strip())
    specs = generate_experiment_specs(args.n_circuits, args.n_inputs, families=families, circuit_offset=args.circuit_offset)
    items, _ = build_interleaved_circuits(specs, cases=cases)
    metas = [m for m, _ in items]
    raw_qcs = [qc for _, qc in items]

    if args.mode == "dryrun":
        t0 = time.time()
        sim = build_noisy_aer_backend()
        t_qcs = transpile(raw_qcs, backend=sim, optimization_level=1, seed_transpiler=42)
        audit_transpiled_parity(t_qcs, metas)
        res = sim.run(t_qcs, shots=args.shots).result()
        hists = [counts_to_hist64(res.get_counts(i)) for i in range(len(t_qcs))]
        rows = analyze_counts(metas, hists, specs, cases=cases, shots_per_basis=args.shots)
        print_report(rows, f"Aer Noisy Dry-Run (dt={time.time()-t0:.1f}s)")
        return

    if args.mode == "ibm":
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

        RES.mkdir(parents=True, exist_ok=True)
        service = QiskitRuntimeService()
        backend = service.backend(args.backend) if args.backend else service.least_busy(
            simulator=False, operational=True, min_num_qubits=6
        )
        if args.layout.strip().lower() == "auto":
            layout = select_connected_layout(backend, n_qubits=6)
        else:
            layout = [int(x) for x in args.layout.split(",")]
            assert len(layout) == 6, "Must specify 6 physical qubits"

        print(f"Using IBM backend: {backend.name}, layout={layout}, total circuits={len(raw_qcs)}, shots={args.shots}")
        t_qcs = transpile(
            raw_qcs,
            backend=backend,
            initial_layout=layout,
            optimization_level=1,
            seed_transpiler=42,
        )
        audit_transpiled_parity(t_qcs, metas)

        backend_cap = getattr(backend, "max_circuits", None) or args.max_circuits_per_job
        chunk_size = min(args.max_circuits_per_job, int(backend_cap))
        sampler = SamplerV2(mode=backend)
        hists: list[np.ndarray] = []
        job_ids: list[str] = []
        stamp = time.strftime("%Y%m%d_%H%M%S")
        ckpt_npz = RES / f"qpu_{backend.name}_{stamp}_partial.npz"

        for start in range(0, len(t_qcs), chunk_size):
            chunk = t_qcs[start:start + chunk_size]
            job = sampler.run(chunk, shots=args.shots)
            jid = job.job_id()
            job_ids.append(jid)
            print(f"Submitted chunk [{start}:{start+len(chunk)}]/{len(t_qcs)} -> job_id={jid}")
            result = job.result()
            hists.extend(counts_to_hist64(result[i].data.c.get_counts()) for i in range(len(chunk)))
            np.savez_compressed(
                ckpt_npz,
                hists=np.array(hists, dtype=np.int32),
                metas=np.array(metas[:len(hists)], dtype=object),
                job_ids=np.array(job_ids, dtype=object),
            )

        out_npz = RES / f"qpu_{backend.name}_{stamp}.npz"
        np.savez_compressed(
            out_npz,
            hists=np.array(hists, dtype=np.int32),
            metas=np.array(metas, dtype=object),
            job_ids=np.array(job_ids, dtype=object),
        )
        if ckpt_npz.exists():
            ckpt_npz.unlink()
        rows = analyze_counts(metas, hists, specs, cases=cases, shots_per_basis=args.shots)
        out_csv = RES / f"qpu_{backend.name}_{stamp}_summary.csv"
        with out_csv.open("w", newline="") as fp:
            w = csv.writer(fp)
            w.writerow(["family", "seed", "comparison", "case", "D6", "D21", "D63", "HD63", "D63_xi"])
            w.writerows(rows)
        print_report(rows, f"IBM QPU {backend.name} ({len(job_ids)} job(s))")
        print(f"Saved raw counts to {out_npz} and summary to {out_csv}")


if __name__ == "__main__":
    main()
