# Detectability losses & full-basis readout in finite-budget quantum circuit testing

Code, circuit parameters, measurement schedules, rank ledgers, and verification scripts accompanying:

> **Testing quantum circuits with the full readout of one basis**  
> *(and earlier Track 1 multi-stage detectability-loss archives)*  
> Zhihai Xie, Shibin Zhang, Chen Li, Mian Ren, and Min Yang

## Repository structure

| Path | Contents |
|---|---|
| `one_basis_readout/` | Simulation, conditional joint-readout reconstruction, Qiskit verification, unstandardised 64-cell histogram (`H63`), input-cancellation, fixed/dual-basis (`ZZZZZZ`, `XXXXYY`, `Dual`), and mixture-sensitivity scripts & CSV ledgers for *Testing quantum circuits with the full readout of one basis* (192 six-qubit circuits at 72,000 preparations). |
| `code/` | Simulation, measurement scheduling, analysis, figure generation (`fix_figures.py`), and exploratory P0 ablation (`run_p0_ablations.py`) scripts. |
| `data/` | Fitted circuit parameters, deterministic covering arrays, derandomized schedules, and exploratory trial CSVs. |
| `study/` | Frozen 56-circuit six-qubit development/validation study (`16` dev, `20` internal held-out, `20` joint-transfer), `frozen.json`, and contrast/asymmetric ledgers. |
| `results_p0/` | Exploratory post-primary ablation results at `T = 72,000` with 999 randomisations (`p0_summary.csv`, `p0_trials_dev_test.csv`, documented in Section S13). |
| `tables/` | Summary CSV and LaTeX tables generated from the recorded ledgers. |
| `figures/` | Publication-ready vector PDF figures (`same.pdf`, `choice.pdf`, `contrast.pdf`, `matching.pdf`, `allocation.pdf`, `forecast.pdf`, `breakeven.pdf`, `risk_and_detection.pdf`). |
| `pilot_risk_validation/` | Prospective structural-invariance risk validation across 72 new six-qubit circuits (40 CX-chain trained classifiers + 32 CZ-ladder random circuits; documented in Section S15). |
| `PLAN.md` | Local analysis plan created before running held-out simulations (no external preregistration). |

## Reproduction

Tested environment: CPython 3.13.2, Windows, NumPy 2.3.2, SciPy 1.16.1, Numba 0.62.1, Qiskit 2.3.1, TeX Live 2025.

```bash
pip install -r requirements.txt
python -B reproduce.py verify
python -B reproduce.py report
python -B advance.py report
```

To reproduce the exploratory post-primary ablation in Table 4 / Section S13 (`p0_summary.csv`), run:

```bash
python -B code/run_p0_ablations.py
```

Note: adjust the `PRED` / `OUT_DIR` path variables at the top of `code/run_p0_ablations.py` and `code/fix_figures.py` if running outside the original local workspace directory.

## Key findings

1. **Common contrast hierarchy:** $1 \ge J_Q \ge J_{\mathrm{ideal}} \ge J_{\mathrm{recorded}} \ge J_U \ge J_f \ge 0$ separates basis blind spots from low-order summary losses.
2. **Outcome reuse vs. schedule design:** Reusing compatible shots on identical multinomial draws raises detection by +0.317 (6q) and +0.319 (8q) across all fitted circuits.
3. **Readout drift attribution:** XOR cross-calibration with independent zero-state calibration strings reduces drift-induced false alarms from 93.9% to 5.6% at 32,000 preparations (and randomized bit-mask twirling restores asymmetric readout false alarms from 69.6% to 4.0%).
4. **Forecast vs. action:** On 20 internal held-out six-qubit circuits at 72,000 preparations, pilot forecasts lower the Brier score from 0.245 to 0.161, yet adaptive concentration trails the full-budget fixed quadratic test (59.5% vs. 71.2%; 20/20 circuits). Stronger adaptive variants (`adapt_fq`, `soft_quad`, Fisher combinations) also trail `full_quad`, while oracle coordinate selection reaches 98.5%.
5. **Prospective invariance-risk validation:** Across 72 new six-qubit circuits, a pre-specified structural-risk score flags invariant pilot selections (AUROC 0.818 on CX chains, 0.831 on CZ ladders) and identifies where switching to quadratic confirmation helps most (+14.33 pp and +12.22 pp interaction gains), while still trailing the full-budget quadratic test (74.10% vs. 85.85% on CX chains; 71.61% vs. 80.96% on CZ ladders).
