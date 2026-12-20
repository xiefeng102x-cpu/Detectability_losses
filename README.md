# Separating readout and basis choice in finite-budget quantum circuit testing

This archive contains the data, simulation code, paired statistical analyses, figure generators, numerical tables, and proof-of-concept IBM Quantum hardware validation scripts/counts for the article and its supplement. The main 192-circuit benchmark and Section S10 extensions are simulated from the supplied circuit angles (`parameters/`); real-device proof-of-concept counts from `ibm_fez` (7,200 circuit executions) are archived separately under `results/qpu_ibm_fez_20261220_*`. This archive is self-contained for all reported statistical analyses and does not retrain the main 96 classifiers.

## Running the checks

Extract the archive into a short path and keep a pristine copy. Use 64-bit CPython 3.13.2 with the versions in requirements.txt. The version pins describe the tested Windows environment. Install those dependencies in an isolated environment. No network requests or credentials are needed for any analysis after installation.

~~~text
python -m pip install -r requirements.txt
python -B replay.py verify
python -B replay.py results
python -B replay.py operators
python -B replay.py shots 2
python -B replay.py shots
~~~

- verify checks the SHA-256 values of the original files. Run this first. Changes to line endings, figure metadata and numerical libraries can affect hashes.
- results regenerates the 16 main/S1–S9 LaTeX table fragments and four Matplotlib vector figures (visibility, readout, mixture, and boundaries; publication-formatted figures in the LaTeX archive were exported from OriginPro using the same summary CSVs). Run `controls_summary.py`, `scaling_summary.py`, and `qpu_ibm_validate.py --mode replay-npz` to regenerate the remaining 6 table fragments (22 table fragments in total). Compare generated TeX and plots with the tables and figures in the separate LaTeX archive. Embedded font and PDF metadata may differ across environments.
- operators reconstructs all matrices and checks the signal summaries on the 256-input diagnostic. The structural.py step of results independently checks all 5,443,200 invariant labels by propagating Pauli operators.
- shots 2 runs the first chain and ladder. Omitting the number replays all 192 references. This CPU-intensive option can take considerably longer than results. MEASUREMENT_WORKERS sets the process count, six by default. Numerical libraries use one thread per process. Use standard Python without optimisation so that assertions remain active.
- shots reconstructs the original paired input streams, the first 40 broad inputs, both pilot choices, warning flags, conditional confirmation counts and ranks. It verifies 86,400 choices, 190,080 confirmation records, the broad and random full-sample and suffix statistics and 63,360 fixed-schedule comparisons. The matched bitstrings in this 192-circuit simulation replay are conditional draws from the known Born distribution, generated with the same selected parity counts.
- The auxiliary 17,200-continuation null diagnostic and the ring development sample enter the analysis as archived ranks and scores. Their summaries are checked separately. Real-device counts from `ibm_fez` are archived separately and replayed offline with `qpu_ibm_validate.py --mode replay-npz` (see below).

## Hardware validation and Table S21 (`ibm_fez`)

Hardware validation uses `qpu_ibm_validate.py` with the pinned Qiskit packages in `requirements-qpu.txt` (`qiskit==2.3.1`, `qiskit-aer==0.17.2`, `qiskit-ibm-runtime==0.47.0`). Offline Table S21 reconstruction requires only `numpy` and `qiskit` (or works directly from the archived `.npz` counts without IBM credentials):

~~~text
python -m pip install -r requirements-qpu.txt
python -B qpu_ibm_validate.py --mode verify
python -B qpu_ibm_validate.py --mode replay-npz
python -B qpu_ibm_validate.py --mode dryrun
~~~

- `--mode verify` checks exact statevector equivalence (`< 1e-11` max probability discrepancy) against `model.py` across all edges and fault cases.
- `--mode replay-npz` offline-regenerates `results/tables/hardware_ibm.tex` (Table S21) from the three archived `ibm_fez` `.npz` files.
- `--mode ibm` submits interleaved 300-circuit `SamplerV2` batches to IBM Quantum (`n_inputs=60`, `shots=150`, `cases=3,4,5`, locked layout & `seed_transpiler=42`, with `U0a vs U0b` null control):

| Batch archive | Family & circuits | Layout (2q gates) | IBM Runtime `job_id`s (8 jobs each) |
|---|---|---|---|
| `qpu_ibm_fez_20261220_165549.npz` | CX chain `281700–281701`, CZ ladder `281900–281901` | `[0,1,2,3,4,5]` (15 / 106) | `dcjpfq4f4m3s73cf81i0`, `dcjpg14s3rfc73bbcujg`, `dcjpg9cf4m3s73cf82l0`, `dcjpgg1kg2os73eldac0`, `dcjpgncf4m3s73cf83mg`, `dcjpgv4f4m3s73cf8460`, `dcjph6hkg2os73eldbe0`, `dcjphe4f4m3s73cf84mg` |
| `qpu_ibm_fez_20261220_170436.npz` | CX chain `281702–281705` | `[0,1,2,3,4,5]` (15) | `dcjpjtpkg2os73eldefg`, `dcjpka4s3rfc73bbd460`, `dcjpkmkf4m3s73cf8890`, `dcjpkt1kg2os73eldfdg`, `dcjpl3u3bgfs73dpfdvg`, `dcjplbcf4m3s73cf8980`, `dcjplhss3rfc73bbd5hg`, `dcjplo1kg2os73eldgd0` |
| `qpu_ibm_fez_20261220_170952.npz` | CZ ladder `281900–281903` | `[3,2,4,16,1,5]` (76) | `dcjpmcss3rfc73bbd69g`, `dcjpmk63bgfs73dpffmg`, `dcjpmrcs3rfc73bbd70g`, `dcjpn2e3bgfs73dpfgf0`, `dcjpn8pkg2os73eldi7g`, `dcjpnfpkg2os73eldie0`, `dcjpnmss3rfc73bbd7t0`, `dcjpntcf4m3s73cf8c8g` |

## Extended controls and scaling (Section S10)

~~~text
python -B controls.py
python -B controls_summary.py
python -B scaling_budget_depth.py
python -B scaling_summary.py
python -B mmd_and_s20_check.py
~~~

## Data map

All computational inputs are in records/. An ID identifies a trial within a circuit. Family prefixes 281700 and 281900 start the 96 chain and 96 ladder seeds. Trial case 0 is unchanged. Cases 1 to 5 are defined in Section S1. There are three continuations per changed pilot, one per unchanged pilot. The field draw is zero-based. Ranks are integers from 1 to 1000. A rank up to 50 rejects.

| Files | Role |
|---|---|
| parameters/ | Circuit rotation angles, reshaped to layer, site and two rotation axes |
| paths/ | Trial ID, seed, edge, case, repetition, continuation, pilot length, selected index, sign, warning, setting choices, ranks and digests. F is directional. Q is residual and Q120 full-sample broad testing of 153 coordinates. first_J21 and first_J63 use the first setting. energy_J21 and energy_J63 use the largest pilot score. y labels an invariant selected parity after selection |
| matched/ | Join by id, m, draw for the quadratic single-term J1 and basis_blind |
| controls/ | Same keys. m=0 uses all inputs. wide is 763-term broad testing and rand63 holds the random-setting ranks. The same random setting is used across the trial |
| schedules/ | Join by id and draw. Z and X2 are fixed ZZZZZZ and XXXXYY. dual is the full two-basis test. hist is the squared distance on the random-setting counts |
| dual/ | Matched D21 and D63 ranks with 21 or 63 terms per basis. Each basis uses 150 shots per input and arm |
| signals/ | Per-circuit arrays. rows columns are case, m, H63 rank, U21 rank and J63 rank in paths order. eff columns are edge, case, basis, responsive count, low and high summed squared means, low and high summed mean squares, low and high mask counts |
| support.csv | Structural rank and invariant masks in increasing weight then site order. A 1 in mask indicates invariance |
| dev_scores.csv, cutoffs.json, diagnostic.csv | Calibration inputs for the auxiliary switch and the separate diagnostic ranks |

## Figure and table map

- Main Fig. 1 draws the analytic examples in Section 2. The curves are 1 and cos(theta), then minus two times sin(x_0). The counts are the coefficients of (1+z)^5. There are no additional trials. Fig. 2 uses rates.csv, contrasts.csv and dual_readout.csv. Fig. 3 uses mixture.csv and curves.csv. Its two thresholds use unrounded paired estimates in thresholds.csv. Table 1 uses contrasts.csv. G is J63 minus Rm, L is R0 minus Rm and their net is J63 minus R0. Each contrast uses unrounded inputs. The other two differences compare with Dual.
- Tables S1 and S2 use rates.csv. S3 through S6 use support.csv, strata.csv, conditional.csv and newenergy.csv. High count in S6 is the fraction of responsive masks above weight two. Ratio divides the mean of the squared input-averaged contrast per responsive high-order mask by its low-order counterpart.
- S7 through S9 use contrasts.csv, newhist.csv and dual_readout.csv. In dual_readout, case −1 denotes all changes with equal weights and 0 denotes null comparisons. dual_empirical.csv gives a sensitivity analysis calibrated on the same null trials.
- S10 through S13 use contrasts.csv, rates.csv and upper.csv. historical.csv is the labelled split-half calculation. S14 uses mixture.csv and S15 uses menus.csv. S16 and S17 (additional input-stratified, symmetric-basis, marginal and readout-noise controls) are generated by `controls.py` and aggregated by `controls_summary.py` into `results/control_baselines.csv`, `results/control_noise.csv` and `results/control_noise_summary.csv`. S18 through S20 (total-budget sensitivity, early/middle-layer fault propagation with high binary rank, and `q in {4,6,8,10}` scaling) are generated by `scaling_budget_depth.py` and aggregated by `scaling_summary.py` into `results/budget_sweep*.csv`, `results/fault_depth*.csv` and `results/qubit_scaling*.csv`. The auxiliary reversals use switch.csv. sites.csv distinguishes the comparisons included in the site-weighting check.

## Reproducibility and interpretation

The main circuit bootstrap uses the seeds [181227,1] and [181227,2], retaining all correlated records together. For each paired resample the mixture curves use the four other changes with equal weights. The crossing file records the fraction of resamples with an increasing crossing in the unit interval. The reported CX crossings at 20 pairs exist in every resample. The Dual nested comparison uses [20261219,281700] and [20261219,281900]. The exploratory historical calculation uses [177,281700] and [177,281900]. Each analysis uses 100,000 resamples. Multiple comparison limits are specific to their declared families. Where several generic quantiles are exported for a contrast, use the multiplicity group specified in the supplement. Empirical size matching changes the weight on tied boundary ranks. It is a sensitivity analysis, not external calibration.

Use the same circuit set when comparing methods. Neither the post hoc mixture analysis nor the additional fixed-basis controls constitute validation in another circuit population.
