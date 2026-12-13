# Detectability losses in finite-budget quantum circuit testing

The analysis distribution contains the manuscript, fitted models, schedules, simulation records and code. The primary endpoints are defined in PLAN.md. Tables 4 and S16 and Section S14 contain later analyses. The term pilot refers to the first 40 paired inputs in the validation study.

## Rebuild from archived results

Use 64-bit CPython 3.13.2, the packages in requirements.txt, and a TeX installation with pdfLaTeX, BibTeX, iopart-num, natbib and newtx. The recorded platform was Windows with TeX Live 2025. Run commands from this folder on a working copy. For a hash comparison run verify first. Rebuilding tables changes the local outputs. PDF binary hashes also depend on TeX timestamps.

```text
python -B reproduce.py verify
python -B reproduce.py report
python -B advance.py report
python -B build.py
python -B review/verify_revision.py
```

The initial report regenerates summaries for the XXZ and classifier comparisons. The validation report regenerates the forecasts, refreshes Figures 1 to 3 and applies the symmetry correction to Figure 5 and Tables S13 and S14. It also reconstructs S16. It retains the original raw selection file for reproducibility. Use the corrected files in tables for interpretation. The 80-row confirmation comparison uses the same inputs as the last 80 rows of the full quadratic test. No confirmation observation is used to fit the decision rule. Both possible confirmation outcomes were simulated to allow paired comparisons.

## Simulation and independent checks

These commands take longer. Replay starts from fitted parameters. The initial driver regenerates 74 files and the validation driver regenerates 60. Their fresh modes also retrain or recompile instances. Results may vary across numeric libraries. Neither mode recovers an external timestamp for the local analysis plan.

```text
python -B reproduce.py replay
python -B advance.py replay
python -B code/run_p0_ablations.py
python -B review/null_check.py
python -B review/extend_transfer.py
python -B review/gate.py
python -B review/check_p0.py
python -B review/extra_controls.py
python -B review/zero_check.py
python -B review/selection_report.py
python -B review/independent_diagnostics.py
python -B review/r1_moments.py
python -B review/verify_revision.py
```

The P0 replay writes to work/p0_replay and is compared with the archive by check_p0.py. The separate null stream uses prefix 80522. The transfer extension uses 80521 and seeds 14000 through 14019. The development data alone fit the decision models. The histogram comparison returns to the 70316 stream, with 250 sign randomisations, for both validation groups. Neither later analysis changes a primary endpoint. The table in S14 is typeset in the supplement and independently checked against policy_by_shift.csv and mix_sensitivity.csv.

The joint-transfer group changes depth, gate order and perturbation strength together. The controlled-phase categories in the two groups use different offsets. The pilot p-values in recovered_pilot_p.csv were reconstructed analytically from three Fisher combinations. They are not original stored pilot outcomes.
