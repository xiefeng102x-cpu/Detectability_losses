# Local analysis plan, 12 December 2026

The design below is fixed locally before running the new held-out comparisons. It is not an external registration. The previous study is exploratory context. No new simulation outcomes are available at the time of this plan.

## Design and endpoints

Six sites, paired independent mixture queries and both arms charged. Development uses 16 fresh fits (12000–12015) and edges originating at 0, 2, 4. Internal validation uses 20 fresh fits (13000–13019) and edges originating at 1, 3, 5, including the closing edge. Stress validation uses 20 fresh fits (14000–14019), the same held-out origins, four layers instead of three, reversed temporal order of the directed CNOTs, and changed strengths. Fits are retained without filtering. Each fit is crossed with every specified origin, six repetitions and these scenarios.

* Matched null.
* Controlled-phase CNOT offset 0.20, 0.50, 0.80 radians, changed to 0.30, 0.60, 0.90 for stress.
* Terminal ZZ rotation on the edge at 0.40 (stress 0.55) radians.
* Final-layer site Y parameter offset at 0.20 (stress 0.30) radians.
* Omission of the designated final-layer CNOT, analyzed separately to avoid dilution by a potentially easy case.

The pilot uses 40 paired rows at 300 shots per arm per row. Confirmation uses 40, 80 or 160 new paired rows at the same shot count, for totals of 48,000, 72,000 or 120,000. Budgets use nested prefixes. Each full-budget fixed comparison is made once per budget. Never take the minimum p-value over budgets. Matched null sign flips use 250 independent transformations and plus-one p-values at nominal level 0.05. Zero calibration cost assumes a common stable readout with no added errors for this study. Separate readout stress experiments have their own accounts.

## Protocols

Fixed full-budget competitors are paired max-t on 15 bases, max-t on the compact 12 bases, max-t on Z singles and Z pairs with all shots in Z, and a quadratic sum of squared self-normalized coordinate scores on 15 bases. Choose the highest mean development detection across the five non-omission shifts and all three budgets, resolve ties in listed order, and lock it as the main comparator. Report all.

The pilot selects the largest absolute paired standardized difference on 15 settings from all singles and pairs. Confirmation either measures only that coordinate and tests in the pilot direction (focus), or repeats the full 15-setting max-t on new rows (broad). A pilot-directed one-coordinate test using only the usual compatible hits in the same fresh broad rows controls for selection without concentration (thin). Learn a separate ridge logistic forecast for each confirmation design and budget on development alternatives only (the five non-omission shifts with equal weights). Use the largest predicted rejection probability among focus and broad for the adaptive decision. The adaptive test discards the pilot from its final statistic. The forecast cannot access fault identity, strength, site, circuit angles, noise-free moments or confirmation rows as inputs. Models use a fixed standardized pilot feature map with the best standardized contrast, shot and input variance terms, order statistics and summary statistics of the other coordinates. Use unit L2 regularization, no tuning. Keep forecast coefficients and the comparator frozen before producing the held-out ledgers.

## Evaluation

Primary budget 72,000. Primary validation cohort 13000–13019. Two primary differences across the five ordinary shifts are (i) Brier score of the development base rate for focus minus the pilot forecast Brier score for focus and (ii) adaptive rejection minus the best fixed development method. Use paired model means, two-sided approximate 97.5% Student intervals for these two differences. Positive lower limits support gains. All other analyses are descriptive. Include stress results, null rates, individual alternative rates, the thin contrast, a naive uncorrected normal forecast and reliability by forecast band. An optional forecast rule picks the smallest budget with predicted adaptive detection at least 0.80, otherwise records no recommendation. Report coverage and realized conditional rejection. This is a validation target, never a per-instance guarantee. Report results even when selection does not pay. Never use test results to refit or choose the main method.

