"""P0 ablation: stronger adaptive baselines & valid pilot combination at T=72,000.
Strictly read-only against revision_predictive_20261212/.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json, csv, os, sys, time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from scipy.stats import chi2

os.environ['STUDY_REPLAY'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

PRED = Path(r'd:\Project\Python\Blackdoor\paper22\track1_circuit_budget_assurance\revision_predictive_20261212')
OUT_DIR = Path(r'd:\Project\Python\Blackdoor\paper22\track1_circuit_budget_assurance\revision_p0_20261213')
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PRED / 'code'))
import sim
from vqc import sample
from prospective import FITS, CASES, FEATURES, N0, B, EPS, fit_model, alternative, new_inputs, screen

N_CONF = 80       # T = 2 * (40 + 80) * 300 = 72,000
M_TOT = N0 + N_CONF
N_PERM = 999      # Higher p-value resolution for primary validation endpoint


def pval_arr(values):
    # values[0] is observed
    return (1 + int(np.sum(values[1:] >= values[0] - 1e-12))) / (len(values))


def quad_z(d, signs):
    n = len(d)
    second = np.sum(d * d, axis=0)
    raw = signs @ d
    return raw * raw / (second + n * (n - 1) * EPS)


def fisher_p(p1, p2):
    stat = -2.0 * (np.log(max(p1, 1e-12)) + np.log(max(p2, 1e-12)))
    return float(chi2.sf(stat, df=4))


def oracle_pick(state_all, fg, names, hits):
    # Independent offline estimate of best coordinate & sign (separate 512 rows from fixed seed)
    # Using exact expectations from probabilities (no sampling noise!)
    n_tot = len(state_all) // 2
    s0, s1 = state_all[:n_tot], state_all[n_tot:]
    mu0 = np.zeros((n_tot, len(names)))
    mu1 = np.zeros((n_tot, len(names)))
    for g in fg:
        ids, mat, pr0 = sim.precompute_qwc_probs(s0, [g])[0]
        _, _, pr1 = sim.precompute_qwc_probs(s1, [g])[0]
        m0 = pr0 @ mat
        m1 = pr1 @ mat
        for col, idx in enumerate(ids):
            mu0[:, idx] += m0[:, col]
            mu1[:, idx] += m1[:, col]
    # normalize by number of groups containing each Pauli
    cnt = np.zeros(len(names))
    for g in fg:
        for idx in g[1]:
            cnt[idx] += 1
    mu0 /= cnt
    mu1 /= cnt
    diff = mu1 - mu0
    d_mean = diff.mean(0)
    v_pair = diff.var(0, ddof=1)
    w_shot = (2.0 - mu0**2 - mu1**2).mean(0)
    snr_sq = (d_mean**2) / (v_pair + w_shot / hits + EPS)
    k_star = int(np.argmax(snr_sq))
    s_star = 1 if d_mean[k_star] >= 0 else -1
    return k_star, s_star


def run_seed(job):
    cohort, seed = job
    t0 = time.perf_counter()
    stress = (cohort == 'stress')
    m, theta, order = fit_model(seed, stress)
    u = m.build_variational_unitary(theta)
    names = m.w2_full_names
    hasz = np.array([set(p) <= set('IZ') for p in names])
    fg, h = sim.build_overlapping_groups(names, sim.build_overlapping_tomography_bases(6))
    hits = h * (B // len(fg))

    out_rows = []
    # For test & dev: dev uses [0,2,4], test uses [1,3,5]; run clean + 5 alt cases
    edges = [0, 2, 4] if cohort == 'dev' else [1, 3, 5]
    run_cases = ['clean', 'weak', 'middle', 'strong', 'phase', 'angle']

    for left in edges:
        for ci, case in enumerate(run_cases):
            v = alternative(m, theta, order, left, case, stress)
            # Compute oracle coordinate once per (seed, left, case) using 512 fresh independent inputs
            if case == 'clean':
                k_orc, s_orc = 0, 1
            else:
                z_orc = new_inputs(np.random.default_rng([99100, seed, left, ci]), 512)
                st_orc = np.vstack([z_orc @ u.T, z_orc @ v.T])
                k_orc, s_orc = oracle_pick(st_orc, fg, names, hits)
            basis_orc = next(g for g in fg if k_orc in g[1])

            for rep in range(6):
                key = [seed, left, ci, rep]
                def stream(tag):
                    return np.random.default_rng([80521] + key + [tag])

                z = new_inputs(stream(0), M_TOT)
                state = np.vstack([z @ u.T, z @ v.T])
                pilot_state = np.vstack([state[:N0], state[M_TOT:M_TOT + N0]])
                confirm_state = np.vstack([state[N0:M_TOT], state[M_TOT + N0:]])

                p0, p1 = np.split(sample(pilot_state, fg, len(names), B, stream(1))[0], 2)
                d_pilot = p1 - p0
                k, sgn, d_abs, v_est, w_est, feat = screen(p0, p1, hits, hasz)

                # Pilot t-stats for soft weighting & top-5
                t_abs = np.abs(d_pilot.mean(0)) / np.sqrt(d_pilot.var(0, ddof=1) / N0 + EPS)
                top5_idx = np.argsort(t_abs)[-5:]
                soft_w = t_abs ** 2
                soft_w /= (soft_w.sum() + 1e-12)

                # Focused confirmation on pilot-selected coordinate k (all B=300 shots)
                basis = next(g for g in fg if k in g[1])
                ids, mat, probs = sim.precompute_qwc_probs(confirm_state, [basis])[0]
                mu = probs @ mat[:, ids.index(k)]
                plus = stream(2).binomial(B, np.clip((1 + mu) * 0.5, 0, 1))
                u1, u2 = np.split(plus, 2)
                focus_diff = sgn * (u2 - u1) * 2.0 / B

                # Oracle focused confirmation on k_orc (full M_TOT=120 rows, no pilot spent!)
                ids_o, mat_o, probs_o = sim.precompute_qwc_probs(state, [basis_orc])[0]
                mu_o = probs_o @ mat_o[:, ids_o.index(k_orc)]
                plus_o = stream(4).binomial(B, np.clip((1 + mu_o) * 0.5, 0, 1))
                o1, o2 = np.split(plus_o, 2)
                orc_full_diff = s_orc * (o2 - o1) * 2.0 / B

                # Fresh broad confirmation (n=80 rows, 15 settings)
                p0c, p1c = np.split(sample(confirm_state, fg, len(names), B, stream(3))[0], 2)
                d_broad = p1c - p0c
                d_full = np.vstack([d_pilot, d_broad])

                # Randomisations (999 + observed = 1000)
                signs_full = stream(10).choice([-1.0, 1.0], size=(N_PERM + 1, M_TOT))
                signs_full[0] = 1.0
                signs_pilot = stream(11).choice([-1.0, 1.0], size=(N_PERM + 1, N0))
                signs_pilot[0] = 1.0
                signs_conf = stream(12).choice([-1.0, 1.0], size=(N_PERM + 1, N_CONF))
                signs_conf[0] = 1.0

                # 1. Full quadratic (T=72k, all 120 rows)
                z_full = quad_z(d_full, signs_full)
                p_full_quad = pval_arr(z_full.sum(1))

                # 2. Pilot-only quadratic (for valid Fisher combination)
                z_pil = quad_z(d_pilot, signs_pilot)
                p_pil_quad = pval_arr(z_pil.sum(1))

                # 3. Fresh broad quadratic (discard pilot: isolates cost of dropping pilot!)
                z_conf = quad_z(d_broad, signs_conf)
                p_fresh_quad = pval_arr(z_conf.sum(1))

                # 4. Focused confirmation (pilot-selected top-1, one-sided)
                p_focus = pval_arr(signs_conf @ focus_diff)

                # 5. Soft-weighted quadratic (t^2 pilot weights on fresh broad rows)
                p_soft_quad = pval_arr(z_conf @ soft_w)

                # 6. Top-5 pilot-selected quadratic on fresh broad rows
                p_top5_quad = pval_arr(z_conf[:, top5_idx].sum(1))

                # 7. Oracle focused confirmation (full 120 rows, zero pilot cost!)
                p_oracle_full = pval_arr(signs_full @ orc_full_diff)

                # 8. Oracle focused confirmation (80 rows, WITH pilot cost paid!)
                p_oracle_split = pval_arr(signs_conf @ orc_full_diff[N0:])

                # 9. Valid Fisher combinations (independent pilot global p + conditionally valid confirmation p)
                p_comb_focus = fisher_p(p_pil_quad, p_focus)
                p_comb_soft = fisher_p(p_pil_quad, p_soft_quad)
                p_comb_top5 = fisher_p(p_pil_quad, p_top5_quad)

                row = [cohort, seed, left, case, rep, int(k == k_orc),
                       p_full_quad, p_fresh_quad, p_focus, p_soft_quad, p_top5_quad,
                       p_oracle_full, p_oracle_split, p_comb_focus, p_comb_soft, p_comb_top5] + feat.tolist()
                out_rows.append(row)

    print(f'{cohort} {seed} done in {time.perf_counter()-t0:.1f}s', flush=True)
    return out_rows


def main():
    t_start = time.perf_counter()
    jobs = [('dev', s) for s in FITS['dev']] + [('test', s) for s in FITS['test']]
    cols = ['cohort', 'seed', 'edge', 'case', 'rep', 'oracle_hit',
            'full_quad', 'fresh_quad', 'focus', 'soft_quad', 'top5_quad',
            'oracle_full', 'oracle_split', 'comb_focus', 'comb_soft', 'comb_top5'] + FEATURES
    all_rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(run_seed, jobs):
            all_rows.extend(res)

    df = pd.DataFrame(all_rows, columns=cols)
    df.to_csv(OUT_DIR / 'p0_trials_dev_test.csv', index=False)

    # Fit adaptive focus vs fresh_quad selector strictly on dev (alternative cases)
    dev = df[(df.cohort == 'dev') & (df.case != 'clean')]
    test_alt = df[(df.cohort == 'test') & (df.case != 'clean')].copy()
    test_null = df[(df.cohort == 'test') & (df.case == 'clean')].copy()

    X_dev = dev[FEATURES].to_numpy()
    mu, sd = X_dev.mean(0), X_dev.std(0) + 1e-8
    clf_f = LogisticRegression(C=0.5, max_iter=1000).fit((X_dev - mu) / sd, (dev.focus <= 0.05).astype(int))
    clf_q = LogisticRegression(C=0.5, max_iter=1000).fit((X_dev - mu) / sd, (dev.fresh_quad <= 0.05).astype(int))

    for d_sub in (test_alt, test_null):
        Xs = (d_sub[FEATURES].to_numpy() - mu) / sd
        pf = clf_f.predict_proba(Xs)[:, 1]
        pq = clf_q.predict_proba(Xs)[:, 1]
        choose_f = pf >= pq
        d_sub['adapt_fq'] = np.where(choose_f, d_sub.focus, d_sub.fresh_quad)
        d_sub['adapt_fq_comb'] = np.where(choose_f, d_sub.comb_focus,
                                          d_sub.full_quad)  # note: comb_fq uses pilot+fresh_quad via Fisher? Better keep clean!

    methods = ['full_quad', 'fresh_quad', 'focus', 'adapt_fq', 'soft_quad', 'top5_quad',
               'comb_focus', 'comb_soft', 'comb_top5', 'oracle_split', 'oracle_full']
    summary = []
    for m in methods:
        alt_rate = float((test_alt[m] <= 0.05).mean())
        null_rate = float((test_null[m] <= 0.05).mean())
        # paired diff vs full_quad across 20 circuit means
        diff_fit = test_alt.groupby('seed').apply(lambda g: (g[m] <= 0.05).mean() - (g['full_quad'] <= 0.05).mean(),
                                                  include_groups=False)
        mean_d = float(diff_fit.mean())
        se_d = float(diff_fit.std(ddof=1) / np.sqrt(len(diff_fit)))
        ci_lo, ci_hi = mean_d - 2.093 * se_d, mean_d + 2.093 * se_d
        summary.append({'method': m, 'null_fpr': round(null_rate, 4), 'alt_power': round(alt_rate, 4),
                        'diff_vs_full_quad': round(mean_d, 4), 'ci95_lo': round(ci_lo, 4), 'ci95_hi': round(ci_hi, 4),
                        'wins_of_20': int((diff_fit > 0).sum()), 'losses_of_20': int((diff_fit < 0).sum())})
    sdf = pd.DataFrame(summary)
    sdf.to_csv(OUT_DIR / 'p0_summary.csv', index=False)
    print('\n=== P0 ABLATION SUMMARY (Internal held-out test, 20 circuits, T=72,000, 999 perms) ===')
    print(sdf.to_string(index=False))
    print(f'\nOracle hit rate (pilot top-1 == oracle top-1): {(test_alt.oracle_hit).mean():.3f}')
    print(f'By case alt power:\n', test_alt.groupby('case')[['full_quad','focus','adapt_fq','soft_quad','top5_quad','comb_soft','oracle_full']].apply(lambda g: (g <= 0.05).mean()).round(3))
    print(f'\nTotal elapsed: {time.perf_counter()-t_start:.1f}s')


if __name__ == '__main__':
    main()
