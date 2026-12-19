"""Exploratory half-split fixed-basis control. Read the submitted ranks only.

The development sample uses labelled alternatives. At test time this rule
needs only the family identity. Outcomes are observed for the subset randomly
assigned to the selected setting. No new circuit outcomes are simulated.
"""
from pathlib import Path
import csv
import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "work" / "Analysis" / "study"
BASES = ("ZZZZZZ ZZXXXX ZZYYYY XXZZXX XXXXYY XXYYZZ YYZZYY YYXXZZ YYYYXX "
         "ZXZXZX ZYZYZY XZXZXZ XYXYXY YZYZYZ YXYXYX").split()
RULES = [(m, a) for m in ("20", "30", "40") for a in ("first_J63", "energy_J63")]


def collect(seed):
    with (STUDY / "paths" / f"{seed}.csv").open(encoding="utf-8") as f:
        records = {(r["id"], r["draw"], r["m"]): r for r in csv.DictReader(f)
                   if r["case"] != "0"}
    result = np.zeros((15, 5, 8), dtype=np.int64)
    assignments = {}
    seen = set()
    with (STUDY / "controls" / f"{seed}.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            i, d = row["id"], row["draw"]
            if row["m"] != "0" or (i, d, "20") not in records:
                continue
            basis = int(row["random"])
            assert (i, d) not in seen and assignments.setdefault(i, basis) == basis
            seen.add((i, d))
            case = int(records[i, d, "20"]["case"]) - 1
            flags = [int(records[i, d, m][a]) <= 50 for m, a in RULES]
            result[basis, case] += [int(row["rand63"]) <= 50, 1, *flags]
    assert len(seen) * 3 == len(records) and len(seen) == len(assignments) * 3
    return result


def evaluate(family, start):
    counts = np.stack([collect(seed) for seed in range(start, start + 96)])
    training = counts[:48].sum(axis=(0, 2))
    assert np.all(training[:, 1] > 0)
    basis = np.argmax(training[:, 0] / training[:, 1])
    test_cases = counts[48:, basis]
    test = test_cases.sum(axis=1)
    total = test.sum(axis=0)
    assert np.all(test[:, 1] > 0)
    weights = np.random.default_rng([177, start]).multinomial(48, [1/48]*48, size=100_000)
    draws = weights @ test
    samples = 100 * (draws[:, 2:] - draws[:, :1]) / draws[:, 1:2]
    limits = np.quantile(samples, [.025, .975, 1-.05/12], axis=0)
    by_case = test_cases.sum(axis=0)
    assert np.all(by_case[:, 1] > 0)
    balanced = (100 * (by_case[:, 2:] - by_case[:, :1]) / by_case[:, 1:2]).mean(axis=0)
    print(family, BASES[basis], "paired test pilots by change", by_case[:, 1] // 3)
    for k, (m, route) in enumerate(RULES):
        yield dict(family=family, train_start=start, test_start=start+48, basis=BASES[basis],
                   train_hits=training[basis, 0], train_draws=training[basis, 1],
                   test_circuits=len(test), test_pilots=total[1] // 3, test_draws=total[1],
                   m=m, rule=route, fixed_hits=total[0], rule_hits=total[k+2],
                   fixed_pct=100*total[0]/total[1], rule_pct=100*total[k+2]/total[1],
                   rule_minus_fixed_pp=100*(total[k+2]-total[0])/total[1],
                   point_lo=limits[0,k], point_hi=limits[1,k], upper12=limits[2,k],
                   equal_change_pp=balanced[k])


if __name__ == "__main__":
    rows = [*evaluate("CX", 281700), *evaluate("CZ", 281900)]
    with (HERE / "r1_holdout.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
