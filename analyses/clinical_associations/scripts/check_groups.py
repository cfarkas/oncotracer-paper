"""Stress-test the selected blast comparisons by shuffling patient labels."""

from itertools import combinations
from math import comb
from common import WORK, write, result, np, pd
from scipy.stats import ttest_ind


def randomization(v, high, random):
    n, k = len(v), int(sum(high))
    d = abs(v[high].mean() - v[~high].mean())
    total = comb(n, k)
    if total <= 200000:
        indices = np.array(list(combinations(range(n), k)))
        sums = v[indices].sum(1)
    else:
        sums = np.empty(200000)
        for i in range(0, len(sums), 5000):
            keys = random.random((5000, n))
            indices = np.argpartition(keys, k, axis=1)[:, :k]
            sums[i : i + 5000] = v[indices].sum(1)
    diff = sums / k - (v.sum() - sums) / (n - k)
    offset = int(total > len(sums))
    return len(sums), offset == 0, ((abs(diff) >= d - 1e-9).sum() + offset) / (len(sums) + offset)


def main():
    rng = np.random.default_rng(1758996)
    t = pd.read_pickle(WORK / "tests.pkl")
    top = t[t.family.str.startswith("Site ") & t.exposure.str.endswith("blasts") & (t.q < 0.05)]
    loci = pd.read_pickle(WORK / "loci.pkl")
    loci.index = loci.anchor + "|" + loci.locus + "|" + loci.gene
    clinical = result("external_clinical").set_index("sample")
    out = []
    for row in top.itertuples():
        a = clinical
        *cohort, key = row.exposure.split()
        if cohort:
            a = a[a.lineage == cohort[0]]
        v = loci.loc[row.feature, a.index].astype(float)
        ok = v.notna() & a[key].notna()
        x, y = a[key][ok].values, v[ok].values
        high = x > row.split
        assert high.sum() == row.n_high and (~high).sum() == row.n_low
        assert np.isclose(ttest_ind(y[high], y[~high]).statistic, row.t)
        n, exact, p = randomization(y, high, rng)
        out.append(
            dict(
                family=row.family,
                exposure=row.exposure,
                feature=row.feature,
                n_low=row.n_low,
                n_high=row.n_high,
                difference=row.difference,
                p=row.p,
                q=row.q,
                q_all=row.q_all,
                r=row.r,
                q_r=row.q_r,
                labelings=n,
                exact=exact,
                permutation_p=p,
            )
        )
    audit = write(pd.DataFrame(out), "group_checks")
    print(audit.groupby("family").permutation_p.agg(["min", "max", "size"]))
    print(
        audit[audit.feature.str.contains("DPP6|NADK|SPHKAP|RGS7BP")][
            ["feature", "exposure", "permutation_p"]
        ]
    )


if __name__ == "__main__":
    main()
