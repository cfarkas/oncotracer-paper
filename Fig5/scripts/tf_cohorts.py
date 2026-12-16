"""Donor-weighted comparisons at motif cores and at 20 literature-selected factors."""

from functools import lru_cache
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from tf_common import load, save


@lru_cache(None)
def label_sets(n, n_first):
    indices = np.asarray(list(combinations(range(n), n_first)), dtype=np.int16)
    used = np.zeros((len(indices), n), dtype=bool)
    used[np.arange(len(indices))[:, None], indices] = True
    return indices, np.where(~used)[1].reshape(len(indices), n - n_first)


def contrast(data, mark):
    def values(cohort):
        return data.loc[data.cohort == cohort, mark].dropna().to_numpy()

    a, b = values("Leukemia"), values("CNS tissue")
    x, y = np.median(a), np.median(b)
    v = np.r_[a, b]
    i, j = label_sets(len(v), len(a))
    delta = np.median(v[i], axis=1) - np.median(v[j], axis=1)
    p = (abs(delta) >= abs(x - y) - 1e-10).mean()
    return dict(
        leukemia_n=len(a), cns_n=len(b), leukemia=x, cns=y, delta_pp=x - y, permutations=len(delta), p=p
    )


def rates(df, keys, prefix=""):
    # Sum repeated libraries before calculating fractions. Sparse windows stay missing.
    g = df.groupby(["donor", "cohort", *keys])[[prefix + k for k in ("n", "m", "h")]].sum()
    g.columns = ["calls", "m", "h"]
    for state, label in [("m", "5mC"), ("h", "5hmC")]:
        g[label] = 100 * g[state] / g.calls.where(g.calls >= 20)
    return g.reset_index()


def main():
    meta = load("tf_coverage")
    meta["cohort"] = meta.group.replace({"AML": "Leukemia", "ALL": "Leukemia", "CNS": "CNS tissue"})
    assert meta.loc[meta.group == "CNS", "material"].eq("CNS tissue").all()
    key = meta[["sample", "donor", "cohort"]]
    depth = meta.groupby("donor").mean_depth_x.sum()
    panel = load("tf_panel")[["matrix", "panel", "factor"]]
    marks = ["5mC", "5hmC"]
    total = rates(meta, [], "core_").assign(scope="All cores")
    assert total.cohort.value_counts().to_dict() == {
        "Leukemia": 9,
        "CNS tissue": 10,
        "Control": 7,
    }
    chrom = rates(load("tf_windows").merge(key, on="sample"), ["chrom"], "core_").assign(scope="Chromosome")
    values = load("tf_native").merge(panel, on="matrix").merge(key, on="sample")
    identity = ["matrix", "panel", "factor"]
    center = rates(values, identity, "center_").assign(scope="Center")
    flank = rates(values, identity, "flank_").assign(scope="Flanks")
    data = pd.concat([total, chrom, center, flank], ignore_index=True)
    data["depth_x"] = data.donor.map(depth)
    save(data, "tf_cohort_values")
    results = []
    # Retain both very shallow CNS libraries in the primary comparison.
    for scope, subset in [
        ("All cores", total),
        ("Depth ≥0.03×", total[total.donor.map(depth) >= 0.03]),
    ]:
        for mark in marks:
            results.append(dict(scope=scope, mark=mark, **contrast(subset, mark)))
    cols = ["donor", "cohort", *identity]
    local = (center.set_index(cols)[marks] - flank.set_index(cols)[marks]).reset_index()
    for scope, frame in [("Center", center), ("Center minus flanks", local)]:
        for (matrix, factor), group in frame.groupby(["matrix", "factor"]):
            for mark in marks:
                results.append(
                    dict(scope=scope, matrix=matrix, factor=factor, mark=mark, **contrast(group, mark))
                )
    tests = pd.DataFrame(results)
    for subset in [tests.scope.eq("All cores"), tests.matrix.notna()]:
        tests.loc[subset, "q"] = false_discovery_control(tests.loc[subset, "p"])
    # Assess how sensitive the global result is to each donor, including
    # the two libraries that belong to a single donor. Each omission is
    # descriptive and repeats the same two-mark adjustment.
    disease = total[total.cohort.isin(["Leukemia", "CNS tissue"])]
    sensitivity = []
    for donor in sorted(disease.donor.unique()):
        keep = disease[disease.donor != donor]
        pair = [dict(scope="Leave one donor out", omitted_donor=donor,
                     mark=mark, **contrast(keep, mark)) for mark in marks]
        for row, q in zip(pair, false_discovery_control([row["p"] for row in pair])):
            sensitivity.append(dict(**row, q=q))
    tests = pd.concat([tests, pd.DataFrame(sensitivity)], ignore_index=True)
    save(tests, "tf_cohort_tests")
    print(tests.head(6).to_string(index=False))
    print(tests.groupby(["scope", "mark"]).q.apply(lambda v: (v < 0.05).sum()))
    profiles = load("tf_panel_profiles").merge(panel, on="matrix").merge(key, on="sample")
    profiles["bp"] = profiles.offset_bp // 100 * 100 + 50
    donor = rates(profiles, identity + ["bp"])
    agg = donor.groupby(["cohort", *identity, "bp"])[marks].median()
    agg["donors"] = donor.groupby(["cohort", *identity, "bp"])["5mC"].count()
    save(agg.reset_index(), "tf_cohort_profiles")


if __name__ == "__main__":
    main()
