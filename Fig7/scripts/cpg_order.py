"""Compare CpG order on single molecules with all rearrangements of the same marks."""

from itertools import combinations, product

import numpy as np
import pandas as pd
from scipy.stats import binomtest


def switches(pattern):
    return sum(a != b for a, b in zip(pattern, pattern[1:]))


def individual_order(patterns, libraries, public_ids):
    # Each sequence is equally likely under the reference model conditional on
    # the number of modified sites. Pure windows cannot change order.
    words = ["".join(bits) for bits in product("01", repeat=5)]
    counts = patterns.pivot(index=["cohort", "sample"], columns="haplotype", values="count")
    assert set(counts.columns) == set(words) and counts.notna().all().all()
    covered = counts.sum(axis=1)
    mixed = counts[words[1:-1]]
    n = mixed.sum(axis=1)
    assert n.gt(0).all()

    changes = np.array([switches(s) for s in mixed.columns])
    modified = np.array([s.count("1") for s in mixed.columns])
    observed = mixed.T.groupby(changes).sum().T
    by_count = mixed.T.groupby(modified).sum().T
    chance = pd.crosstab(modified, changes, normalize="index")
    expected = by_count @ chance
    np.testing.assert_allclose(expected.sum(axis=1), n)

    info = pd.DataFrame({"covered": covered, "mixed": n}).reset_index()
    ids = libraries.set_index("sample").donor
    info["unit"] = info["sample"].map(ids)
    public = info.cohort == "External"
    info.loc[public, "unit"] = info.loc[public, "sample"].replace(public_ids)
    assert info.unit.notna().all()
    rows = []
    for k in range(1, 5):
        part = info.copy()
        part["switches"] = k
        part["observed_pct"] = (100 * observed[k] / n).to_numpy()
        part["expected_pct"] = (100 * expected[k] / n).to_numpy()
        part["difference_pp"] = part.observed_pct - part.expected_pct
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def summarize(per_library):
    # Average repeated library percentages before counting participants. Public
    # specimens are shown separately and never enter a study significance test.
    people = per_library.groupby(["switches", "cohort", "unit"], as_index=False).agg(
        libraries=("sample", "size"), mixed_windows=("mixed", "sum"),
        observed_pct=("observed_pct", "mean"), expected_pct=("expected_pct", "mean"),
        difference_pp=("difference_pp", "mean"),
    )
    results = []
    for k, block in people.groupby("switches"):
        study = block[block.cohort != "External"]
        external = block[block.cohort == "External"].difference_pp
        delta = study.difference_pp
        positive = int((delta > 1e-10).sum())
        negative = int((delta < -1e-10).sum())
        results.append(dict(
            switches=k, participants=len(study), above=positive, below=negative,
            observed_pct=study.observed_pct.median(), expected_pct=study.expected_pct.median(),
            difference_pp=delta.median(), lower_quartile_pp=delta.quantile(.25),
            upper_quartile_pp=delta.quantile(.75),
            p=binomtest(positive, positive + negative).pvalue if positive + negative else 1.0,
            public_specimens=len(external), public_above=int((external > 1e-10).sum()),
            public_difference_pp=external.median(),
        ))
    summary = pd.DataFrame(results)
    summary["p_holm"] = holm(summary.p)
    return people, summary


def holm(p):
    """Control the family-wise error rate across the four switch counts."""
    ranked = p.sort_values()
    return (ranked * np.arange(len(p), 0, -1)).cummax().clip(upper=1).reindex(p.index)


def standardize_counts(patterns, samples):
    """Apply the same distribution of modified site counts to every blood sample."""
    d = patterns[patterns["sample"].isin(samples)].copy()
    d["k"] = d.haplotype.str.count("1")
    d["changes"] = d.haplotype.map(switches)
    d = d[d.changes > 0]
    totals = d.groupby(["sample", "k"])["count"].sum().unstack().loc[samples]
    assert (totals > 0).all().all()
    # Pool participants with equal weight, regardless of sequencing depth.
    weights = totals.div(totals.sum(axis=1), axis=0).mean()
    freq = d.pivot_table(index=["sample", "k"], columns="changes", values="count",
                         aggfunc="sum", fill_value=0)
    freq = freq.div(freq.sum(axis=1), axis=0)
    # The expected frequency under random ordering now cancels between groups.
    return 100 * freq.mul(weights, axis=0, level="k").groupby("sample").sum().loc[samples]


def leukemia_comparison(people, patterns, clinical):
    """Compare peripheral blood to peripheral blood. Show marrow separately."""
    fields = clinical[["sample", "donor", "specimen", "clinical_group"]]
    labels = {"Acute lymphoblastic leukemia": "ALL", "Acute myeloid leukemia": "AML",
              "Non-oncological control": "Control"}
    blood = people[people.cohort.isin(labels.values())].merge(
        fields[fields.clinical_group.isin(labels)], left_on="unit", right_on="donor",
        validate="many_to_one", how="left"
    )
    assert blood.clinical_group.map(labels).equals(blood.cohort)
    assert (blood.libraries == 1).all()
    meta = blood.drop_duplicates("unit").set_index("unit")
    pb = meta[meta.specimen == "Peripheral blood"]
    marrow = meta[meta.specimen == "Bone marrow"]
    cases = pb.cohort != "Control"
    assert len(meta) == 16 and len(pb) == 10 and cases.sum() == 3
    assert len(marrow) == 6 and (marrow.cohort != "Control").all()
    order = blood.pivot(index="unit", columns="switches", values="difference_pp")
    x = order.loc[pb.index]
    # Every allocation of three out of ten participants is equally weighted.
    # Calculate two-sided tail areas from the absolute difference in means.
    n, n_cases = len(pb), int(cases.sum())
    masks = np.array([np.isin(np.arange(n), choice)
                      for choice in combinations(range(n), n_cases)])
    weights = masks / n_cases - (~masks) / (n - n_cases)
    actual = np.flatnonzero((masks == cases.to_numpy()).all(axis=1)).item()

    def test(matrix):
        contrast = weights @ matrix.to_numpy()
        tails = (np.abs(contrast) >= np.abs(contrast[actual]) - 1e-10).sum(axis=0)
        return contrast, tails

    diff, tails = test(x)
    distance = np.linalg.norm(diff, axis=1)
    _, rank_tails = test(x.rank())
    standardized = standardize_counts(patterns, pb["sample"].tolist())
    balanced, _ = test(standardized)
    omit = np.array([x[cases & (x.index != unit)].mean() -
                     x[~cases & (x.index != unit)].mean() for unit in x.index])
    results = pd.DataFrame({
        "switches": x.columns, "blood_cases": n_cases, "controls": n - n_cases,
        "blood_case_mean_pp": x[cases].mean(), "control_mean_pp": x[~cases].mean(),
        "leukemia_minus_control_pp": diff[actual], "extreme": tails,
        "allocations": len(masks), "p": tails / len(masks),
        "joint_p": np.mean(distance >= distance[actual] - 1e-10),
        "rank_p": rank_tails / len(masks), "common_count_mix_pp": balanced[actual],
        "leave_one_out_min_pp": omit.min(axis=0), "leave_one_out_max_pp": omit.max(axis=0),
        "marrow_cases": len(marrow), "marrow_mean_pp": order.loc[marrow.index].mean(),
    }).reset_index(drop=True)
    results.insert(8, "p_holm", holm(results.p))
    results["rank_p_holm"] = holm(results.rank_p)
    return results


def analyze(patterns, libraries, public_ids):
    estimates = individual_order(patterns, libraries, public_ids)
    people, tests = summarize(estimates)
    _, sensitivity = summarize(estimates[estimates.covered >= 10_000])
    tests["participants_10k"] = sensitivity.participants
    tests["above_10k"] = sensitivity.above
    tests["difference_10k_pp"] = sensitivity.difference_pp
    return people, tests
