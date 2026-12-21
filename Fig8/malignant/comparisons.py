"""Sample-level tests, including secondary checks omitted from the page."""

from math import comb

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control as bh, mannwhitneyu

from score import MAIN, load, save
from contrasts import binary_exact

PAIRS = [("ALL", "Control"), ("AML", "Control"), ("ALL", "AML")]


def symbol(value):
    if not 0 <= value <= 1:
        raise ValueError(value)
    level = sum(value < limit for limit in (0.05, 0.01, 0.001, 0.0001))
    return "*" * level if level else "ns"


def compare(analysis, values, group, strata, family, first, second, blocking):
    """One column per outcome, one row per person. Drop strata without overlap."""
    assert group.index.is_unique and strata.index.equals(group.index)
    use = group.groupby(strata).transform("nunique").eq(2)
    labels = group[use].to_numpy(bool)
    blocks = group[use].groupby(strata[use]).indices.values()
    y = values.loc[group.index[use]].to_numpy(float)
    assert np.isfinite(y).all()
    effect, p, count = binary_exact(labels, blocks, y)
    return pd.DataFrame(
        dict(
            analysis=analysis,
            outcome=values.columns,
            first=first,
            second=second,
            n_first=labels.sum(),
            n_second=(~labels).sum(),
            statistic="Mean difference",
            estimate=effect,
            test="Exact permutation",
            strata=blocking,
            assignments=count,
            p=p,
            family=family,
        )
    )


def local(m, measured, scores):
    study = m[m.study.eq("This Study")]
    for first, second in PAIRS:
        cases = study[study.diagnosis.isin([first, second])]
        group = cases.diagnosis.eq(first)
        for analysis, values, family in [
            ("Study scores", scores, "Local scores"),
            ("Study sites", measured, "Local sites"),
        ]:
            yield compare(
                analysis, values, group, pd.Series(0, index=cases.index), family, first, second, "None"
            )
            # All controls gave blood. These secondary tests exclude non-overlapping materials.
            yield compare(
                analysis, values, group, cases.tissue, family + " by material", first, second, "Material"
            )


def public(m, measured, predicted):
    public = m[m.study.eq("GSE280090")]
    flow = public.dropna(subset=["flow"])
    high = public.score.ge(public.groupby("diagnosis").score.transform("median"))
    for cases, group, first, second in [
        (flow, flow.flow.ge(50), "At least 50%", "Below 50%"),
        (public, high, "At or above median", "Below median"),
    ]:
        blocks = cases.diagnosis + "-" + cases.tissue
        yield compare(
            "Grouped sites",
            measured,
            group,
            blocks,
            "Violin groups",
            first,
            second,
            "Subtype and material",
        )
    yield compare(
        "EBF1 check",
        predicted,
        public.diagnosis.eq("ALL"),
        public.tissue,
        "Predicted sites",
        "B-ALL",
        "AML",
        "Material",
    )


def marrow():
    frame = load("marrow").query("axis == 'AML'")
    assert frame.array.is_unique and frame.score.is_unique
    a = frame.loc[frame.source.eq("Blast"), "score"]
    b = frame.loc[frame.source.eq("CD34"), "score"]
    u, p = mannwhitneyu(a, b, alternative="two-sided", method="exact")
    return dict(
        analysis="Marrow",
        outcome="AML",
        first="AML blasts",
        second="Normal CD34+ cells",
        n_first=len(a),
        n_second=len(b),
        statistic="Mann–Whitney U",
        estimate=u,
        test="Exact rank sum",
        strata="None",
        assignments=comb(len(frame), len(a)),
        p=p,
        family="Marrow challenge",
        family_size=1,
        summary=True,
    )


def existing():
    """Retain the original correction families for the clinical and EBF1 tests."""
    for t in load("clinical").query("primary").itertuples():
        yield dict(
            analysis="Flow",
            outcome=t.axis,
            first="Score",
            second="Flow blast percentage",
            n_first=t.n,
            statistic="Partial Spearman rho",
            estimate=t.rho,
            test="Monte Carlo permutation" if t.monte_carlo else "Exact permutation",
            strata="Material",
            assignments=t.permutations,
            p=t.p,
            q=t.q_all,
            family="Clinical",
            family_size=24,
            summary=True,
        )
    ebf = load("factor_tests").query("test=='subtype' and factor=='EBF1'")
    for t in ebf.itertuples():
        yield dict(
            analysis="EBF1 check",
            outcome=t.signal,
            first="B-ALL",
            second="AML",
            n_first=t.n_high,
            n_second=t.n_low,
            statistic="Mean difference",
            estimate=t.effect_pp,
            test="Exact permutation",
            strata="Material",
            assignments=t.permutations,
            p=t.p,
            q=t.q_all,
            family="Site associations",
            family_size=912,
            summary=True,
        )


def main():
    factors = load("methylation")
    m = factors.drop_duplicates("unit").set_index("unit")
    measured = factors.pivot(index="unit", columns="factor", values="measured")
    predicted = factors.pivot(index="unit", columns="factor", values="expected")
    scores = load("profiles").query("gap==@MAIN").pivot(index="unit", columns="axis", values="score")
    tests = pd.concat([*local(m, measured, scores), *public(m, measured, predicted)], ignore_index=True)
    families = tests.groupby("family").p
    tests["family_size"] = families.transform("size")
    tests["q"] = families.transform(lambda x: bh(x.to_numpy()))
    selected = load("ranked_sites").factor.unique()
    tests["summary"] = ~tests.family.str.endswith("by material") & (
        tests.analysis.eq("Study scores")
        | (tests.analysis.isin(["Grouped sites", "Study sites"]) & tests.outcome.isin(selected))
        | (tests.analysis.eq("EBF1 check") & tests.outcome.eq("EBF1"))
    )
    tests = pd.concat([tests, pd.DataFrame([marrow(), *existing()])], ignore_index=True)
    tests["symbol"] = tests.q.fillna(tests.p).map(symbol)
    tests["study"] = np.select(
        [tests.analysis.isin(["Study scores", "Study sites"]), tests.analysis.eq("Marrow")],
        ["This Study", "GSE58477"],
        default="GSE280090",
    )
    save("comparisons", tests.sort_values(["analysis", "family", "first", "outcome"]))
    print(len(tests), "score and site comparisons")


if __name__ == "__main__":
    main()
