"""Verify the score, sample counts, ranked displays and multiplicity correction from saved inputs."""

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control as bh, rankdata
from pathlib import Path

BASE = Path(__file__).resolve().parent / "results"


def read(stem):
    return pd.read_table(BASE / (stem + ".tsv"))


def same(x, y):
    np.testing.assert_allclose(x, y, rtol=1e-7, atol=1e-8)


def check_comparisons():
    from itertools import combinations
    from math import comb
    from scipy.stats import mannwhitneyu

    tests = read("comparisons")
    summary = tests[tests.summary]
    assert summary.groupby("analysis").size().to_dict() == {
        "Study scores": 6,
        "Flow": 2,
        "Marrow": 1,
        "Grouped sites": 20,
        "Study sites": 30,
        "EBF1 check": 3,
    }
    assert not tests.duplicated(["family", "outcome", "first", "second"]).any()
    assert tests.p.between(0, 1).all() and tests.q.isna().equals(tests.analysis.eq("Marrow"))
    for name, t in tests.groupby("family"):
        if name in ("Clinical", "Site associations", "Marrow challenge"):
            continue
        assert t.family_size.eq(len(t)).all()
        same(t.q, bh(t.p))
    expected = np.select(
        [tests.q.fillna(tests.p) < v for v in [0.0001, 0.001, 0.01, 0.05]],
        ["****", "***", "**", "*"],
        default="ns",
    )
    assert np.array_equal(tests.symbol, expected)

    marrow = read("marrow").query("axis=='AML'")
    u, p = mannwhitneyu(
        marrow.loc[marrow.source == "Blast", "score"],
        marrow.loc[marrow.source == "CD34", "score"],
        method="exact",
    )
    e = summary.query("analysis=='Marrow'").iloc[0]
    assert u == e.estimate and np.isclose(e.p, p, atol=0, rtol=1e-10)
    for row in read("clinical").query("primary").itertuples():
        r = summary[(summary.analysis == "Flow") & (summary.outcome == row.axis)].iloc[0]
        same([r.estimate, r.p, r.q], [row.rho, row.p, row.q_all])
    # Enumerate the small local comparisons directly, independently of the exact-test code.
    local = read("profiles").query("gap==0.20 and study=='This Study'")
    plot = read("ranked_sites")
    for t in summary[summary.analysis.isin(["Study scores", "Study sites"])].itertuples():
        if t.analysis == "Study scores":
            v = local[local.axis == t.outcome].set_index("diagnosis").score
        else:
            v = (
                plot[(plot.factor == t.outcome) & (plot.study == "This Study")]
                .set_index("diagnosis")
                .measured
            )
        a = v.loc[t.first].to_numpy()
        b = v.loc[t.second].to_numpy()
        assert (len(a), len(b)) == (t.n_first, t.n_second)
        delta = a.mean() - b.mean()
        vals = np.r_[a, b]
        ix = np.array(list(combinations(range(len(vals)), len(a))))
        sums = vals[ix].sum(axis=1)
        null = sums / len(a) - (vals.sum() - sums) / len(b)
        assert len(null) == t.assignments == comb(len(vals), len(a))
        same([t.estimate, t.p], [delta, np.mean(abs(null) >= abs(delta) - 1e-9)])
    # Refit the public binary contrasts with indicator columns for each block.
    for t in summary[summary.analysis == "Grouped sites"].itertuples():
        key = "flow_group" if t.first == "At least 50%" else "score_group"
        v = plot[(plot.factor == t.outcome) & plot[key].notna()]
        high = v[key].eq(t.first)
        assert (high.sum(), (~high).sum()) == (t.n_first, t.n_second)
        strata = pd.get_dummies(v.diagnosis + "-" + v.tissue)
        beta = np.linalg.lstsq(np.c_[high, strata].astype(float), v.measured, rcond=None)[0]
        same(t.estimate, beta[0])
    h = summary.query("analysis=='EBF1 check'").set_index("outcome")
    same(h.loc[["Measured", "EBF1", "Residual"], "estimate"], read("example").effect)
    for t in read("factor_tests").query("test=='subtype' and factor=='EBF1'").itertuples():
        same(h.loc[t.signal, ["p", "q"]].to_numpy(float), [t.p, t.q_all])
    print("Verified the 62 score and group checks against their full correction families.")


def check():
    check_comparisons()
    m = read("inventory")
    active = m[["B-ALL index", "AML index"]].notna().all(axis=1)
    assert len(m) == 64 and active.sum() == 16 and m.library_id.is_unique
    assert m.collection.eq("ONT").sum() == 27 and m.loc[active, "collection"].eq("ONT").all()
    assert not m.purity_established.any()
    y = read("profiles")
    assert not y.duplicated(["unit", "axis", "gap"]).any() and len(y) == 52 * 6
    y = y[y.gap.eq(0.20)]
    assert y.usable.all() and (y.chrom_low < y.chrom_high).all()
    assert y.unit.nunique() == 52 and y.flow.notna().sum() == 62
    assert set(y.query("study=='This Study'").library) == set(m.loc[active, "library_id"])
    for axis in ("B-ALL", "AML"):
        a = y[(y.axis == axis) & (y.study == "This Study")].set_index("library")
        same(a.score, m.set_index("library_id").loc[a.index, axis + " index"])
    panel = read("markers")
    assert panel.groupby("axis").size().to_dict() == {"B-ALL": 5937, "AML": 504}
    assert not panel.duplicated(["axis", "chrom", "start"]).any()
    assert len(panel.drop_duplicates(["chrom", "start"])) == 6386
    z = read("dilutions")
    assert len(z) == 8640 and not z.duplicated(["axis", "held_out", "normal", "coverage", "input"]).any()
    assert (z.trained == z.axis.map({"B-ALL": 3, "AML": 11})).all()
    assert z.score.notna().all()
    same(z.abs_error, abs(z.score - z.input))
    same(z.groupby(["axis", "held_out", "input"]).score.median(), read("recovery").score)
    ref = read("marrow")
    assert len(ref) == 144 and ref.score.notna().all()
    assert ref[ref.axis.eq("AML")].source.value_counts().to_dict() == {"Blast": 62, "CD34": 10}
    t = read("clinical")
    assert len(t) == 24 and set(t[t.primary].n) == {10, 21}
    same(bh(t.p), t.q_all)
    for row in t[t.primary].itertuples():
        z = y[(y.axis == row.axis) & (y.diagnosis == row.axis.replace("B-", ""))].dropna(subset=["flow"])
        ranks = z[["score", "flow"]].rank()
        r = ranks - ranks.groupby(z.material).transform("mean")
        same(r.corr().iloc[0, 1], row.rho)
    f = read("methylation")
    assert len(f) == 52 * 152 and f.measured.between(0, 100).all() and f.windows.min() >= 50
    assert not f.duplicated(["factor", "unit"]).any()
    same(f.measured - f.expected, f.residual)
    t = read("factor_tests")
    assert len(t) == 912 and t.factor.nunique() == 152
    same(t.q_all, bh(t.p))
    displays = read("ranked_sites")
    assert len(displays) == 520 and displays.factor.nunique() == 10
    public = f.query("study=='GSE280090'")
    top = public.query("flow>=50").groupby("factor").measured.median()
    order = displays.groupby("factor").order.first().sort_values().index.tolist()
    assert [*top.nlargest(5).index, *top.nsmallest(5).index] == order
    for group, ns in [("score_group", [17, 19]), ("flow_group", [13, 18])]:
        assert sorted(displays.groupby(["order", group]).size().tolist()) == [ns[0]] * 10 + [ns[1]] * 10
    a = read("example").set_index("component")
    same(a.effect.Measured, a.effect.Expected + a.effect.Residual)
    # Rebuild the EBF1 coefficient by fitting subtype and material together.
    ebf = public.query("factor=='EBF1'")
    x = np.column_stack([np.ones(len(ebf)), ebf.diagnosis.eq("ALL"), ebf.tissue.eq("PB")])
    coef = np.linalg.lstsq(x, ebf[["measured", "expected", "residual"]].values, rcond=None)[0]
    same(coef[1], a.effect)
    print(
        "Verified 64-library inventory, 8,640 dilutions, 24 clinical comparisons, 912 factor tests and 520 ranked site values."
    )


if __name__ == "__main__":
    check()
