"""Recompute plotted summaries from the saved per-person tables before drawing."""

from pathlib import Path
from itertools import product, combinations
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control as adjust

OUT = Path(__file__).resolve().parent / "results"


def read(name):
    return pd.read_table(OUT / (name + ".tsv"))


def close(x, y):
    np.testing.assert_allclose(x, y, atol=1.0e-8)


def verify_states():
    """Reconcile all local predictions and independently check the exact tests."""
    from itertools import permutations
    from scipy.stats import rankdata

    parts = read("state_contributions")
    means = read("state_means")
    values = read("factor_values").query(
        "study == 'This Study' and scenario == 'Binding regions'"
    )
    public = read("contrasts").query(
        "study == 'GSE280090' and scenario == 'Binding regions' and q < 0.05"
    )
    selected = set(public.groupby("factor").size().loc[lambda sizes: sizes == 2].index)
    assert set(parts.factor) == selected and len(selected) == 8
    assert set(parts.state) == set(read("states").state)
    assert (
        len(parts) == 16 * 8 * 17
        and not parts.duplicated(["unit", "factor", "state"]).any()
    )
    assert parts.groupby(["unit", "state"]).fraction.nunique().eq(1).all()
    close(
        parts.fraction * (parts.site_ref_pct - parts.flank_ref_pct),
        parts.contribution_pp,
    )
    breakdown = parts.groupby(["unit", "diagnosis", "tissue", "factor"])
    predicted = breakdown[["site_pp", "flank_pp", "contribution_pp"]].sum()
    truth = values.set_index(predicted.index.names).loc[predicted.index]
    close(
        predicted.values, truth[["site_expected", "flank_expected", "expected"]].values
    )
    close(breakdown.fraction.sum(), 1)
    close(truth.observed - predicted.contribution_pp, truth.residual)
    # The per-person summary beneath the heatmaps is valid only if the leading
    # reference really is the same for all eight factors within each person.
    assert breakdown.leading.sum().eq(1).all()
    leaders = parts[parts.leading]
    assert leaders.groupby("unit").state.nunique().eq(1).all()
    assert leaders.index.equals(
        parts.loc[parts.groupby(["unit", "factor"]).fraction.idxmax()]
        .sort_index()
        .index
    )
    g = parts.groupby(["diagnosis", "factor", "state"])
    displayed = means.set_index(["diagnosis", "factor", "state"]).sort_index()
    close(g.contribution_pp.mean(), displayed.mean_pp)
    close(g.fraction.mean(), displayed.mean_fraction)
    close(g.leading.sum(), displayed.people_leading)
    tests = read("state_associations")
    assert len(tests) == 4 * 136
    assert not tests.duplicated(["analysis", "state", "factor"]).any()
    for name, table in tests.groupby("analysis"):
        assert set(table.factor) == selected and set(table.state) == set(parts.state)
        assert len(table) == 136 and table.family_size.eq(136).all()
        close(adjust(table.p), table.q)
        assert table.rank_r.abs().le(1).all()
        assert table.assignments.eq(
            {
                "Primary": 120960,
                "Known material": 20160,
                "Separate molecules": 120960,
                "Leukemia only": 24,
            }[name]
        ).all()
    # Independent enumeration by combining all block dot products, not shuffling
    # columns of one large matrix. Recheck the primary P value of every pair.
    for t in tests[tests.analysis == "Primary"].itertuples():
        pair = parts[(parts.factor == t.factor) & (parts.state == t.state)]
        z = pair.merge(
            truth.reset_index()[["unit", "factor", "observed"]],
            on=["unit", "factor"],
            validate="one_to_one",
        )
        null, observed, x2, y2 = np.zeros(1), 0.0, 0.0, 0.0
        for _, block in z.groupby(["diagnosis", "tissue"]):
            x, y = (
                rankdata(block[col]) / len(block) for col in ("fraction", "observed")
            )
            x -= x.mean()
            y -= y.mean()
            observed += x @ y
            x2 += x @ x
            y2 += y @ y
            dots = np.asarray(list(permutations(x))) @ y
            null = np.add.outer(null, dots).ravel()
        assert len(null) == t.assignments
        close(t.rank_r, observed / np.sqrt(x2 * y2))
        close(t.p, (np.abs(null) >= abs(observed) - 1e-12).mean())
    print("Verified 2,176 state contributions and 136 exact tests in This Study.")


def verify_cpg():
    """Check every band, dot and top-three ring against the position table and EB50."""
    from marker_cpg import inputs, BANDS

    regions, sites, units, m, n = inputs()
    coverage, fractions = read("marker_samples"), read("state_contributions")
    dots, bands = read("marker_signal"), read("marker_bands")
    assert len(sites) == 140278 and len(regions) == 9496
    assert sites.start.ge(0).all() and (sites.start % 1000 < 999).all()
    assert not sites.duplicated(["chrom", "start"]).any()
    np.testing.assert_array_equal(
        sites.region, sites.chrom * 300000 + sites.start // 1000
    )
    np.testing.assert_array_equal(
        sites.region.value_counts().loc[regions.index], regions.sites
    )
    assert (n.sum(axis=1) > 0).sum() == 138710
    assert len(units) == len(coverage) == 16 and coverage.unit.is_unique
    assert coverage.diagnosis.tolist() == ["AML"] * 3 + ["ALL"] * 6 + ["Control"] * 7
    ref = read("coverage").set_index("unit").loc[units].reset_index()
    assert ref.study.eq("This Study").all()
    assert list(coverage.unit) == list(
        ref.sort_values(
            ["diagnosis", "precursor_pct", "unit"],
            key=lambda s: (
                s.map({"AML": 0, "ALL": 1, "Control": 2})
                if s.name == "diagnosis"
                else s
            ),
        ).unit
    )
    check = coverage.set_index("unit").loc[units]
    assert (check.diagnosis.to_numpy() == ref.diagnosis.to_numpy()).all()
    close(check.calls, n.sum(0))
    close(check.modified_calls, m.sum(0))
    close(check.covered, (n > 0).sum(0))
    assert ((n > 0).sum(), n.sum()) == (438825, 675086)
    x = np.divide(m * 100.0, n, out=np.full(n.shape, np.nan), where=n > 0)
    close(check.modified_pct, np.nanmean(x, axis=0))
    assert len(dots) == 16 * 17 and len(bands) == len(dots) * BANDS
    assert np.array_equal(dots.groupby("unit").top_three.sum(), np.full(16, 3))
    assert not bands.duplicated(["band", "unit", "state"]).any()
    assert set(dots.state) == set(read("states").state)
    assert set(bands.state) == set(dots.state)
    for source in (dots, bands):
        assert source.column.eq(
            source.unit.map(coverage.set_index("unit").column)
        ).all()
        assert source.diagnosis.eq(source.unit.map(check.diagnosis)).all()
    raw = fractions.drop_duplicates(["unit", "state"]).pivot(
        index="unit", columns="state", values="fraction"
    )
    rank = raw.rank(axis=1, ascending=False)
    table = sites.join(regions[["state", "contrast_pp"]], on="region")
    assert regions.state.str.contains("|", regex=False).sum() == 3
    for state, block in dots.groupby("state"):
        use = table.state.str.split("|", regex=False).apply(
            lambda values: state in values
        )
        ix = table[use].sort_values(["contrast_pp", "chrom", "start"]).index.to_numpy()
        means = block.set_index("unit").loc[units]
        close(means.eb50_pct, 100 * raw.loc[units, state])
        np.testing.assert_array_equal(means.top_three, rank.loc[units, state] <= 3)
        assert means.sites.eq(len(ix)).all()
        close(means.covered, (n[ix] > 0).sum(0))
        close(means.modified_pct, np.nanmean(x[ix], axis=0))
        parts = bands[bands.state == state].set_index(["band", "unit"])
        for j, subset in enumerate(np.array_split(ix, BANDS), 1):
            part = parts.loc[j].loc[units]
            assert part.sites.eq(len(subset)).all()
            count = (n[subset] > 0).sum(0)
            close(part.covered, count)
            assert np.array_equal(part.modified_pct.isna(), count == 0)
            close(
                part.modified_pct.fillna(0),
                np.nansum(x[subset], axis=0) / np.maximum(1, count),
            )
    print("Verified 140,278 CpGs, 3,264 bands, 272 dots and 48 EB50 rings.")


def verify():
    verify_cpg()
    verify_states()
    design = read("design").iloc[0]
    assert (design.marker_union, design.eligible_bins, design.binding_bins) == (
        9496,
        389109,
        296737,
    )
    assert read("zhou_regions").bins.sum() == 11795
    assert read("states").precursor.sum() == 4 and read("states").profiles.sum() == 247
    assert read("factor_coverage").used.sum() == 147
    perf = read("prediction").query("primary")
    close(perf.q, adjust(perf.p))
    assert (perf.q < 0.0001).all()
    metrics = read("model_tests")
    close(metrics.q, adjust(metrics.p))
    patient = read("participants").query(
        "scenario=='Binding regions' and permutation=='Across cohort'"
    )
    assert patient.unit.is_unique and len(patient) == 52
    for study, n in [("This Study", 15), ("GSE280090", 29)]:
        d = patient.query("study==@study").set_index("unit")
        loss = (
            read("loss_matrix")
            .query("study==@study")
            .pivot(index="recipient", columns="source", values="mse")
            .loc[d.index, d.index]
        )
        close(d.own, np.diag(loss))
        close(d.gain, loss.mean(axis=1) - d.own)
        assert (d.gain > 0).sum() == n
        s = (
            read("specificity")
            .query("study==@study and Q==0")
            .set_index("unit")
            .loc[d.index]
        )
        close(d.own, s.own)
        assert (s.mature_only > s.own).all()
        close(100 * (1 - d.own / d.common), s.gain)
    v = read("factor_values").query(
        "scenario=='Binding regions' and diagnosis!='Control' and tissue!='Mixed'"
    )
    close(v.observed - v.expected, v.residual)
    results = read("contrasts").query("scenario=='Binding regions'")
    close(results.q_all_primary, adjust(results.p))
    # Directly form means for every group. In the pooled model each source
    # and material pair has its own baseline and information weight.
    for study, d in results.groupby("study"):
        close(d.q, adjust(d.p))
        assert len(d) == 294
        data = v if study == "Combined" else v[v.study == study]
        weights = []
        differences = []
        for _, group in data.groupby(["study", "tissue"]):
            na, nb = group.groupby("diagnosis").unit.nunique().loc[["ALL", "AML"]]
            weights.append(na * nb / (na + nb))
            means = group.groupby(["diagnosis", "factor"])[
                ["observed", "residual"]
            ].mean()
            differences.append(
                (means.loc["ALL"] - means.loc["AML"])
                .loc[sorted(d.factor.unique())]
                .values
            )
        actual = np.average(differences, axis=0, weights=weights)
        close(
            actual,
            d.pivot(index="factor", columns="contrast", values="estimate").values,
        )
    assert (results.query("study=='This Study'").q >= 0.05).all()
    public = results.query("study=='GSE280090' and q<.05")
    A, B = [set(public[public.contrast == c].factor) for c in ["Observed", "Residual"]]
    assert (len(A), len(B), len(A & B)) == (24, 11, 8)
    r = read("transfer").iloc[0]
    assert (r.agree, r.assignments) == (9, 9)
    # Independent enumeration of all nine local assignments for the example.
    m = v.query("study=='This Study' and factor=='EBF1'")
    obs = []
    for _, g in m.groupby("tissue"):
        z = g.residual.values
        count = (g.diagnosis == "ALL").sum()
        obs.append(
            [
                z[list(ix)].mean() - np.delete(z, ix).mean()
                for ix in combinations(range(len(z)), count)
            ]
        )
    draws = np.array(list(product(*obs))).mean(axis=1)
    e = results.query(
        "study=='This Study' and contrast=='Residual' and factor=='EBF1'"
    ).iloc[0]
    close(e.p, np.mean(abs(draws) >= abs(e.estimate) - 1.0e-8))
    print(
        "Verified 52 profiles, 882 primary contrasts, 9 local assignments and all plotted denominators."
    )


if __name__ == "__main__":
    verify()
