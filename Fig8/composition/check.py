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
    """Check every dot and top-three ring against the position table and EB50."""
    from marker_cpg import inputs

    regions, sites, units, m, n = inputs()
    coverage, fractions = read("marker_samples"), read("state_contributions")
    dots = read("marker_signal")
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
    assert len(dots) == 16 * 17
    assert np.array_equal(dots.groupby("unit").top_three.sum(), np.full(16, 3))
    assert not dots.duplicated(["unit", "state"]).any()
    assert set(dots.state) == set(read("states").state)
    assert dots.column.eq(dots.unit.map(coverage.set_index("unit").column)).all()
    assert dots.diagnosis.eq(dots.unit.map(check.diagnosis)).all()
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
    print("Verified 140,278 CpGs, 272 dots and 48 EB50 rings.")


def verify_context():
    """The seven exclusive categories must partition every genome-wide count."""
    from genomic_context import CONTEXT, display_samples

    local = display_samples().set_index("unit")
    samples = read("coverage").set_index("unit")
    full = pd.concat(
        [read("genomic_context"), read("public_context")], ignore_index=True
    )
    assert set(full.unit) == set(samples.index) and full["sample"].nunique() == 52
    codes = full.groupby("unit")["sample"].first()
    assert codes.loc[local.index].equals(local["sample"])
    assert codes.drop(local.index).str.fullmatch(r"GSM\d+").all()
    assert full.groupby("unit")["sample"].nunique().eq(1).all()
    assert full.groupby("unit").diagnosis.nunique().eq(1).all()
    assert full.diagnosis.eq(full.unit.map(samples.diagnosis)).all()
    assert (
        len(full) == 52 * 17 and not full.duplicated(["unit", "feature", "scope"]).any()
    )
    assert (full.measured_cpg > 0).all() and (
        full.measured_cpg <= full.reference_cpg
    ).all()
    assert (full.calls_5mc + full.calls_5hmc <= full.calls).all()
    assert full.modified_pct.between(0, 100).all()
    close(full.modified_pct, full.mean_5mc_pct + full.mean_5hmc_pct)
    close(full.coverage_pct, 100 * full.measured_cpg / full.reference_cpg)
    p = full.query("scope=='Partition'")
    assert len(p) == 52 * 7 and set(p.feature) == set(CONTEXT)
    totals = p.groupby("unit").sum(numeric_only=True)
    close(totals.share_measured_pct, 100)
    close(totals.reference_share_pct, 100)
    assert totals.reference_cpg.eq(27660298).all()
    close(
        full.share_measured_pct,
        100 * full.measured_cpg / full.unit.map(totals.measured_cpg),
    )
    raw = full.query("scope=='Overlap'").set_index(["unit", "feature"])
    for t in p.itertuples():
        all_hits = raw.loc[t.unit, t.feature]
        assert (
            t.measured_cpg <= all_hits.measured_cpg
            and t.reference_cpg <= all_hits.reference_cpg
        )
    assert len(raw) == 52 * 10
    close(
        full.reference_share_pct,
        100 * full.reference_cpg / totals.reference_cpg.iloc[0],
    )
    assert full.groupby(["scope", "feature"]).reference_cpg.nunique().eq(1).all()
    assert (full.measured_cpg <= full.calls).all()
    genes = raw.xs("Gene body", level="feature")
    parts = ["5′ UTR", "Coding exon", "Intron", "3′ UTR"]
    body = p[p.feature.isin(parts)].groupby("unit").measured_cpg.sum()
    assert body.le(genes.measured_cpg.reindex(body.index)).all()
    print("Verified 364 genomic partitions and 520 overlapping measurements.")
    public = read("public_markers")
    assert len(public) == 36 * 17 and public["sample"].eq(public.unit.map(codes)).all()
    signal = pd.concat([read("marker_signal"), public])
    assert (
        signal.covered.between(1, signal.sites).all()
        and signal.groupby("state").sites.nunique().eq(1).all()
    )
    profile = read("context_global")
    tests = read("context_tests")
    for t, n in [(profile, 9), (tests, 102)]:
        assert len(t) == n and t.p.between(0, 1).all()
        close(t.q, adjust(t.p.to_numpy()))
    # Recompute all effect sizes from within-material group means.
    markers = signal.pivot(index="unit", columns="state", values="modified_pct")
    frame = pd.concat([p, genes.reset_index().assign(feature="Gene body")])
    mod, loc = [
        frame.pivot(index="unit", columns="feature", values=k)
        for k in ("modified_pct", "share_measured_pct")
    ]
    mod["All autosomes"] = (
        (p.modified_pct * p.share_measured_pct / 100).groupby(p.unit).sum()
    )
    eligible = samples.query("diagnosis!='Control' and tissue!='Mixed'")
    for cohort, subset in tests.groupby("study"):
        meta = eligible if cohort == "Combined" else eligible[eligible.study == cohort]
        assert (subset.n_all == meta.diagnosis.eq("ALL").sum()).all()
        assert (subset.n_aml == meta.diagnosis.eq("AML").sum()).all()
        for endpoint, block in [
            ("Modification", mod),
            ("Location", loc),
            ("EB50 markers", markers),
        ]:
            effects, weights = [], []
            for _, people in meta.groupby(["study", "tissue"]):
                a = block.loc[people[people.diagnosis == "ALL"].index]
                b = block.loc[people[people.diagnosis == "AML"].index]
                effects.append(a.mean() - b.mean())
                weights.append(len(a) * len(b) / len(people))
            net = np.average(effects, weights=weights, axis=0)
            result = subset[subset.endpoint == endpoint].set_index("feature")
            close(result.loc[block.columns, "all_minus_aml_pp"], net)
            keep = (
                block.columns.isin(CONTEXT)
                if endpoint != "EB50 markers"
                else np.ones(17, bool)
            )
            entry = profile[
                (profile.study == cohort) & (profile.endpoint == endpoint)
            ].iloc[0]
            close(entry.rms_pp, np.sqrt(np.mean(net[keep] ** 2)))
    print(
        "Checked 102 within-material estimates, nine profile statistics and both FDR families."
    )


def verify_subtype():
    """Verify predictions, loss curves, paired counts and additive explanations."""
    from genomic_context import display_samples
    from scipy.stats import binomtest, rankdata

    people = display_samples().query("diagnosis!='Control'")
    targets = people.set_index("sample").diagnosis
    public = read("public_markers").groupby("sample").unit.first()
    groups = read("coverage").set_index("unit")
    targets = pd.concat([targets, public.map(groups.diagnosis)])
    assert targets.index.is_unique and len(targets) == 45
    pred = read("subtype_predictions")
    metrics = read("subtype_metrics").set_index(["evaluation", "model"])
    assert len(pred) == 252 and len(metrics) == 13 and metrics.index.is_unique
    isolated = read("subtype_single_predictions").rename(columns={"state": "model"})
    singles = read("subtype_single_metrics").rename(columns={"state": "model"})
    assert len(isolated) == 45 * 17 and len(singles) == 2 * 17
    assert not singles.duplicated(["evaluation", "model"]).any()
    assert set(singles.model) == set(read("marker_signal").state)
    base_folds = pred[pred.model == "Network"].set_index("sample").fold
    assert isolated.fold.eq(isolated["sample"].map(base_folds)).all()
    standalone = isolated[isolated.model == "Myeloid progenitor"].set_index("sample")
    close(
        standalone.score,
        pred[pred.model == "Myeloid only"]
        .set_index("sample")
        .loc[standalone.index]
        .score,
    )
    all_predictions = pd.concat([pred, isolated], ignore_index=True)
    all_metrics = pd.concat([metrics, singles.set_index(["evaluation", "model"])])
    assert all_metrics.index.is_unique
    assert all_predictions.diagnosis.eq(all_predictions["sample"].map(targets)).all()
    assert all_predictions.score.between(0, 1).all()
    assert all_predictions.call.eq(
        np.where(all_predictions.score >= 0.5, "ALL", "AML")
    ).all()
    for key, table in all_predictions.groupby(["evaluation", "model"]):
        expected = set(public.index if key[0] == "Public CV" else people["sample"])
        assert set(table["sample"]) == expected and table["sample"].is_unique
        y = table.diagnosis.eq("ALL")
        call = table.call.eq("ALL")
        tp, tn = (call & y).sum(), (~call & ~y).sum()
        m = all_metrics.loc[key]
        assert (m.n, m.correct) == (len(y), tp + tn)
        close(m.all_f1, 2 * tp / (y.sum() + call.sum()))
        close(m.aml_f1, 2 * tn / ((~y).sum() + (~call).sum()))
        close(m.all_recall, tp / y.sum())
        close(m.aml_recall, tn / (~y).sum())
        close(m.all_precision, tp / call.sum() if call.any() else np.nan)
        close(m.aml_precision, tn / (~call).sum() if (~call).any() else np.nan)
        close(m.accuracy, (tp + tn) / len(y))
        close(m.balanced_accuracy, 0.5 * (tp / y.sum() + tn / (~y).sum()))
        close(
            m.macro_f1, tp / (y.sum() + call.sum()) + tn / ((~y).sum() + (~call).sum())
        )
        auc = (rankdata(table.score)[y].sum() - y.sum() * (y.sum() + 1) / 2) / (
            y.sum() * (~y).sum()
        )
        close(auc, m.roc_auc)
        if key[0] == "Study transfer":
            close([m.ci_low, m.ci_high], binomtest(tp + tn, len(y)).proportion_ci())
    curve = read("subtype_curves")
    assert len(curve) == 205 and set(curve.epoch) == set(range(41))
    cv = pred.query("evaluation=='Public CV' and model=='Network'")
    for k, path in curve.groupby("fold"):
        t = cv[cv.fold == k]
        y = t.diagnosis.eq("ALL")
        assert set(t.diagnosis) == {"AML", "ALL"} and path.epoch.is_unique
        assert path.n_held_out.eq(len(t)).all() and path.n_fit.eq(36 - len(t)).all()
        close(
            path[path.epoch == 40].held_out.iloc[0],
            -0.5 * (np.log(t.score[y]).mean() + np.log1p(-t.score[~y]).mean()),
        )
    transfer = pred.query(
        "evaluation=='Study transfer' and model=='Network'"
    ).set_index("sample")
    assert list(transfer.index) == people["sample"].tolist()
    starts = read("subtype_starts").set_index("sample").loc[transfer.index]
    assert starts.shape == (9, 5)
    close(starts.mean(axis=1), transfer.score)
    signals = (
        read("marker_signal")
        .pivot(index="unit", columns="state", values="modified_pct")
        .loc[people.unit]
    )
    signals.index = transfer.index
    shap = read("subtype_shap")
    assert shap.baseline.nunique() == 1 and len(shap) == 9 * 17
    close(
        shap.pivot(index="sample", columns="state", values="modified_pct").loc[
            signals.index
        ],
        signals,
    )
    close(
        shap.groupby("sample").shap_all_score.sum().loc[signals.index]
        + shap.baseline.iloc[0],
        transfer.score,
    )
    close(shap.all_score, shap["sample"].map(transfer.score))
    rank = read("subtype_importance").set_index("state")
    assert (
        len(rank) == 17
        and rank.index.is_unique
        and rank.mean_abs_shap.is_monotonic_decreasing
    )
    close(
        rank.mean_abs_shap,
        shap.shap_all_score.abs().groupby(shap.state).mean().loc[rank.index],
    )
    by_label = (
        shap.groupby(["state", shap["sample"].map(transfer.diagnosis)])
        .shap_all_score.mean()
        .unstack()
    )
    close(
        rank[["mean_in_aml", "mean_in_all"]], by_label.loc[rank.index, ["AML", "ALL"]]
    )
    pairs = read("linked_cpg")
    assert len(pairs) == 9 * 17 and set(pairs["sample"]) == set(transfer.index)
    assert pairs.pairs.ge(pairs.molecules).all() and pairs.molecules.gt(0).all()
    assert pairs.pairs.eq(pairs.both + pairs.neither + pairs.discordant).all()
    close(pairs.both_pct, 100 * pairs.both / pairs.pairs)
    close(pairs.discordant_pct, 100 * pairs.discordant / pairs.pairs)
    omissions = read("subtype_omissions")
    assert (
        len(omissions) == 45 * 17
        and omissions.groupby("sample").omitted.nunique().eq(17).all()
    )
    null = read("subtype_permutations")
    assert len(null) == 8 and set(null.assignments) == {9, 84}
    close(null.tail_fraction, null.at_least_observed / null.assignments)
    depth = read("subtype_thinning")
    assert len(depth) == 36 and depth.correct.between(0, depth.draws).all()
    close(
        depth[depth.fraction == 1].set_index("sample").score_median.loc[transfer.index],
        transfer.score,
    )
    print(
        "Verified 252 model scores, 765 single-set scores, 205 curve points, 153 SHAP values and 153 paired-CpG summaries."
    )


def verify():
    verify_subtype()
    verify_cpg()
    verify_context()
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
