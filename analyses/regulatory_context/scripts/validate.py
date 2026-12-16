"""Recompute the headline statistics in Figures 6–7 from the exported donor data."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, wilcoxon, fisher_exact, ttest_ind, pearsonr

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
CLOSE = np.testing.assert_allclose


def read(key):
    return pd.read_table(HERE / "results" / f"{key}.tsv")


def contrasts():
    t = pd.read_table(ROOT / "Fig5/source_data/tf_tests.tsv").query("mark=='pooled'")
    pos = t.query("family=='location'")
    diag = t.query("comparison=='ALL vs control'")
    assert len(pos) == len(diag) == 754
    assert (pos.p < 0.05).sum() == 657 and (diag.p < 0.05).sum() == 26
    assert (pos.q < 0.05).sum() == 648 and (diag.q < 0.05).sum() == 0
    ext = pd.read_table(HERE.parent / "external_methylomes/results/motifs.tsv").query(
        "mark=='pooled'"
    )
    pair = pos.merge(ext, on="matrix", suffixes=("_here", "_ext"), validate="1:1")
    assert len(pair) == 754
    assert (
        (pair.effect_pp_here * pair.effect_pp_ext > 0) & (pair.q_here < 0.05) & (pair.q_ext < 0.05)
    ).sum() == 630
    all_tests = read("diagnoses")
    assert len(all_tests) == 9048 and all_tests.q.min() > 0.05
    CLOSE(false_discovery_control(all_tests.p), all_tests.q)
    rows = read("motif_transfer")
    null = read("motif_permutations")
    assert len(null) == 84 and len(rows) == 14
    assert rows.q.lt(0.05).all() and rows.local_q.ge(0.05).all()
    assert (rows.difference < 0).all() and (rows.local_difference < 0).all()
    obs = null.loc[null.observed].squeeze()
    CLOSE(obs.aligned_mean, -rows.local_difference.mean())
    CLOSE(obs.p, null.aligned_mean.abs().ge(abs(obs.aligned_mean) - 1e-9).mean())
    CLOSE(obs.p, 4 / 84)
    CLOSE(obs.concordance_p, null.concordant.eq(14).mean())
    for _, g in read("examples").groupby(["display", "study"]):
        low = g[g.upper == 0].measurement
        high = g[g.upper == 1].measurement
        CLOSE(ttest_ind(low, high).pvalue, g.p.iloc[0])
        CLOSE(pearsonr(g.exposure_value, g.measurement).statistic, g.r.iloc[0])


def occupancy():
    ref = read("ctcf_peaks")
    assert ref.post.eq(2).all() and ref.pre.ne(1).all()
    assert (ref.pre.eq(0) == ref.binding.eq("Gained")).all()
    assert (ref.distance.le(2500) == ref.context.eq("Promoter")).all()
    mapped = read("ctcf_matching")
    assert not mapped.duplicated(["chrom", "pos"]).any()
    group = mapped.groupby("pair")
    assert group.size().eq(2).all() and group.binding.nunique().eq(2).all()
    assert group[["context", "island", "possible"]].nunique().eq(1).all().all()
    assert mapped.groupby("context").pair.nunique().to_dict() == {"Promoter": 228, "Distal": 1475}
    samples = read("ctcf_donors_matched")
    assert len(samples) == 54 * 4 and samples.calls.ge(20).all()
    CLOSE(samples.pct, 100 * samples.modified / samples.calls)
    checks = read("ctcf_tests_matched")
    for row in checks.itertuples():
        m = samples[(samples.study == row.study) & (samples.context == row.context)]
        v = m.pivot(index="sample", columns="binding", values="pct")
        assert len(v) == row.donors == row.higher
        assert (v.Gained > v.Retained).all()
        CLOSE(v.median().values, [row.gained, row.retained])
        CLOSE(wilcoxon(v.Gained, v.Retained).pvalue, row.p)
    CLOSE(false_discovery_control(checks.p), checks.q)
    h = ref.dropna(subset=["ac_wt"]).copy()
    g = h.groupby(["chrom", "tss"])
    concordant = g.binding.nunique().eq(1)
    unique = g.first().loc[concordant].query("ac_wt==0")
    summary = read("ctcf_acetylation").set_index("binding")
    counts = pd.crosstab(unique.binding, unique.ac_dko).loc[summary.index, [1, 0]].values
    np.testing.assert_array_equal(counts, summary[["acquired", "absent"]])
    CLOSE(fisher_exact(counts), summary.iloc[0][["odds_ratio", "p"]].values)


def biological_processes():
    terms = read("go")
    assert len(terms) == 6312 and terms.go_id.nunique() == 3156
    assert terms.universe.eq(15321).all() and terms.q.min() > 0.05
    assert terms.groupby("arm").selected.first().to_dict() == {"Higher": 359, "Lower": 145}
    CLOSE(false_discovery_control(terms.p), terms.q)
    CLOSE(terms.enrichment, terms.overlap / terms.expected)
    assert (
        terms.genes.fillna("").str.split("|", regex=False).map(lambda g: sum(bool(v) for v in g))
        == terms.overlap
    ).all()


if __name__ == "__main__":
    contrasts()
    occupancy()
    biological_processes()
    print("Verified motif, subtype, occupancy, acetylation and GO results.")
