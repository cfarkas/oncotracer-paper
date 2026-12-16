"""Recompute displayed summaries from patient-level observations and verify cohort membership."""

from shared import OUT, RAW, HERE, SOURCE, np, pd
from scipy.stats import false_discovery_control, spearmanr
from scipy.stats import binomtest
from cohorts import blood
import json, hashlib, sys


def table(name):
    return pd.read_table(OUT / (name + ".tsv"))


def check_inputs(full=False):
    seen = set()
    for manifest in (HERE / "registry").glob("*_sha256.json"):
        for entry in json.loads(manifest.read_text()):
            path = RAW / entry["file"]
            assert path.name not in seen and path.stat().st_size == entry["bytes"]
            if full:
                with path.open("rb") as f:
                    assert hashlib.file_digest(f, "sha256").hexdigest() == entry["sha256"], path
            seen.add(path.name)
    assert len(seen) == 91, len(seen)
    audit = table("mapping")
    leukemia = audit[audit.study == "GSE280090"]
    assert len(leukemia) == 39 and set(leukemia["sample"]) == set(blood()["sample"])
    assert (leukemia.paired_rows >= leukemia.positive_rows).all()
    assert (leukemia.mapped_calls <= leukemia.raw_calls).all()
    assert table("probe_audit").records.sum() == 8147152
    assert not table("probe_audit").read_id.any()


def check_coverage():
    a = table("split_draws")
    assert a.groupby(["study", "sample", "budget", "mark"]).size().eq(12).all()
    assert (a.observed <= a.budget).all() and a.chromosomes.min() >= 10
    m = a.groupby(["study", "sample", "mark", "budget"]).r.median()
    b = table("split").set_index(["study", "sample", "mark", "budget"])
    np.testing.assert_allclose(m, b.loc[m.index, "r"], atol=1e-8)
    paired = m.unstack().dropna()
    assert paired.groupby(["study", "mark"]).size().to_dict() == {
        ("GSE237874", "5mC"): 5,
        ("ONT 2026.11", "5mC"): 4,
        ("ONT 2026.11", "5hmC"): 4,
        ("This Study", "5mC"): 23,
        ("This Study", "5hmC"): 23,
    }
    assert (paired[1000000] > paired[50000]).all()
    samples = blood().query("binary_transfer")
    raw = table("marker_draws")
    raw = raw[(raw.study == "GSE280090") & raw["sample"].isin(samples["sample"])]
    assert len(raw) == 36 * 37 and raw.paired.min() > 0
    np.testing.assert_allclose(raw.observed_pct - raw.normal_pct, raw.difference_pp, atol=1e-7)
    mean = raw.groupby(["sample", "depth"]).observed_pct.mean()
    b = table("markers").set_index(["sample", "depth"])
    np.testing.assert_allclose(mean, b.loc[mean.index, "observed_pct"], atol=1e-7)
    assert mean.max() <= 100 and mean.min() >= 0


def check_motifs():
    a = table("motifs")
    assert len(a) == 2262 and a.donors.eq(38).all()
    assert not a.duplicated(["matrix", "mark"]).any()
    np.testing.assert_allclose(a.center_pct - a.flank_pct, a.effect_pp, atol=1e-7)
    np.testing.assert_allclose(false_discovery_control(a.p.values), a.q, atol=1e-8)
    original = (
        pd.read_table(SOURCE / "tf_tests.tsv").query("family=='location'").set_index(["matrix", "mark"])
    )
    new = a.set_index(["matrix", "mark"]).loc[original.index]
    for k in ["q", "effect_pp"]:
        np.testing.assert_allclose(original[k], new[k + "_local"], atol=1e-7)
    for row in table("motif_summary").itertuples():
        sub = a[a.mark == row.mark]
        local = sub[sub.q_local < 0.05]
        same = local[local.effect_pp * local.effect_pp_local > 0]
        assert (len(sub), len(local), len(same), (same.q < 0.05).sum()) == (
            754,
            row.local,
            row.same_sign,
            row.supported,
        )
        np.testing.assert_allclose(
            spearmanr(sub.effect_pp, sub.effect_pp_local).statistic, row.rank_r, atol=1e-8
        )
    assert a.query("mark=='pooled'").both_supported.sum() == 630


def check_linkage():
    t = table("linked")
    z = table("within_locus").set_index("sample")
    single = z.drop("Combined")
    overall = z.loc["Combined"]
    assert len(single) == 4 and (single.permutations == 200000).all()
    ctcf = t.pivot(index="sample", columns="state", values="mean_ctcf_pct")
    assert (ctcf.high > ctcf.low).all()
    assert (t.groupby("sample").reads.sum() == single.all_reads).all()
    assert single.all_reads.sum() == overall.all_reads == 1365
    assert overall.informative_loci == single.informative_loci.sum() == 88
    np.testing.assert_allclose(overall.within_r, single.within_r.mean())
    assert abs(overall.p - 0.05102) < 1e-5


def check_transfer():
    registry = blood()
    eligible = registry[registry.blood_or_marrow & registry.lineage.isin(["B-ALL", "ETP-ALL", "AML"])]
    assert eligible.id.is_unique and eligible.lineage.value_counts().to_dict() == {"B-ALL":11, "ETP-ALL":1, "AML":25}
    profiles = pd.concat([table("external_features"), table("all_features")]).drop_duplicates()
    assert len(profiles) == 37 * 37 and not profiles.duplicated(["sample","depth","draw"]).any()
    assert set(profiles["sample"]) == set(eligible["sample"])
    np.testing.assert_allclose(profiles.filter(like="EB50_").sum(1), 1, atol=1e-5)
    draws, cases, stats = (table(key) for key in ("transfer_draws", "transfer", "transfer_summary"))
    assert set(cases.donor) == set(eligible["sample"]) and "Control" not in set(cases.truth)
    for task, data in draws.groupby("task"):
        assert data.groupby("donor").replicate.nunique().eq(12).all()
        assert not data.duplicated(["donor", "replicate"]).any()
        cols = [c for c in data if c.startswith("p_") and c != "p_true" and data[c].notna().any()]
        means = data.groupby("donor")[cols].mean()
        check = cases[cases.task == task].set_index("donor", verify_integrity=True).loc[means.index]
        np.testing.assert_allclose(means.sum(1), 1, atol=1e-8)
        np.testing.assert_allclose(check[cols], means, atol=1e-8)
        assert check.predicted.eq(means.idxmax(axis=1).str[2:]).all()
        for truth, part in check.groupby("truth"):
            row = stats[(stats.task == task) & (stats.truth == truth)].squeeze()
            hits = part.predicted.eq(truth).sum()
            assert row.detected == hits and row.cases == len(part) and row.n_controls == 0
            lo, hi = binomtest(hits, len(part)).proportion_ci()
            np.testing.assert_allclose([row.recall,row.lower,row.upper], [hits/len(part),lo,hi])
    folds = table("augmented_folds")
    assert set(folds.donor).isdisjoint(set(cases.donor))
    for task, (n, added) in {"ALL vs controls":(13,12), "AML vs controls":(10,25),
                             "Three classes":(16,37), "Leukemia vs controls":(16,37),
                             "ALL vs AML":(9,37)}.items():
        parts = folds[folds.task == task]
        assert parts.donor.nunique() == n and len(parts) == 2 * n * 12
        assert parts.groupby(["donor","replicate"]).training.nunique().eq(2).all()
        assert parts.training_donors.eq(n - 1 + parts.public_training).all()
        assert parts.public_training.eq(added * parts.training.ne("Local")).all()


if __name__ == "__main__":
    check_inputs("--hash" in sys.argv)
    check_coverage()
    check_motifs()
    check_linkage()
    check_transfer()
    print(
        "Public data, read splits, markers, motif tests, within-site comparisons and study-specific predictions verified."
    )
