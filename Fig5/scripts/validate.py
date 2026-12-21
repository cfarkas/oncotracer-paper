"""Verify coverage, motif contrasts and aligned reads independently of the plots."""

import hashlib, json, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

FIG = Path(__file__).resolve().parents[1]
SHARED = FIG.parent / "Fig5"


def data(key):
    return pd.read_table(SHARED / "source_data" / (key + ".tsv"))


def get(key):
    return data("tf_" + key)


def equal(a, b):
    np.testing.assert_allclose(a, b, atol=1e-8, rtol=1e-7)


def sha(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_coverage():
    s = get("coverage")
    assert s["sample"].nunique() == len(s) == 27 and s.donor.nunique() == 26
    assert s[s["sample"] == "LocalLocal2a9e7f04d339fba9"].group.item() == "AML"
    assert s.loc[s["sample"] == "LocalStudy3298ea3d4d3e2f97", "group"].item() == "ALL"
    assert s.loc[s["sample"] == "LocalStudya2d6a6a8276176f8", "group"].item() == "CNS"
    w = get("windows")
    assert w.groupby("sample").size().nunique() == 1
    for k in ["m", "h", "n"]:
        a = w.groupby("sample")["genome_" + k].sum()
        equal(a, data("chromosome_marks").groupby("sample")[k].sum())
    for region in ["core", "genome"]:
        assert (s[region + "_covered"] <= s[region + "_possible"]).all()
        assert (s[region + "_n"] >= s[region + "_covered"]).all()
        equal(s[region + "_breadth_pct"], s[region + "_covered"] * 100 / s[region + "_possible"])
    equal(s.snvs, s.core + s.near_only + s.away)
    assert (s.below <= s.core).all() and (s.covered_core <= s.core).all()
    ref = get("reference")
    assert len(ref) == 841 and (ref.hits > 0).sum() == 754
    cov = get("native").merge(ref, on=["matrix", "tf"], validate="many_to_one")
    assert len(cov) == 754 * 27
    for name in ["core", "center", "flank"]:
        assert (cov[name + "_covered"] <= cov[name + "_possible"]).all()
        assert (cov[name + "_m"] + cov[name + "_h"] <= cov[name + "_n"]).all()
    probs = get("probabilities").groupby("island").observations.sum()
    assert probs.index.tolist() == [0, 1] and probs.min() > 0
    assert probs.sum() >= s.genome_n.sum()
    independent = json.loads((SHARED / "provenance/island_audit.json").read_text())
    equal(probs, [independent["outside"], independent["inside"]])
    for tag in ("TSS", "CTCF"):
        assert independent[tag] == get("molecules_" + tag).pairs.sum()
    hist = get("tests")
    assert len(hist) == 754 * 9
    for _, g in hist.groupby("family"):
        equal(g.q, false_discovery_control(g.p))
    assert not (hist.query("family=='diagnosis'").q < 0.05).any()
    assert (hist.query("family=='location' and mark=='pooled'").q < 0.05).sum() == 648
    a = cov.query("group!='CNS'").copy()
    for st, field in [("pooled", "mh"), ("5mC", "m"), ("5hmC", "h")]:

        def frac(region):
            return sum(a[region + "_" + k] for k in field) * 100 / a[region + "_n"]

        delta = (frac("center") - frac("flank")).groupby(a.matrix).mean()
        tests = hist[(hist.mark == st) & (hist.family == "location")]
        equal(tests.effect_pp, delta.loc[tests.matrix])
    return s


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=2e-6)


def verify_motifs():
    from scipy.stats import false_discovery_control

    panel = data("tf_panel")
    assert len(panel) == panel.matrix.nunique() == 20 and "ZEB1" in set(panel.factor)
    assert len(data("tf_panel_profiles")) == 20 * 27 * 150
    v = data("tf_cohort_values")
    global_rates = v.query("scope=='All cores'").set_index("donor")
    assert len(global_rates) == 26
    c = data("tf_coverage").groupby("donor")[["core_n", "core_m", "core_h"]].sum()
    for state, k in [("5mC", "m"), ("5hmC", "h")]:
        close(global_rates.loc[c.index, state], 100 * c["core_" + k] / c.core_n)
    t = data("tf_cohort_tests")
    influence = t[t.scope == "Leave one donor out"]
    assert len(t) == 84 + 2 * 19 and len(influence) == 2 * 19
    disease = global_rates[global_rates.cohort.isin(["Leukemia", "CNS tissue"])]
    assert set(influence.omitted_donor) == set(disease.index)
    for donor, pair in influence.groupby("omitted_donor"):
        assert sorted(pair.mark) == ["5hmC", "5mC"]
        close(pair.q, false_discovery_control(pair.p))
        subset = disease.drop(donor)
        for row in pair.itertuples():
            med = subset.groupby("cohort")[row.mark].median()
            close([row.leukemia, row.cns], [med["Leukemia"], med["CNS tissue"]])
            assert row.leukemia_n + row.cns_n == 18
            assert row.permutations == (43758 if row.leukemia_n == 8 else 48620)
    h = influence[influence.mark == "5hmC"]
    assert (h.delta_pp < 0).all() and (h.q < 0.05).sum() == 3
    primary = t.query("scope == 'All cores'")
    assert primary.leukemia_n.eq(9).all() and primary.cns_n.eq(10).all()
    assert primary.permutations.eq(92378).all()
    assert global_rates.loc["LocalStudy8340752b7bcb84ca", "cohort"] == "CNS tissue"
    for x in [t[t.matrix.notna()], t[t.scope == "All cores"]]:
        close(x.q, false_discovery_control(x.p))
    for row in t[t.matrix.notna()].itertuples():
        d = v[v.matrix == row.matrix].pivot(index=["cohort", "donor"], columns="scope", values=row.mark)
        g = (d.Center - d.Flanks if row.scope == "Center minus flanks" else d.Center).groupby(level=0).median()
        close([g["Leukemia"], g["CNS tissue"]], [row.leukemia, row.cns])
    b = data("tf_zeb_bins").query("group!='CNS'").copy()
    assert len(b) == 30 * 16 * 2
    b["pooled"] = b.m + b.h
    tests = data("tf_zeb_tests")
    for r in tests.itertuples():
        field = {"5mC": "m", "5hmC": "h", "pooled": "pooled"}[r.mark]
        group = b[b.factor == r.factor].groupby(["sample", b.bp.abs()])[[field, "calls"]].sum()
        pct = (100 * group[field] / group.calls).unstack()
        close([pct[50].mean(), pct[1450].mean()], [r.center, r.flank])
        assert (pct[50] < pct[1450]).sum() == r.decreased == 16
    rows = data("tf_zeb_tracks")
    blocks = data("tf_zeb_alignments")
    assert set(rows.state) == {1, 2, 3}
    for r in data("tf_zeb_loci").itertuples():
        z = rows[rows.factor == r.factor]
        assert z.donor.nunique() == r.donors == 9 and len(z) == r.support
        assert r.start <= r.motif and r.motif + r.width <= r.end and abs(r.tss - r.summit) <= 350
        for sid, g in z.groupby("sample"):
            a = blocks[(blocks.factor == r.factor) & (blocks["sample"] == sid)]
            positions = g.offset_bp.to_numpy()[:, None] + int(g.read_strand.iloc[0] == "-")
            assert ((a.lo.values <= positions) & (a.hi.values > positions)).any(axis=1).all()
    assert (blocks.mapq >= 20).all()


def main():
    check_coverage()
    verify_motifs()
    info = json.loads((FIG / "provenance/subpanels.json").read_text())
    assert info["source_sha256"] == sha(FIG / "Figure_5.pdf")
    assert "".join(x["panel"] for x in info["panels"]) == "ABCDEFGHIJ"
    assert len(list((FIG / "subpanels").glob("*.pdf"))) == 10
    words = subprocess.check_output(["pdftotext", "-layout", FIG / "Figure_5.pdf", "-"], text=True)
    assert words.count("\f") == 1
    for key in (
        "14 motifs relative to nearby DNA",
        "630 of 648 motifs replicated (97.2%)",
        "ZNF143",
        "GSE280090",
        "NADK",
        "ZEB1",
        "ZEB2",
        "MBP",
        "ZBTB5",
        "754 motifs",
        "NR3C1",
        "NFIX",
        "ALL vs Ctrl",
        "All q",
        "This Study",
        "CNS_tissue=11",
        "LocalStudy6f449086d666035d",
        "Methylation differences in leukemia",
        "NFIB",
        "NR2F6",
    ):
        assert key in words, key
    from subtype_summary import contrast_tests, verify
    points = data("motif_patient_means")
    tests = contrast_tests(points)
    pd.testing.assert_frame_equal(tests, data("motif_group_tests"), check_dtype=False)
    assert tests.assignments.tolist() == [600805296,84]
    assert tests.extreme.tolist() == [1,4]
    assert "Difference in this study" not in words
    delta, p = verify(points)
    assert delta < 0 and np.isclose(p, 4/84)
    test = pd.read_table(FIG / "source_data/cancer_contrasts.tsv")
    assert len(test) == 6032 and (test.q >= 0.05).all()
    np.testing.assert_allclose(test.q, false_discovery_control(test.p), atol=1e-8)
    tracks = pd.read_table(FIG / "source_data/cancer_calls.tsv")
    for tf, calls in tracks.groupby("tf"):
        assert calls.group.nunique() == 4 and calls.state.isin([1, 2, 3]).all()
    files = [
        *(FIG / "source_data").glob("*.tsv"),
        *(SHARED / "source_data").glob("tf_*.tsv"),
        *(FIG.parent / "analyses/regulatory_context/results").glob("*.tsv"),
        *(FIG / "scripts").glob("*.py"),
        SHARED / "scripts/paper_panels.py",
        *FIG.glob("Figure_5*"),
    ]
    report = dict(
        libraries=27,
        matrices=754,
        panels=list("ABCDEFGHIJ"),
        status="passed",
        sha256={str(f.relative_to(FIG.parent)): sha(f) for f in sorted(files)},
    )
    (FIG / "provenance/validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Verified 27 libraries, 754 motifs, cohort contrasts and both reference loci.")


if __name__ == "__main__":
    main()
