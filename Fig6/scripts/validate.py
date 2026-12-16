"""Cross-check the coverage denominators, single-read contrasts and withheld predictions."""

import hashlib, json, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, spearmanr
from xml.etree import ElementTree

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


def check_molecules():
    detail = get("molecule_effects")
    for r in get("molecule_tests").itertuples():
        d = detail[detail.contrast == r.contrast]
        assert len(d) == d["sample"].nunique() == r.donors == 16
        equal(d["first"] - d.second, d.delta_pp)
        equal(d.delta_pp.mean(), r.delta_pp)
        assert (d.delta_pp < 0).sum() == r.lower_donors
    b = get("linked").query("TSS_island==0 and CTCF_island==0")
    g = b.pivot(index="sample", columns="state", values="mean_ctcf_pct")
    d = detail[detail.contrast == "On same read"]
    equal((g.low - g.high).loc[d["sample"]], d.delta_pp)
    controls = get("linked_sensitivity")
    assert controls.eligible_reads.sum() == 7122 and controls.matched_loci.sum() == 12
    assert (controls.distance_adjusted_pp < 0).sum() == 15 and round(
        controls.distance_adjusted_pp.mean(), 1
    ) == -17.0
    assert (controls.matched_loci > 0).sum() == 2
    paired = get("linked_track")
    assert (paired.groupby("row").anchor.nunique() == 2).all() and paired.row.nunique() == 320
    levels = paired.query("anchor=='TSS'").assign(mod=lambda x: x.state > 1).groupby("row")["mod"].mean()
    assert (levels.iloc[:160] <= 0.2).all() and (levels.iloc[160:] >= 0.8).all()
    for key in ["TSS", "CTCF"]:
        equal(get("runs_" + key).groupby("modified").per_1000.sum(), 1000)
        m = get("molecules_" + key)
        equal(m.low + m.intermediate + m.high, m.pairs)
        assert (m.calls >= 5 * m.pairs).all()
        raster = get("raster_" + key)
        assert raster.row.nunique() == 1600
        assert np.all(np.diff(raster.groupby("row").modified.first()) >= -1e-10)
    v = get("alleles")
    equal(v.q, false_discovery_control(v.p))
    assert v.shown.sum() == 1 and (v.shared >= 3).all()
    support = get("allele_support")
    assert len(v) == support.tested.sum() and support.tested.sum() <= support.eligible.sum()
    r = v[v.shown].iloc[0]
    tr = get("read_track").query("-500<=offset_bp<500")
    shared = tr.groupby("offset_bp").allele.nunique()
    assert (shared == 2).sum() == r.shared
    t = tr[tr.offset_bp.isin(shared.index[shared == 2])].copy()
    a = t.assign(rate=t.state > 1).groupby(["allele", "read"]).rate.mean()
    equal([a["REF"].mean(), a["ALT"].mean()], [r.ref_modified, r.alt_modified])
    assert len(support) == 27 and r.context == "Unflagged"
    assert len(v) == get("allele_context").drop(columns="sample").sum().sum()
    within = get("within_locus").set_index("sample")
    donors = within.drop("Combined")
    all_donors = within.loc["Combined"]
    equal(donors.informative_loci.sum(), all_donors.informative_loci)
    equal(donors.within_r.mean(), all_donors.within_r)
    assert donors.p.count() == all_donors.donors == 12
    assert (donors.informative_loci <= donors.repeated_loci).all()
    assert all_donors.all_reads == b.loc[b["sample"].isin(d["sample"]), "reads"].sum()
    equal(donors.q.dropna(), false_discovery_control(donors.p.dropna()))
    focus = get("focus_loci")
    summary = get("focus_summary")
    for a in summary.itertuples():
        sub = focus[(focus["sample"] == a.sample) & (focus.scope == a.scope)]
        assert a.tested == len(sub) and a.unflagged == sub.unflagged.sum()
        if a.scope == "Core":
            assert a.tested == support.set_index("sample").loc[a.sample, "tested"]
    for scope in ["Panel", "Nearby"]:
        sub = focus[focus.scope == scope]
        equal(sub.q, false_discovery_control(sub.p))
    tracks = get("focus_tracks")
    for x in focus[focus.example].itertuples():
        t = tracks[(tracks.scope == x.scope) & (tracks["sample"] == x.sample)]
        shared = t.groupby("offset_bp").allele.nunique()
        t = t[t.offset_bp.isin(shared.index[shared == 2])]
        means = t.assign(rate=t.state > 1).groupby(["allele", "read"]).rate.mean()
        assert (shared == 2).sum() == x.shared
        equal([means["REF"].mean(), means["ALT"].mean()], [x.ref_modified, x.alt_modified])
    return len(v)


def check_diagnoses():
    s = get("matched_substitutions")
    x = data("layer_inputs")
    equal(s.core + s.near + s.away, x.candidates)
    for key in ["CA", "CG", "CT", "TA", "TC", "TG"]:
        equal(s["core_" + key] + s["near_" + key] + s["away_" + key], x[key])
    p = pd.concat([data("layer_predictions"), get("predictions")], ignore_index=True)
    assert (p.training_donors == 15).all() and p.donor.nunique() == 16
    assert (p.groupby(["depth", "model", "donor"]).size() == 12).all()
    equal(p[["p_ALL", "p_AML", "p_Control"]].sum(1), 1)
    equal(p.bits, np.log2(3 * p.p_true))
    cf = get("confusion").set_index(["depth", "model", "truth"])
    scores = get("metrics")
    for metric in ("correct", "bits"):
        vals = p.groupby(["depth", "model", "truth"])[metric].mean().groupby(level=[0, 1]).mean()
        equal(
            scores[scores.metric == metric].set_index(["depth", "model"]).loc[vals.index].estimate, vals
        )
    for k, v in cf.groupby(level=2):
        g = v.droplevel(2)
        equal(g.sum(1), {"Control": 7, "ALL": 6, "AML": 3}[k])
        equal(g[k] / g.sum(1), p[p.truth == k].groupby(["depth", "model"]).correct.mean().loc[g.index])
    perm = get("permutations")
    assert len(perm) == 1080 and perm.observed.sum() == 1
    test = get("permutation_tests")
    equal(test.q, false_discovery_control(test.raw_p))
    for r in test.itertuples():
        equal(r.observed_bits, perm.loc[perm.observed, r.model].item())
        equal(
            r.observed_bits,
            scores.query("depth==.03 and metric=='bits' and model==@r.model").estimate.item(),
        )
        equal(r.raw_p, (perm[r.model] >= r.observed_bits - 1e-8).mean())
    return p.model.nunique()


def check_profiles(read):
    # Recompute the paired center statistics from the individual 50-bp bins.
    pairs = read("centered_pairs").set_index(["sample", "molecule"])
    calls = read("centered_calls")
    centers = (
        calls[calls.bp.abs() < 500].groupby(["sample", "molecule", "anchor"])[["m", "h", "calls"]].sum()
    )
    assert centers.calls.min() >= 5 and len(centers) == 2 * len(pairs)
    rates = (100 * (centers.m + centers.h) / centers.calls).unstack()
    for anchor in ["TSS", "CTCF"]:
        equal(rates.loc[pairs.index, anchor], pairs[anchor + "_pct"])
    for sid, n, maximum in [("LocalStudy6f449086d666035d", 1785, 15), ("LocalStudya2d6a6a8276176f8", 235, 2)]:
        p = pairs.loc[sid]
        assert len(p) == n and p.TSS_pct.is_monotonic_increasing
        assert p.groupby("row").size().max() <= maximum and p.groupby("row").stratum.nunique().max() == 1
    profile = read("centered_profiles").set_index(["sample", "anchor", "stratum", "bp"]).sort_index()
    tot = calls.groupby(["sample", "anchor", "stratum", "bp"])[["m", "h", "calls"]].sum()
    equal(profile.modified_pct, 100 * (tot.m + tot.h) / tot.calls)
    cases = read("case_summary").set_index("sample")
    for sid, n, stability in [("LocalStudy6f449086d666035d", 10818, 40), ("LocalStudya2d6a6a8276176f8", 456, 10)]:
        assert cases.loc[sid, "snvs"] == n and cases.loc[sid, "somatic_confirmed"] == 0
        d = read("case_genomes").query("sample==@sid")
        assert d.window.nunique() == len(d) == 2887 and d.direct_snvs.sum() == n
        curves = read("case_curves").query("sample==@sid")
        assert len(curves) == 32 * 13 and (curves.groupby("retained_pct").replicate.nunique() == 32).all()
        assert (curves.loc[curves.retained_pct >= stability, "winner"] == curves.label.iloc[0]).all()
        masks = read("aif1_check").query("sample==@sid").set_index("region")
        assert masks.loc["AIF1", "probes"] == (4 if sid == "LocalStudy6f449086d666035d" else 0)
        equal(curves.query("retained_pct==100").score, masks.loc["AIF1", "full"])
        equal(masks.delta, 100 * (masks.full - masks.masked))
    flow = read("case_cytometry")
    assert len(flow) == 12000 and (flow.groupby("y_marker").source_event.nunique() == 6000).all()
    loci = read("marker_effects")
    links = read("marker_studies")
    assert links.first_author.nunique() == 6
    assert set(zip(links["sample"], links.gene)) == set(zip(loci["sample"], loci.gene))
    assert list(loci.groupby("model").probes.apply(lambda x: int((x > 0).sum()))) == [9, 4]
    assert (loci.loc[loci.probes == 0, "score_change"].isna()).all()
    panel = pd.read_table(FIG.parent / "Fig1/source_data/relative_cna_decisions.tsv")
    assert len(panel) == 27 * 172 and panel["sample"].nunique() == 27
    accepted = panel[panel.decision.isin(["gain", "loss"])]
    assert accepted.role.eq("tumor").all() and accepted.control_n.ge(5).all()
    assert (accepted.log2_relative.abs() >= accepted.threshold).all()
    assert accepted.quarters_supported.ge(3).all()
    assert (accepted[["even", "odd"]].abs() >= 0.15).all().all()
    counts = pd.read_table(FIG.parent / "Fig1/source_data/relative_cna_sensitivity.tsv")
    assert (
        counts[["panels_gain", "panels_loss", "panels_rejected", "panels_insufficient"]]
        .sum(axis=1)
        .eq(counts.panels_tested)
        .all()
    )
    hits = accepted.merge(
        counts, on=["sample", "region", "scale", "role", "decision"], validate="one_to_one"
    )
    assert len(hits) == len(accepted) == 519
    stable = np.where(hits.decision.eq("gain"), hits.panels_gain, hits.panels_loss) == 7
    assert stable.sum() == 505
    assert hits.loc[(hits["sample"] == "LocalStudya2d6a6a8276176f8") & (hits.region == "22q"), "panels_loss"].item() == 4
    assert hits.loc[(hits["sample"] == "LocalStudy6f449086d666035d") & (hits.chrom == 3), "panels_loss"].eq(7).all()
    case = accepted[accepted["sample"] == "LocalStudya2d6a6a8276176f8"].set_index("region")
    assert case.loc[["9p", "9q", "18p", "18q"], "decision"].eq("gain").all()
    assert case.loc[["10p", "22q"], "decision"].eq("loss").all()
    interval = accepted[(accepted["sample"] == "LocalStudy6f449086d666035d") & (accepted.chrom == 3)]
    assert interval.decision.eq("loss").all() and sorted(interval.start) == [
        100000001,
        120000001,
        140000001,
        160000001,
    ]
    sequenced = pd.read_table(FIG.parent / "Fig1/source_data/selected_coverage.tsv").set_index("sample")
    equal(cases.depth, sequenced.loc[cases.index, "mean_depth_x"])
    fields = read("microscopy_fields")
    assert fields.series.nunique() == len(fields) == 3
    for r in fields.itertuples():
        meta = read("microscopy")
        selected = meta[(meta.series == r.series) & (meta.field == r.field)]
        assert (
            len(selected) == 3 and (selected.sha256 == r.sha256).all() and (selected.planes == 20).all()
        )
        assert r.green in ("ZEB1", "ZEB2") and r.red in ("IBA-1", "GFAP") and r.blue == "DAPI"
        assert r.left <= r.inset_left and r.inset_left + r.inset_size <= r.left + r.width
        assert r.top <= r.inset_top and r.inset_top + r.inset_size <= r.top + r.height


def main():
    loci = check_molecules()
    models = check_diagnoses()
    info = json.loads((FIG / "provenance/subpanels.json").read_text())
    assert info["source_sha256"] == sha(FIG / "Figure_6.pdf")
    assert "".join(x["panel"] for x in info["panels"]) == "ABCDEFGHIJK"
    assert len(list((FIG / "subpanels").glob("*.pdf"))) == 11
    words = subprocess.check_output(["pdftotext", FIG / "Figure_6.pdf", "-"], text=True)
    for word in (
        "LocalLocal2a9e7f04d339fba9",
        "CTCF",
        "ALL",
        "AML",
        "LocalStudy6f449086d666035d",
        "LocalStudya2d6a6a8276176f8",
        "HOXB",
        "CD13",
        "ZEB1",
        "IBA-1",
        "MFI",
        "DAPI",
        "GFAP",
        "3q",
        "22q",
        "10p",
        "Myxopapillary Ependymoma",
        "Ki-67",
        "Histology pending",
        "spanning reads",
        "Best alternative",
        "Copy number",
    ):
        assert word in words, word
    assert words.count("\f") == 1

    def read(name):
        return pd.read_table(FIG / "source_data" / (name + ".tsv"))

    check_profiles(read)
    chart = subprocess.check_output(["pdftotext", FIG / "subpanels/Figure_6_K.pdf", "-"], text=True)
    assert " ".join(chart.split()).count("MFI") == 3
    assert all(s not in words for s in ("Brightfield", "nuclei in full scan", "Above background", "Positive / total", "Median and quartiles"))
    assert "%" not in chart and "Signal / DAPI" not in chart
    svg = (FIG / "Figure_6.svg").read_text()
    assert svg.count('id="mfi-boxes-') == 6
    tree = ElementTree.fromstring(svg)
    nuclei = read("stain_nuclei").query("status=='included'")
    assert nuclei.groupby(["series","field","nucleus_id"]).size().eq(2).all()
    assert set(nuclei.marker)=={"ZEB1","ZEB2","IBA-1","GFAP"}
    equal(nuclei.marker_dapi_ratio,(nuclei.mean_marker-nuclei.background_marker)/(nuclei.mean_dapi-nuclei.background_dapi))
    assert (nuclei.above_background==(nuclei.mean_marker>nuclei.cutoff_p99)).all()
    pairs = read("stain_pairs")
    assert len(pairs) == 6
    assert 'id="mfi-saturated-' not in svg
    valid = nuclei[nuclei.marker_clipped_fraction == 0]
    assert len(nuclei) == 1322 and len(valid) == 1021
    for field in read("microscopy_fields").itertuples():
        block = valid[valid.series == field.series]
        for marker in [field.green, field.red]:
            df = block[block.marker == marker]
            score, = pairs[(pairs.series == field.series) & (pairs.marker == marker)].itertuples()
            assert score.stain_pair == field.stain_pair and score.nuclei == len(df)
            assert score.fields == df.field.nunique()
            values = df.mean_marker - df.background_marker
            equal([score.q05_mfi,score.q25_mfi,score.median_mfi,score.q75_mfi,score.q95_mfi],
                  values.quantile([.05,.25,.5,.75,.95]))
            assert f"{score.median_mfi/1000:.1f}" in chart.split()
            key = f"{field.green}-{field.red}-{marker}"
            for part, total in [("boxes",1),("caps",2),("whiskers",2),("medians",1)]:
                for idx in range(total):
                    assert f'id="mfi-{part}-{idx}-{key}"' in svg
            group = tree.find(f'.//*[@id="mfi-measured-{key}"]')
            assert len(group.findall(".//{*}use")) == len(values)
    assoc = read("stain_associations")
    assert len(assoc) == 4 and not assoc.duplicated(["series","field"]).any()
    assert assoc.nuclei.sum() == 417
    for (series, scan), block in nuclei.groupby(["series", "field"]):
        a = block[block.roi == "nucleus"].set_index("nucleus_id")
        b = block[block.roi == "perinuclear"].set_index("nucleus_id").loc[a.index]
        take = (a.marker_clipped_fraction == 0) & (b.marker_clipped_fraction == 0)
        row, = assoc[(assoc.series == series) & (assoc.field == scan)].itertuples()
        assert (row.nuclei,row.nuclear_marker,row.ring_marker) == (take.sum(),a.marker.iat[0],b.marker.iat[0])
        x = (a.mean_marker - a.background_marker).loc[take]
        y = (b.mean_marker - b.background_marker).loc[take]
        equal(row.spearman_rho, spearmanr(x,y).statistic)
        lo, hi = np.percentile(x, [25,75])
        low, high = y[x <= lo], y[x >= hi]
        assert (len(low),len(high)) == (row.low_n, row.high_n)
        equal([row.nuclear_q25,row.nuclear_q75,row.low_ring_median,row.high_ring_median,row.ring_median_difference],
              [lo,hi,low.median(),high.median(),high.median()-low.median()])
    fields = read("stain_summary")
    assert len(fields) == 8 and fields.nuclei.sum() == len(valid)
    for r in fields.itertuples():
        df = valid[(valid.marker == r.marker) & (valid.series == r.series) & (valid.field == r.field)]
        assert r.nuclei == len(df)
        equal(r.field_median_mfi, (df.mean_marker - df.background_marker).median())
    w = read("windows").query("offset==0")
    assert len(w) == 18949 + 12686 and (w.top == w.label).all()
    np.testing.assert_allclose(w.delta, 100 * (w.full - w.masked), atol=2e-9)
    ref = pd.read_table(FIG.parent / "Fig1/source_data/figure_methylome_rows.tsv")
    for t in read("cluster_masks").itertuples():
        r = ref[(ref.library_id == "ONT:" + t.sample) & (ref.model == t.model)].iloc[0]
        assert (
            t.label == r.top_class
            and t.full_probes == r.covered_probes
            and abs(t.full - r.top_score) < 1e-7
        )
    assert len(read("mask_sensitivity")) == 16
    x = read("tracks")
    x = x[x.pos.between(48602258, 48603257) & (x.chrom == 17)]
    m = read("hox_pairs")
    m = m[(m.CTCF == 48602758) & (m.support == 2)]
    states = []
    for sid, gene in [("LocalStudy6f449086d666035d", "HOXB6"), ("LocalStudya2d6a6a8276176f8", "HOXB5")]:
        mol = m[(m["sample"] == sid) & (m.gene == gene)].molecule.item()
        states.append(x[(x["sample"] == sid) & (x.molecule == mol)].set_index("pos").state)
    joint = pd.concat(states, axis=1).dropna()
    assert len(joint) == 25 and (joint > 1).sum().tolist() == [11, 0]
    z = read("flow_markers")
    assert len(z) == 24 and z["sample"].nunique() == 8
    np.testing.assert_allclose(100 * z.n_positive / z.n_total_singlets, z.positive_percent_parent)
    assert len(read("microscopy")) == 12
    assert len(read("paired_donors")) == 26
    files = sorted(
        [
            *(SHARED / "source_data").glob("tf_*.tsv"),
            *(FIG.parent / "analyses/regulatory_context/results").glob("*.tsv"),
            *(FIG / "scripts").glob("*.py"),
            *(FIG / "source_data").glob("*.tsv"),
            *(FIG / "source_data/dapi_masks").glob("*"),
            *(FIG / "references").glob("*"),
            FIG.parent / "Fig1/source_data/relative_cna_decisions.tsv",
            FIG.parent / "Fig1/source_data/relative_cna_sensitivity.tsv",
            FIG / "Figure_6.pdf",
            FIG / "Figure_6.png",
            FIG / "Figure_6_legend.txt",
        ]
    )
    report = dict(
        libraries=27,
        blood_donors=16,
        models=models,
        allele_tests=loci,
        status="passed",
        sha256={str(f.relative_to(FIG.parent)): sha(f) for f in files},
    )
    (FIG / "provenance/validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"Verified {models} matched-depth models, {loci} allele tests and both Figure 1C scores, 31,635 windows and 25 shared CpGs."
    )


if __name__ == "__main__":
    main()
