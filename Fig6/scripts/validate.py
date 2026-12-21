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


def verify_culture(read):
    """Reproduce every Figure F denominator and check both saturation exclusions."""
    import re
    from marrow_tiles import SERIES
    from marrow_plot import choose_fields
    fields=read("marrow_fields")
    cells=read("marrow_objects")
    counts=read("marrow_signals")
    assert fields.groupby("series").size().eq(16).all() and len(fields)==64
    assert set(fields.series)==set(SERIES)
    assert (fields.planes==np.where(fields.series.eq("MYC-ZEB2"),19,20)).all()
    assert fields.objects.sum()*2==len(cells)
    assert len(counts)==8 and counts["sample"].eq("LocalStudy6f449086d666035d").all()
    assert not cells.duplicated(["series","field","nucleus_id","marker"]).any()
    chosen = choose_fields(cells, fields)
    crops = read("marrow_crops")
    pd.testing.assert_frame_equal(crops[chosen.columns], chosen, check_dtype=False)
    assert crops.both_eligible.all()
    assert crops.green.tolist() == ["Ki-67", "CD20", "ZEB1", "MYC"]
    assert crops.red.tolist() == ["CD3", "ZEB2", "Actin", "ZEB2"]
    for series, (_, green, red) in SERIES.items():
        tiles = fields.loc[fields.series == series]
        assert tiles.green.eq(green).all() and tiles.red.eq(red).all()
        for table in (cells, counts):
            scan = table.loc[table.series == series]
            assert set(zip(scan.marker,scan.detector)) == {(green,"green"),(red,"red")}
    example = crops[crops.display_marker.eq("ZEB1")].iloc[0]
    pair = cells[(cells.series==example.series)&(cells.field==example.field)&
                 (cells.nucleus_id==example.nucleus_id)]
    assert set(pair.marker)=={"ZEB1","Actin"} and pair.status.eq("included").all()
    assert pair.above_p99.all() and not (pair.dapi_clipped | pair.marker_clipped).any()
    for name in ["blue","green","red"]:
        ranges = crops[name + "_display_max"]
        assert ranges.between(1, 65535).all() and ranges.groupby(crops[name]).nunique().eq(1).all()
    ok=cells[cells.status.eq("included")]
    assert not (ok.dapi_clipped|ok.marker_clipped).any()
    assert (ok.mean_dapi>ok.dapi_cutoff).all() and ok.area_um2.between(20,400).all()
    assert (ok.background_windows>1000).all()
    assert (ok.roi.eq("perinuclear")==ok.marker.isin(["CD20","CD3","Actin"])).all()
    np.testing.assert_allclose(ok.mean_marker-ok.background_marker,ok.corrected_mfi,atol=1e-6)
    chart=subprocess.check_output(["pdftotext","-layout",FIG/"subpanels/Figure_6_F.pdf","-"],text=True)
    assert "pending" not in chart.lower()
    assert all(x in chart for x in ["DAPI","Green","Red","Merge","MYC","Ki-67","CD20","CD3","ZEB1","ZEB2","High","Low"])
    gate=read("marrow_cd20_fit")
    full=gate.iloc[0]
    assert full.omitted_tile==0 and full.bic_two<min(full.bic_one,full.bic_three)
    assert full.mean_dim<full.threshold_mfi<full.mean_bright and full.membership_min==.95
    cd20=ok[ok.marker.eq("CD20")]
    assert len(cd20)==full.fit_n==gate.held_out_n.sum()
    assert set(gate.omitted_tile)=={0,*cd20.field}
    for r in gate.itertuples():
        mask=cd20.field.eq(r.omitted_tile)
        high=cd20.above_p99 & cd20.corrected_mfi.ge(r.threshold_mfi)
        assert r.n_bright==high.sum() and r.held_out_bright==high[mask].sum()
        if mask.any():
            assert r.held_out_matches==(high[mask]==cd20.image_positive[mask]).sum()
    crop=read("marrow_crops").query("display_marker=='CD20'").iloc[0]
    assert cd20.loc[cd20.field.eq(crop.field)&cd20.nucleus_id.eq(crop.nucleus_id),"image_positive"].item()
    for r in counts.itertuples():
        v=ok[(ok.series==r.series)&(ok.marker==r.marker)]
        assert len(v)==r.n and r.above_count==(v.mean_marker>v.cutoff_p99).sum()
        for tag,pct in [("p975",r.pct_p975),("p99",r.pct_above),("p995",r.pct_p995)]:
            assert np.isclose(100*(v.mean_marker>v["cutoff_"+tag]).mean(),pct)
        assert r.pct_p975>=r.pct_above>=r.pct_p995
        np.testing.assert_allclose(v.corrected_mfi.quantile([.05,.25,.5,.75,.95]),
                                   [r.q05_mfi,r.q25_mfi,r.median_mfi,r.q75_mfi,r.q95_mfi])
        expected=v.above_p99.copy()
        if r.marker=="CD20":
            expected &= v.bright_probability.ge(full.membership_min)&v.corrected_mfi.ge(full.threshold_mfi)
        assert (v.image_positive==expected).all() and expected.sum()==r.positive_count
        assert np.isclose(r.positive_pct,100*expected.mean())
    assert all(term not in chart for term in ("H&E", "erythroid-like", "ResNet", "n/N"))
    # Check the fitted thresholds with direct residual sums instead of cumulative sums.
    def cutoff(x):
        distinct = np.unique(x)
        splits = (distinct[1:] + distinct[:-1]) / 2
        def error(c):
            return sum(((group-group.mean())**2).sum() for group in (x[x<c], x[x>=c]))
        return min(splits, key=error)

    groups, checks = read("marrow_intensity"), read("marrow_intensity_checks")
    target = ok[ok.marker.ne("Actin") & (ok.marker.ne("ZEB2") | ok.series.eq("CD20-ZEB2"))]
    assert len(groups)==6 and groups.marker.is_unique and groups.n.sum()==len(target)
    zeb2 = groups.loc[groups.marker.eq("ZEB2")].iloc[0]
    assert zeb2.series == "CD20-ZEB2"
    assert not re.search(r"ZEB2\s*\((?:CD20|MYC)\)", chart)
    assert re.search(rf"\bZEB2\s+{zeb2.n}\b", chart)
    ki = crops.loc[crops.display_marker.eq("Ki-67")].iloc[0]
    shown = ok.loc[ok.marker.eq("Ki-67") & ok.field.eq(ki.field) &
                   ok.nucleus_id.eq(ki.nucleus_id), "corrected_mfi"].item()
    assert shown >= groups.loc[groups.marker.eq("Ki-67"), "threshold_mfi"].item()
    assert groups.median_mfi.is_monotonic_increasing
    # Read the visual order back from the high/low labels in the rendered PDF.
    assert [chart.index(f"{p:.1f}%") for p in groups.high_pct] == sorted(
        chart.index(f"{p:.1f}%") for p in groups.high_pct)
    assert set(zip(groups.series,groups.marker))==set(zip(target.series,target.marker))
    assert len(checks)==groups.tiles.sum()
    for r in groups.itertuples():
        data = target[(target.series==r.series)&(target.marker==r.marker)]
        x = data.corrected_mfi.to_numpy()
        assert np.isclose(np.median(x),r.median_mfi)
        assert len(x)==r.n and np.isclose(r.threshold_mfi,cutoff(x))
        high = x>=r.threshold_mfi
        assert high.sum()==r.high_n and (~high).sum()==r.low_n
        if r.marker=="CD20":
            assert np.array_equal(high,data.image_positive)
        for pct, mask in [(r.high_pct, high), (r.low_pct, ~high)]:
            assert np.isclose(pct,100*mask.mean()) and f"{pct:.1f}%" in chart
        refits = checks[(checks.series==r.series)&(checks.marker==r.marker)]
        assert set(refits.omitted_tile)==set(data.field)
        assert refits.held_out_n.sum()==r.n and refits.held_out_agree_n.sum()==r.held_out_agree_n
        assert (refits.high_all_n.min(),refits.high_all_n.max())==(r.refit_high_min_n,r.refit_high_max_n)
        for t in refits.itertuples():
            held = data.field.eq(t.omitted_tile).to_numpy()
            cut = cutoff(x[~held])
            assert np.isclose(t.threshold_mfi,cut) and (x>=cut).sum()==t.high_all_n
            assert held.sum()==t.held_out_n and (x[held]>=cut).sum()==t.held_out_high_n
            assert ((x[held]>=cut)==high[held]).sum()==t.held_out_agree_n
    artwork = (FIG/"Figure_6.svg").read_text()
    assert artwork.count('id="marrow-box-')==6
    assert artwork.count('id="microscopy-scale-marrow-')==16
    assert len(re.findall(r"5\s*[µμ]m",chart))==16


def main():
    loci = check_molecules()
    models = check_diagnoses()
    info = json.loads((FIG / "provenance/subpanels.json").read_text())
    assert info["source_sha256"] == sha(FIG / "Figure_6.pdf")
    assert "".join(x["panel"] for x in info["panels"]) == "ABCDEFGHIJK"
    assert len(list((FIG / "subpanels").glob("*.pdf"))) == 11
    words = subprocess.check_output(["pdftotext", FIG / "Figure_6.pdf", "-"], text=True)
    for word in (
        "43,528 singlets",
        "CTCF",
        "Acute Myeloid Leukemia",
        "CD11b",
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
        "Sturgeon predicts myxopapillary ependymoma",
        "90% intervals",
        "235 reads",
        "Ki-67",
        "CD20",
        "MYC",
        "Corrected MFI",
        "Merge",
        "spanning reads",
        "Best alternative",
        "Copy number",
    ):
        assert word in words, word
    assert words.count("\f") == 1
    assert "Positive singlets" not in words and "LocalLocal2a9e7f04d339fba9" not in words
    assert "Top in" not in words and "at 10% of probes" not in words
    assert words.count("Probes retained (%)")==2

    def read(name):
        return pd.read_table(FIG / "source_data" / (name + ".tsv"))

    check_profiles(read)
    verify_culture(read)
    ci=read("case_lineage_intervals")
    assert len(ci)==4 and ci.draws.eq(100).all() and ci.reads.eq(3261).all()
    assert (ci.lower90<=ci.fraction).all() and (ci.fraction<=ci.upper90).all()
    equal(ci.fraction.sum(), 1.0)
    focused=read("centered_pairs").query("sample=='LocalStudya2d6a6a8276176f8'")
    assert focused.molecule.nunique()==len(focused)==235
    assert f"{focused.distance.median()/1000:.2f} kb" in words
    assert all(f"{pct:.1f}%" in words for pct in focused.groupby("stratum").CTCF_pct.mean())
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
            *(p for p in (FIG / "source_data/dapi_masks").rglob("*") if p.is_file()),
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
