"""Verify the numbers in Supplementary Figure 6 independently of the drawing routines."""

import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from scipy.stats import binomtest

FIG = Path(__file__).resolve().parents[1]
OUT = FIG / "source_data"


def data(stem):
    return pd.read_table(OUT / (stem + ".tsv"))


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=2e-6)


def verify_depth():
    clinical = data("clinical_depth")
    sim = data("mixture_depth")
    scores = data("mixture_scores").set_index(["sample", "depth"])
    truth = data("mixture_truth").set_index("replicate")
    assert truth.shape == (48, 17) and (truth >= 0.05).any().sum() == 5
    assert scores.groupby("depth").size().tolist() == [16, 16, 16, 13, 9, 4, 2, 1, 1]
    assert clinical.groupby(["sample", "depth"]).size().eq(12).all()
    assert sim.groupby(["sample", "depth"]).size().eq(48).all()
    assert len(clinical) == 12 * len(scores) and len(sim) == 48 * len(scores)
    columns = ["estimate_" + name for name in truth]
    ref = pd.read_table(FIG.parent / "Fig4/source_data/blood_model_update/patient_projections.tsv")
    full = ref.pivot(index="sample", columns="cell_type", values="consensus_fraction")[truth.columns]
    for table in (clinical, sim):
        assert not table.duplicated(["sample", "depth", "replicate"]).any()
        close(table[columns].sum(axis=1), 1)
        assert (
            table.sort_values("depth").groupby(["sample", "replicate"]).calls.diff().dropna() >= 0
        ).all()
    for sample, group in clinical.groupby("sample"):
        vals = group[columns].to_numpy()
        target = full.loc[sample].to_numpy()
        close(50 * np.abs(vals - target).sum(1), group.TV_pp)
        close([np.corrcoef(v, target)[0, 1] for v in vals], group.correlation)
    for key, frame in sim.groupby(["sample", "depth"]):
        p = frame[columns].to_numpy()
        y = truth.loc[frame.replicate].to_numpy()
        pos = y >= 0.05
        det = p >= 0.05
        hit = (pos & det).sum(0)
        s = scores.loc[key]
        close(50 * np.abs(p - y).sum(1), frame.TV_pp)
        close(frame.TV_pp.mean(), s.mean_TV_pp)
        close(hit.sum() / det.sum(), s.precision)
        close(hit.sum() / pos.sum(), s.recall)
        active = pos.any(0)
        close(np.mean(2 * hit[active] / (pos.sum(0) + det.sum(0))[active]), s.macro_f1)


def verify_marks():
    neurons = data("sorted_two_marks")
    assert neurons.donor.nunique() == 7 and len(neurons) == 7 * 5 * 40 * 3
    assert neurons.groupby(["donor", "true_glu", "replicate"]).feature_set.nunique().eq(3).all()
    close(neurons.error_pp, 100 * (neurons.estimated_glu - neurons.true_glu).abs())
    donors = neurons.groupby(["donor", "feature_set"]).error_pp.mean().unstack()
    contrasts = data("sorted_contrasts").set_index("comparator")
    for comp in ["5mC", "Separate"]:
        v = donors[comp] - donors.Pooled
        close(v.mean(), contrasts.loc[comp, "difference_pp"])
        close(binomtest((v > 0).sum(), (v != 0).sum()).pvalue, contrasts.loc[comp, "raw_p"])
    d = data("chromosome_marks")
    assert len(d) == 27 * 22 and not d.duplicated(["sample", "chrom"]).any()
    for field in ("bp", "n", "m", "h", "u"):
        close(d[field], d["first_" + field] + d["second_" + field])
    assert (d.covered == ((d.first_n >= 100) & (d.second_n >= 100))).all() and d.covered.sum() == 585
    close(d.n, d.m + d.h + d.u)
    assert d.loc[d["sample"].eq("LocalStudya2d6a6a8276176f8"), "group"].eq("CNS").all()
    ref = data("blast_reference").query("status=='retained'")
    assert len(ref) == 9404 and not ref.duplicated(["chrom", "start"]).any()
    counts = data("cpg_marker_counts")
    assert not counts.duplicated(["sample", "chrom", "start"]).any()
    linked = counts.merge(ref, on=["chrom", "start"], validate="many_to_one")
    assert len(linked) == len(counts)
    observed = (linked.m + linked.h) / (linked.m + linked.h + linked.u)
    change = (100 * (observed - linked.normal_beta)).groupby(linked["sample"]).mean()
    chart = data("all_signature").set_index("sample")
    assert len(change) == 16 and "LocalStudy3298ea3d4d3e2f97" in change and chart.loc["LocalLocal2a9e7f04d339fba9", "group"] == "AML"
    close(chart.loc[change.index, "difference_pp"], change)
    paired = observed.where(linked.normal_beta.notna()).groupby(linked["sample"]).mean()
    close(100 * paired.loc[chart.index], chart.difference_pp + 100 * chart.normal_beta)
    close(chart.sites, linked.groupby("sample").size().loc[chart.index])


def verify_scores():
    x = data("layer_inputs")
    calls = data("layer_predictions")
    scores = data("layer_metrics")
    assert len(x) == 16 * 3 * 12 and not x.duplicated(["sample", "depth", "replicate"]).any()
    assert (x.depth - x.actual).abs().max() < 0.0002
    assert x[x.depth == 0.03].candidates.min() >= 20
    close(x.filter(like="EB50_").sum(axis=1), 1)
    assert calls.groupby(["model", "depth", "donor"]).size().eq(12).all()
    assert calls.training_donors.eq(15).all() and calls.donor.nunique() == 16
    assert calls[calls.donor.eq("LocalLocal2a9e7f04d339fba9")].truth.eq("AML").all()
    assert calls[calls.donor.eq("LocalStudy3298ea3d4d3e2f97")].truth.eq("ALL").all()
    probs = calls[["p_ALL", "p_AML", "p_Control"]].to_numpy()
    close(probs.sum(1), 1)
    mask = calls.truth.to_numpy()[:, None] == np.array(["ALL", "AML", "Control"])
    close(probs[mask], calls.p_true)
    close(np.log2(3 * calls.p_true), calls.bits)
    best = np.isclose(probs, probs.max(1)[:, None], rtol=0, atol=1e-12)
    close(best[mask] / best.sum(1), calls.correct)
    for (d, key), g in scores.groupby(["depth", "metric"]):
        v = calls[calls.depth.eq(d)].groupby(["model", "truth"])[key].mean().groupby(level=0).mean()
        v["Increment"] = v.Combined - v.Genomic
        v["With EB50"] = v["All layers"] - v.Genomic
        v["EB50 increment"] = v["All layers"] - v.Combined
        assert len(v) == len(g) == 10
        close(v.loc[g.model], g.estimate)
        assert ((g.lower <= g.estimate) & (g.estimate <= g.upper)).all()

    perm = data("specimen_permutations")
    assert len(perm) == 1080 and perm.observed.sum() == 1
    for test in data("specimen_tests").itertuples():
        obs = perm.loc[perm.observed, test.model].item()
        close(
            obs,
            scores[
                (scores.depth == 0.03) & (scores.model == test.model) & (scores.metric == "bits")
            ].estimate.item(),
        )
        close(test.raw_p, (perm[test.model] >= obs - 1e-9).mean())


def main():
    verify_depth()
    verify_marks()
    verify_scores()
    stamp = json.loads((FIG / "provenance/subpanels.json").read_text())
    assert stamp["source_sha256"] == sha(FIG / "Supplementary_Figure_6.pdf")
    assert [x["panel"] for x in stamp["panels"]] == list("ABCDEFGH")
    assert {p.stem for p in (FIG / "subpanels").glob("*.pdf")} == {
        "Supplementary_Figure_6_" + s for s in "ABCDEFGH"
    }
    text = subprocess.check_output(
        ["pdftotext", "-layout", FIG / "Supplementary_Figure_6.pdf", "-"], text=True
    )
    assert text.count("\f") == 1
    assert all(
        k in text
        for k in (
            "Known mixtures", "GSE184269", "Clinical subsamples",
            "Split-sample agreement",
            "5mC",
            "5hmC",
            "GSE339321",
            "GSE280090",
            "GSE237874",
            "This Study",
            "Public EPI2ME",
            "Patients (9) + controls (7)",
            "EB50",
        )
    )
    # PDF extraction fragments the rotated donor labels. Check all labels
    # and their matching point IDs in the vector output.
    svg = (FIG / "Supplementary_Figure_6.svg").read_text()
    for sid in data("all_signature")["sample"]:
        assert f'id="marker-{sid}"' in svg and f">{sid}</text>" in svg
    source=FIG.parent/"Fig6/source_data"
    marker=pd.read_table(source/"flow_markers.tsv")
    primary=marker[marker.origin.isin(["AML","ALL"]) & marker["sample"].isin(["LocalLocal2a9e7f04d339fba9","LocalStudy6f449086d666035d","LocalStudy581b0c2270ee518b","LocalStudy3298ea3d4d3e2f97","LocalStudya5b177f093cfd0fa"])]
    scan=pd.read_table(source/"flow_sensitivity.tsv")
    scan=scan[scan["sample"].isin(primary["sample"])]
    assert len(primary)==15 and len(scan)==60 and set(scan.max_negative_positive_percent)=={.05,.1,1.,5.}
    assert not scan.duplicated(["sample","marker","max_negative_positive_percent"]).any()
    np.testing.assert_allclose(scan.positive_percent_parent,100*scan.n_positive/scan.n_parent)
    plot = subprocess.check_output(["pdftotext","-layout", FIG/"subpanels/Supplementary_Figure_6_H.pdf","-"],text=True)
    assert all(word in plot for word in ("LocalLocal2a9e7f04d339fba9", "ALL", "AML", "Positive singlets", "LocalStudy6f449086d666035d"))
    for row in primary.itertuples():
        ref=scan[(scan["sample"]==row.sample)&(scan.marker==row.marker)].sort_values("max_negative_positive_percent")
        assert ref.n_parent.eq(row.n_total_singlets).all() and ref.n_positive.is_monotonic_increasing
        assert ref.n_positive.iloc[0]==row.n_positive and f"{row.positive_percent_parent:.2f}" in plot
        assert f'id="flow-{row.sample}-{row.marker}"' in svg
    words = text + (FIG / "Supplementary_Figure_6_legend.txt").read_text()
    assert not any(k in words for k in ("4mC", "6mA", "four marks"))
    files = sorted(
        [
            *OUT.glob("*.tsv"),
            source/"flow_markers.tsv",source/"flow_sensitivity.tsv",
            *(FIG / "scripts").glob("*.py"),
            FIG.parent / "Fig5/scripts/cpg_reads.cpp",
            FIG.parent / "Fig5/scripts/tf_positions.cpp",
            *(FIG / "raw_data/regulatory").glob("*"),
            FIG.parent / "Fig5/modification_benchmark.json",
            FIG / "Supplementary_Figure_6.pdf",
            FIG / "Supplementary_Figure_6.png",
            FIG / "Supplementary_Figure_6_legend.txt",
        ]
    )
    result = dict(
        status="passed",
        libraries=27,
        blood_donors=16,
        paired_neuronal_donors=7,
        panels=list("ABCDEFGH"),
        external_sha256={
            name: sha(FIG.parent / "analyses/external_methylomes/results" / f"{name}.tsv")
            for name in ("markers", "split")
        },
        sha256={str(p.relative_to(FIG.parent)): sha(p) for p in files},
    )
    (FIG / "provenance/validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "Verified all 78 library-depth combinations, 7 paired donors, 27 profiles, 16 signature scores and held-out diagnostic estimates."
    )


if __name__ == "__main__":
    main()
