"""Recover the case-level evidence using the same frozen inputs as Figures 1, 2, 4 and 6."""

from pathlib import Path
import numpy as np
import pandas as pd
from case_models import CODES, GENES, Model, save, ROOT
from cytometry import RUN

F1 = ROOT / "Fig1/source_data"
F5 = ROOT / "Fig5/source_data"
BINS = (
    ROOT
    / "oncotracer_outputs/ONT_Fresh/results/02_bam_refinement/diagnostics/ONT_qdnaseq_50kb/03_consolidated/samurai_compatible_primary/bins_headered"
)
REPEATS = 32


def replay():
    # Sample observed CpG probes, preserving each call and the missing state of
    # every unobserved probe. The x-axis is information retained, never time.
    curves = []
    masks = []
    gene = GENES[GENES.gene == "AIF1"].iloc[0]
    for j, name in enumerate(CODES):
        a = Model(name)
        n = len(a.sites)
        rng = np.random.default_rng(713027 + j)
        fractions = np.array([1, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
        stops = np.rint(fractions * n / 100).astype(int)
        bias = a.base - a.weights.sum(axis=0, dtype="f8")
        for draw in range(REPEATS):
            order = rng.permutation(n)
            # Build disjoint increments to evaluate each nested subset once.
            sums = [
                a.weights[np.sort(order[l:r])].sum(axis=0, dtype="f8")
                for l, r in zip(np.r_[0, stops[:-1]], stops)
            ]
            scores, members = a.predict(bias + np.cumsum(sums, axis=0))
            np.testing.assert_allclose(scores[-1, a.target], a.score, atol=1e-8)
            for pct, k, s, member in zip(fractions, stops, scores, members):
                alt = s.copy()
                alt[a.target] = -np.inf
                curves.append(
                    dict(
                        sample=a.sample,
                        model=name,
                        replicate=draw,
                        probes=k,
                        total_probes=n,
                        retained_pct=pct,
                        label=a.classes[a.target],
                        score=s[a.target],
                        alternative=a.classes[alt.argmax()],
                        alternative_score=alt.max(),
                        winner=a.classes[s.argmax()],
                        member=member,
                    )
                )
        # Disambiguate a gene name in the previous 100-kb label. Mask the gene
        # and the remainder independently. Changes in class scores need not add.
        st = a.sites
        window = st.index[(st.chrom == gene.chrom) & st.pos.between(31600000, 31699999)]
        body = st.index[(st.chrom == gene.chrom) & st.pos.between(gene.start, gene.end - 1)]
        assert body.isin(window).all()
        z = a.mask([window, body, window.difference(body)])
        z["region"] = ["chr6:31600000-31700000", "AIF1", "Window excluding AIF1"]
        z["gene_start"] = gene.start
        z["gene_end"] = gene.end
        masks.append(z)
        print(name, n, "probes", flush=True)
    save(pd.DataFrame(curves), "case_curves")
    save(pd.concat(masks, ignore_index=True), "aif1_check")


def genomes():
    windows = pd.read_table(F1 / "genome_windows.tsv")
    display = np.load(F1 / "figure_display_profiles.npz")
    calls = pd.read_table(ROOT / "Fig5/work/regulatory/direct.tsv", usecols=["sample", "chrom", "pos"])
    qc = pd.read_table(F5 / "tf_coverage.tsv").set_index("sample")
    audit = pd.read_table(ROOT / "Fig2/source_data/sample_variant_audit.tsv").set_index("sample")
    events = pd.read_table(F1 / "accepted_cna_events.tsv")
    coverage = pd.read_table(F1 / "selected_coverage.tsv").set_index("library_id")
    tracks = []
    cases = []
    for s in CODES.values():
        snvs = calls[calls["sample"] == s].copy()
        raw = pd.read_table(BINS / (s + "_bam_boundary_refined_bins.bed"))
        raw["chrom"] = raw.chrom.str.removeprefix("chr").astype(int)
        assert set(raw["sample"]) == {s}
        # Display a single point per 1-Mb bin, aligned with the segmented
        # profile already used in Figure 1. No new segment thresholds.
        raw["start_0based"] = ((raw.start + raw.end) // 2 // 1000000) * 1000000
        snvs["start_0based"] = snvs.pos // 1000000 * 1000000
        keys = ["chrom", "start_0based"]
        d = windows.copy()
        d["sample"] = s
        d["segment"] = display["log2"][display["library_id"] == "ONT:" + s][0]
        raw = raw.groupby(keys).input_log2.agg(raw_log2="median", n_bins="size")
        d = d.merge(raw, on=keys, how="left").merge(
            snvs.groupby(keys).size().rename("direct_snvs"), on=keys, how="left"
        )
        d["direct_snvs"] = d.direct_snvs.fillna(0).astype(int)
        total = d.direct_snvs.sum()
        assert total == len(snvs) == qc.loc[s, "snvs"]
        tracks.append(d)
        r = qc.loc[s]
        t = audit.loc[s]
        accepted = events[events["sample"] == s]
        cases.append(
            dict(
                sample=s,
                # Align case headings with the full sequencing depth in Figure 1.
                depth=coverage.loc["ONT:" + s, "mean_depth_x"],
                modification_depth=r.mean_depth_x,
                snvs=total,
                core_snvs=r.core,
                near_snvs=r.near,
                somatic_confirmed=t.confirmed_somatic_variants,
                coding_candidates=t.coding_snv_candidates,
                accepted_cnvs=len(accepted),
                accepted_mb=accepted.size_mb.sum(),
                calls=r.genome_n,
                pct_m=100 * r.genome_m / r.genome_n,
                pct_h=100 * r.genome_h / r.genome_n,
            )
        )
        print(s, raw.raw_log2.describe().round(3).to_dict(), d.segment.count(), flush=True)
    save(pd.concat(tracks, ignore_index=True), "case_genomes")
    save(pd.DataFrame(cases), "case_summary")


def flow():
    parts = []
    for other in ["CD34", "CD11b"]:
        # Plot the archived display subset. Gate percentages always use
        # the complete acquisition in flow_quadrants, including off-scale cells.
        file = RUN / "results/plots" / ("quadrants_CD13_" + other + "_Total_page2") / "A).csv"
        data = pd.read_csv(file, low_memory=False)
        v = data.query("record_type=='quadrant_view'").iloc[0]
        assert v["sample"] == CODES["MARLIN"] and v.n_total_singlets == 43528
        b = data.loc[
            data.record_type == "quadrant_plotted_event", ["x_asinh", "y_asinh", "source_event"]
        ].copy()
        assert len(b) == b.source_event.nunique() == 6000 and b.notna().all().all()
        b["source_event"] = b.source_event.astype(int)
        parts.append(
            b.assign(sample=v["sample"], x_marker="CD13", y_marker=other, singlets=int(v.n_total_singlets))
        )
    save(pd.concat(parts, ignore_index=True), "case_cytometry")


if __name__ == "__main__":
    genomes()
    flow()
    replay()
