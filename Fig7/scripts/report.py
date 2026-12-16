"""Cross-check the plotted values and package the numerical evidence in one workbook."""

from pathlib import Path
import hashlib
import json
import tempfile
import zipfile
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from scipy.stats import false_discovery_control, spearmanr

from output_paths import BASE, EXPANDED

OUT = BASE / "source_data"


def read(name):
    return pd.read_table(OUT / (name + ".tsv"), dtype={"haplotype": str, "hydroxy": str})


def check():
    # Screen statistics use all tested windows, including invariant CpGs.
    design = read("workflow_design").iloc[0]
    predicted = read("workflow_predictions")
    assert predicted["sample"].nunique() == design.patients == 27
    for key, n in [
        ("EB50", design.blood),
        ("Tian", design.tian_eligible),
        ("Zhou", design.zhou_eligible),
    ]:
        d = predicted[(predicted.model == key) & predicted.assessable]
        assert d["sample"].nunique() == n
        np.testing.assert_allclose(d.groupby("sample").fraction.sum(), 1, atol=1e-6)
        if key == "EB50":
            np.testing.assert_allclose(
                (d.encoder_fraction + d.bayesian_fraction) / 2, d.fraction, atol=1.0e-8
            )
    assert predicted.loc[~predicted.assessable, "fraction"].isna().all()
    x = read("window_tests")
    b = read("annotated_blocks")
    selected = b[~b.segmental_duplication]
    screen = read("block_screen")
    np.testing.assert_allclose(false_discovery_control(x.max_pair_p), x.q, atol=1e-9)
    assert (len(x), x.min_signed_r2.notna().sum(), x.selected.sum(), len(b), len(selected)) == tuple(
        screen.n
    )
    assert tuple(screen.n) == (8374, 2364, 14, 9, 6) and (x.q >= 0.05).all()
    core = read("read_linkage").query("i>=6 and j<11")
    np.testing.assert_allclose(core.groupby("block").signed_r2.min(), selected.min_signed_r2)
    assert core.groupby("block").size().eq(10).all()
    patterns = read("block_read_patterns").query('study=="This Study"').set_index(["block", "unit"])
    for key, z in read("block_reads").query("core").groupby(["block", "donor"]):
        s = z.sort_values("col").state
        assert len(s) == 5 and s.min() >= 0
        assert patterns.loc[key].haplotype == "".join((s > 0).astype(int).astype(str))
        assert patterns.loc[key].hydroxy == "".join((s == 2).astype(int).astype(str))

    libs = read("same_read_summary").set_index("sample")
    assert len(libs) == 31 and len(libs[libs.study == "This Study"]) == 27
    counts = (
        read("pattern_counts")
        .pivot(index="sample", columns="haplotype", values="count")
        .loc[libs.index]
    )
    assert counts.shape == (31, 32)
    assert counts.sum(axis=1).equals(libs.covered)
    assert (counts["00000"] == libs.unmodified).all() and (counts["11111"] == libs.fully_modified).all()
    assert (libs.mixed + libs.unmodified + libs.fully_modified == libs.covered).all()

    tests = read("switch_tests")
    np.testing.assert_allclose(false_discovery_control(tests.p), tests.q, atol=1.0e-8)
    sig = tests[tests.q < 0.05]
    assert len(tests) == 149 and len(sig) == 123 and sig["median"].lt(0).all()
    assert tests.external.eq(4).all() and np.isfinite(tests.external_median).all()
    sensitivity = read("switch_sensitivity")
    assert set(sensitivity.query("min_windows==10000 and q<0.05").factor) == set(sig.factor)
    print(
        "Clinical vs. external switch difference, Spearman rho",
        round(spearmanr(tests["median"], tests.external_median).statistic, 4),
    )
    assert read("reference_cells").shape[0] == 2511 and len(read("supercells")) == 126
    tab = read("supercell_confusion")
    for name, g in tab.groupby("method"):
        y = g.pivot(index="actual", columns="prediction", values="count").to_numpy()
        m = read("supercell_metrics").set_index("method").loc[name]
        assert y.sum() == m.cells == 627 and np.trace(y) == m.correct
        np.testing.assert_allclose(np.mean(2 * y.diagonal() / (y.sum(0) + y.sum(1))), m.macro_f1)
    ih = read("plotted_reference").set_index("factor")
    j = read("plotted_switches")
    assert list(ih.index) == list(j.factor.unique()) and ih.shape == (36, 50)
    assert list(ih.columns) == list(read("state_labels").subtype)
    assert read("plotted_supercells").shape == (16, 127)
    assert read("coverage_test").shape[0] == 12
    print(
        "Checked candidate cores, four public specimens, stacked bars, paired tests, cell splits and atlas labels"
    )


def tables():
    yield "A Study design", read("workflow_design").T.rename_axis("measurement").reset_index().set_axis(
        ["measurement", "value"], axis=1
    ), "Numbers in the training and application diagrams. The two CNS fits were assessed separately."
    yield "A Input grids", read(
        "workflow_inputs"
    ), "Reference methylation fractions and observed sites at the same 20 regions. Orange means at least one observed site."
    yield "A Cell fractions", read(
        "workflow_predictions"
    ), "One stacked bar per clinical library. EB50 is the mean of the two blood estimates. Empty fractions indicate insufficient CNS coverage."

    b = read("annotated_blocks").merge(
        read("core_sensitivity"), how="left", on=["block", "nearest_TSS"]
    )
    yield "B-D Candidates", b, "Coordinates are GRCh38, zero-based and half-open. Redraws use the same donors. A 100% retention rate can reflect only one read per donor."
    yield "B-C Calls", read(
        "block_reads"
    ), "One read per donor. States −1, 0, 1 and 2 mean unavailable, canonical C, 5mC and 5hmC. Columns 6–10 mark the core."
    yield "B-C Linkage", read(
        "read_linkage"
    ), "Pairs of equally spaced CpG indices. Blank correlations have fewer than four donors or invariant states."
    yield "D Cores", read(
        "block_read_patterns"
    ), "Five bits in genomic order. The first field records either modification, the second records 5hmC. Empty means no complete read."
    yield "D Screen", read(
        "window_tests"
    ), "All windows with at least eight donors. The largest Fisher P among ten pairs was adjusted across all windows. Invariant windows have P = 1."
    lib = read("same_read_summary").merge(
        read("library_checks")[["sample", "donor", "mean_depth_x", "genome_n", "all_calls_pct"]],
        on="sample",
        how="left",
    )
    yield "E Libraries", lib, "Mean modified CpGs, mixed-read frequency, weighted methylation haplotype load (0–1) and the all-call QC comparison."
    yield "E Patterns", read("pattern_counts").pivot(
        index=["study", "sample", "cohort"], columns="haplotype", values="count"
    ).reset_index(), "Counts of the 32 five-site patterns by library. 1 denotes either modification."
    yield "F Pairs", read(
        "matched_switches"
    ), "Pairs are sums of stratum minima. At least 30 are required in a library. Average eligible libraries per donor before testing."
    q = read("switch_sensitivity").query("min_windows>0").drop(columns="min_windows")
    full = read("switch_tests").merge(q, on="factor", suffixes=("", "_10k"))
    yield "G Factors", full, "Median and quartiles of the within-donor difference. Two-sided sign test, adjusted over 149 factors. Columns ending in 10k exclude libraries below 10,000 windows."
    yield "G Unmatched", read(
        "factor_discordance_tests"
    ), "Separate analysis of the percentage of mixed reads in sites versus flanks without matching on CpG count, span or island status."
    yield "H Cell positions", read(
        "reference_cells"
    ), "GSE303678. One row per fitted cell. Only the plot uses the two-dimensional embedding."
    yield "H Groups", read(
        "supercells"
    ), "Training cells per group, majority label, purity, coverage and coordinates. Cell classes are determined after grouping."
    yield "H Validation", read(
        "supercell_metrics"
    ), "Nearest individual or group. A cell split within one donor and published candidate regions cannot measure donor generalization."
    yield "H Confusion", read(
        "supercell_confusion"
    ), "Counts across six published cell classes for the same 627 held-out cells."
    yield "I Group methylation", read(
        "plotted_supercells"
    ), "Group IDs follow the displayed order. Values are centered methylation differences in percentage points."
    meta = read("reference_cell_factors")[
        ["subtype", "cell", "domain", "reference_nuclei"]
    ].drop_duplicates()
    yield "J Labels", read("state_labels").merge(
        meta, validate="one_to_one"
    ), "GSE326618. Display names, reference subtypes, annotations and numbers of nuclei."
    yield "J Atlas", read(
        "plotted_reference"
    ), "Site-minus-flank methylation contrasts in percentage points, centered separately within blood and CNS."
    yield "K Cohorts", read(
        "plotted_switches"
    ), "Colors show median switches at sites minus flanks. Dot area is count divided by total. Each public specimen counts once."
    if EXPANDED:
        yield "Public coverage", read(
            "public_coverage"
        ), "Number of assigned WGS files, primary alignments and complete five-CpG read windows across runs for each specimen."
        yield "Public comparison", read(
            "public_comparison"
        ), "Median site-minus-flank switches for the four public specimens before and after adding technical replicates. Local estimates remain fixed."
        yield "Public cores", read(
            "public_cores"
        ), "All complete molecules at each representative core, grouped across runs by biological specimen."
    yield "Coverage transfer", read(
        "coverage_test"
    ), "EB50 with and without calibration from GSE280090. Lower TV is better. Clinical stability compares to full-depth estimates and is not accuracy."
    yield "Lineage tests", read(
        "lineage_tests"
    ), "Associations between inferred fractions and marker-excluded regional scores. Grouped permutations preserve clinical categories."
    yield "CNS sensitivity", read(
        "microglia_replication"
    ), "Probe-only comparison under the same restricted marker panel in all four datasets. This is distinct from the native read analysis."


def workbook():
    sheets = list(tables())
    with tempfile.TemporaryDirectory(dir=BASE) as work:
        filename = "Figure_7_source_data.xlsx"
        path = Path(work) / filename
        index = pd.DataFrame(
            [(key, len(d), description) for key, d, description in sheets],
            columns=["Panel and data", "Rows", "Interpretation"],
        )
        with pd.ExcelWriter(
            path,
            engine="xlsxwriter",
            engine_kwargs={"options": {"strings_to_urls": False, "strings_to_formulas": False}},
        ) as writer:
            book = writer.book
            header = book.add_format(
                dict(bold=True, font_color="white", bg_color="#24415B", valign="vcenter")
            )
            wrap = book.add_format(dict(text_wrap=True, valign="vcenter"))
            numeric = book.add_format(dict(num_format="0.0000"))
            prob = book.add_format(dict(num_format="0.000E+00"))
            for name, d, _ in [("Index", index, ""), *sheets]:
                d.to_excel(writer, sheet_name=name, index=False)
                ws = writer.sheets[name]
                ws.freeze_panes(1, 1)
                ws.set_row(0, 22)
                ws.autofilter(0, 0, len(d), len(d.columns) - 1)
                for j, c in enumerate(d.columns):
                    ws.write_string(0, j, str(c), header)
                    size = min(40, max(13, len(str(c)) + 4, int(d[c].astype(str).str.len().max()) + 2))
                    fmt = None
                    if d[c].dtype.kind == "f":
                        size = max(14, len(c) + 4)
                        fmt = (
                            prob
                            if c.startswith(("p_", "q_")) or c in ["p", "q", "max_pair_p"]
                            else numeric
                        )
                    ws.set_column(j, j, size, fmt)
                if name == "Index":
                    ws.set_column(2, 2, 101, wrap)
                    for i, (key, _, _) in enumerate(sheets, 1):
                        ws.set_row(i, 34)
                        ws.write_url(i, 0, f"internal:'{key}'!A1", string=key)
        with zipfile.ZipFile(path) as source:
            assert source.testzip() is None
        book = load_workbook(path, read_only=True)
        for name, df, _ in sheets:
            ws = book[name]
            assert ws.max_row == len(df) + 1 and ws.max_column == len(df.columns)
        assert "00000" in next(book["E Patterns"].values)
        assert book["D Cores"]["D2"].value == read("block_read_patterns").iloc[0].haplotype
        book.close()
        path.replace(BASE / filename)
        print("Workbook verified", len(sheets), "data worksheets and an index")


def manifest():
    assets = [p for p in BASE.glob("Figure_7*") if p.is_file()]
    for pattern in (
        "scripts/*.py",
        "scripts/*.R",
        "*.sh",
        "source_data/*.tsv",
        "provenance/subpanels.json",
        "provenance/panels.json",
        "provenance/environment.txt",
        "provenance/assigned_bams.tsv",
        "provenance/ena_excluded.tsv",
        "README.md",
    ):
        assets.extend(BASE.glob(pattern))
    hashes = {
        str(p.relative_to(BASE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(assets)
    }
    (BASE / "provenance/files.json").write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    check()
    workbook()
    manifest()
