#!/usr/bin/env python3
"""Compare Figure 4 Nanomix blood proportions with full-input MEnet projections.

Keep the original reference-DNA denominator. Erythroid and Meg/Ery are displayed
separately and excluded from matched-lineage statistics. No figure is modified.
"""
from pathlib import Path
import csv, datetime, hashlib, json, math, statistics
from publication_sources import resolve_sources

PAPER = Path(__file__).resolve().parents[2]
ROOT = PAPER / "Fig4"
MATCHED = ("B", "T", "NK", "Myeloid")
ALL_MENET = (*MATCHED, "Meg/Ery", "Other references")
ALL_NANOMIX = (*MATCHED, "Erythroid")


def read(path, delimiter=","):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    sources, selection = resolve_sources(PAPER)
    figure = ROOT / "Supplementary_Table_Figure_4.csv"
    figure_rows = read(figure)
    plotted = [r for r in figure_rows if r["panel"] == "B"]
    assert plotted
    panel_b_methods = sorted({r["method"] for r in plotted})
    order = sorted({r["sample"] for r in plotted}, key=lambda s: int(next(r["sample_index"] for r in plotted if r["sample"] == s)))
    assert len(order) == 12
    nrows = [r for r in read(sources["broad_lineages"], "\t") if r["domain"] == "blood"]
    assert all(r["method"] == "Nanomix_LLSE" and r["atlas"] == "blood6" for r in nrows)
    nano = {(r["sample"], r["lineage"]): float(r["fraction"]) * 100 for r in nrows}
    assert len(nano) == len(nrows) == 60 and set(order) == {s for s,_ in nano}
    if panel_b_methods == ["Nanomix_LLSE"]:
        plotted_nano = {(r["sample"],r["component"]):float(r["percent"]) for r in plotted}
        assert set(nano)==set(plotted_nano) and all(math.isclose(v,plotted_nano[k],abs_tol=1e-9) for k,v in nano.items())
    menet = {}
    palette = read(ROOT / "inputs/figure4_cell_palette.tsv", "\t")
    fractions = read(sources["menet_fractions"], "\t")
    labels = json.loads((PAPER / "Supp3/inputs/menet_model_manifest.json").read_text())["cell_labels"]
    native = {(r["sample"], r["minor_cell_type"]): float(r["fraction"]) for r in fractions}
    for sample in order:
        for parent in ALL_MENET:
            members = [r["cell_type"] for r in palette if r["broad_lineage"] == parent]
            expected = 100 * sum(sum(native[sample, c] for c in labels[:23]) if cell == "Other references" else native[sample, cell] for cell in members)
            menet[sample, parent] = expected
    # Figure 4C displayed native MEnet until the 23 Nov 2026 update and now shows other blood models. The MEnet
    # values compared here always come from the native predictions; they are checked against the figure only while
    # Figure 4C displays them, and the provenance records which methods panel C shows.
    fine = [r for r in figure_rows if r["panel"] == "C"]
    panel_c_methods = sorted({r["method"] for r in fine})
    panel_c_shows_menet = panel_c_methods == ["MEnet"]
    if panel_c_shows_menet:
        assert len(fine) == 12*17
        for row in fine:
            sample, cell = row["sample"], row["component"]
            expected = sum(native[sample,c] for c in labels[:23]) if cell == "Other references" else native[sample,cell]
            assert math.isclose(float(row["percent"]),100*expected,abs_tol=1e-9)
    else:
        assert fine and "MEnet" not in panel_c_methods
    for sample in order:
        for rows, keys in [(nano, ALL_NANOMIX), (menet, ALL_MENET)]:
            assert all(math.isfinite(rows[sample, k]) and -1e-8 <= rows[sample, k] <= 100 + 1e-5 for k in keys)
            assert math.isclose(sum(rows[sample, k] for k in keys), 100, abs_tol=1e-4)
        mn = next(r for r in fractions if r["sample"] == sample)
        nn = next(r for r in nrows if r["sample"] == sample)
        assert mn["analysis_modbam"] == nn["analysis_modbam"]
        assert mn["analysis_caller"] == nn["analysis_caller"]
    wide, paired, stats = [], [], []
    markdown = ["Values are percentages of each model's reference-DNA mixture. Each pair is Nanomix / MEnet; no renormalization.", "", "| Sample | B | T | NK | Myeloid | Erythroid / Meg–ery* | MEnet Other references |", "|---|---:|---:|---:|---:|---:|---:|"]
    for sample in order:
        row = dict(sample=sample)
        cells = []
        for lineage in MATCHED:
            n, m = nano[sample, lineage], menet[sample, lineage]
            stem = lineage.lower()
            row[stem + "_nanomix_percent"], row[stem + "_menet_percent"] = n, m
            row[stem + "_menet_minus_nanomix_pp"] = m - n
            paired.append(dict(sample=sample, lineage=lineage, nanomix_percent=n, menet_percent=m, menet_minus_nanomix_pp=m-n, absolute_difference_pp=abs(m-n)))
            cells.append(f"{n:.1f} / {m:.1f}")
        row.update(nanomix_erythroid_percent=nano[sample, "Erythroid"], menet_meg_ery_percent=menet[sample, "Meg/Ery"], menet_other_references_percent=menet[sample, "Other references"])
        wide.append(row)
        cells.extend([f'{row["nanomix_erythroid_percent"]:.1f} / {row["menet_meg_ery_percent"]:.1f}', f'{row["menet_other_references_percent"]:.1f}'])
        markdown.append("| " + " | ".join([sample, *cells]) + " |")
    for lineage in MATCHED:
        rs = [r for r in paired if r["lineage"] == lineage]
        diffs = [r["menet_minus_nanomix_pp"] for r in rs]
        stats.append(dict(lineage=lineage, samples=len(rs), median_absolute_difference_pp=statistics.median(abs(d) for d in diffs), mean_absolute_difference_pp=statistics.mean(abs(d) for d in diffs), median_menet_minus_nanomix_pp=statistics.median(diffs), mean_menet_minus_nanomix_pp=statistics.mean(diffs), root_mean_square_difference_pp=math.sqrt(statistics.mean(d*d for d in diffs))))
    markdown += ["", "*Nanomix erythroid and MEnet combined megakaryocyte/erythroid are not equivalent categories; they are excluded from the matched-lineage statistics. Nanomix blood6 has no Other references category. Rounded 0.0 does not establish biological absence. These are exploratory reference-DNA projections, not validated cell counts.", "", "Median absolute differences (percentage points): " + "; ".join(f'{r["lineage"]} {r["median_absolute_difference_pp"]:.1f}' for r in stats) + ".", "", "CNS subclasses are not directly matched: the published MEnet taxonomy contains Nerve rather than the seven Nanomix/Tian CNS classes."]
    output = ROOT / "source_data/nanomix_menet_comparison"; output.mkdir(exist_ok=True)
    write(output / "side_by_side_percentages.csv", wide)
    write(output / "matched_lineage_pairs.csv", paired)
    write(output / "agreement_summary.csv", stats)
    (output / "side_by_side_percentages.txt").write_text("\n".join(markdown) + "\n")
    inputs = [figure, sources["broad_lineages"], sources["menet_fractions"], ROOT / "inputs/figure4_cell_palette.tsv", PAPER / "Supp3/inputs/menet_model_manifest.json"]
    provenance = dict(status="passed", generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), sample_count=12, matched_lineage_pairs=48, no_renormalization=True, source_calls_matched=True, figure4_panel_b_methods=panel_b_methods, figure4_MEnet_values_verified_against_native_predictions=panel_c_shows_menet, figure4_panel_c_methods=panel_c_methods, caller_scope=selection["caller_label"], unmatched_categories=["Nanomix Erythroid vs MEnet Meg/Ery", "MEnet Other references", "CNS subclasses"], interpretation="Agreement between projections is not independent accuracy validation", inputs=[dict(path=str(p.relative_to(PAPER)), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in inputs], script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print("\n".join(markdown))
    print("Validated 12 same-callset sample pairs; exported unchanged native percentages.")


if __name__ == "__main__":
    main()
