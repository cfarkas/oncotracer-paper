"""Check the molecular-layer figure against held-out donor records and its vector exports."""

import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from pypdf import PdfReader

from render import ROOT, PAPER, BOUNDS, METHODS, HUES, GROUPS, read, sha


def pdf_words(path):
    xml = subprocess.check_output(["pdftotext", "-bbox", str(path), "-"])
    return [v for v in ET.fromstring(xml).iter() if v.tag.endswith("}word")]


def main():
    stem = "Supplementary_Figure_5"
    render = json.loads((ROOT / "provenance/rendering.json").read_text())
    panels = json.loads((ROOT / "provenance/subpanels.json").read_text())
    assert render["script_sha256"] == sha(Path(__file__).with_name("render.py"))
    for path, digest in render["inputs"].items():
        assert sha(PAPER / path) == digest, path
    for name, digest in render["outputs"].items():
        assert sha(ROOT / name) == digest, name
    doc = PdfReader(ROOT / (stem + ".pdf"))
    assert len(doc.pages) == 1 and render["pages"] == 1 and render["donors"] == 16
    assert render["outputs"][stem + ".pdf"] == panels["source_sha256"]
    assert sha(ROOT / panels["legend"]) == panels["legend_sha256"]
    assert (ROOT / panels["legend"]).read_text().strip().endswith("Supplementary Table 11.")
    assert [r["panel"] for r in panels["panels"]] == list(BOUNDS)
    all_words = pdf_words(ROOT / (stem + ".pdf"))
    for word in all_words:
        x0, y0, x1, y1 = map(float, [word.get(k) for k in ["xMin", "yMin", "xMax", "yMax"]])
        containers = [
            k
            for k, (l, t, r, b) in BOUNDS.items()
            if l - 0.5 <= x0 < x1 <= r + 0.5 and t - 0.5 <= y0 < y1 <= b + 0.5
        ]
        assert len(containers) == 1, (word.text, x0, y0, x1, y1, containers)
    for panel in panels["panels"]:
        p = ROOT / "subpanels" / (panel["stem"] + ".pdf")
        assert sha(p) == panels["files"][p.name]
        assert sha(p.with_suffix(".png")) == panels["files"][p.with_suffix(".png").name]
        assert len(PdfReader(p).pages) == 1 and panel["panel"] in [word.text for word in pdf_words(p)]
    with Image.open(ROOT / (stem + ".png")) as im:
        assert all(abs(d - render["png_dpi"]) < 0.1 for d in im.info["dpi"])
        assert all(abs(a - b * render["png_dpi"] / 72) < 1.1 for a, b in zip(im.size, render["size_pt"]))
    svg = ET.parse(ROOT / (stem + ".svg"))
    ns = "{http://www.w3.org/2000/svg}"
    artists = {v.get("id"): v for v in svg.iter() if v.get("id")}
    predictions = read("predictions.tsv")
    metrics = read("metrics.tsv").set_index(["cohort", "method", "estimator"], verify_integrity=True)
    for key, rows in predictions.groupby(["cohort", "method", "estimator"]):
        assert rows.library_id.is_unique, key
        result = metrics.loc[key]
        called = rows.prediction.ne("No call")
        assert (len(rows), called.sum(), rows.prediction.eq(rows.truth).sum()) == (
            result.total,
            result.called,
            result.correct,
        )
    primary = predictions[(predictions.cohort == "blood_3class") & (predictions.estimator == "centroid")]
    from render import DEPTH
    import pandas as pd
    performance = pd.read_table(DEPTH).query("metric == 'macro_f1'").set_index(["task","platform","model"])
    for j, model in enumerate(["Genomic", "Genomic", "CpG states", "EB50", "All layers"]):
        platform = "Illumina" if j == 0 else "ONT"
        expected = performance.loc[("Paired", platform, model), "mean"]
        tag = artists[f"depth-score-F-{j}"]
        assert "".join(tag.itertext()).strip() == f"{expected:.1f}"
    from render import AUGMENT
    scores = pd.read_table(AUGMENT).query("metric=='macro_f1'").set_index("task")
    for i, task in enumerate(["ALL vs controls", "AML vs controls", "Leukemia vs controls", "ALL vs AML", "Three classes"]):
        for source in ["local", "augmented"]:
            tag = artists[f"depth-score-G-{i}-{source}"]
            assert "".join(tag.itertext()).strip() == f"{scores.loc[task,source]:.1f}"
    checks = {}
    for method, color in zip(METHODS, HUES):
        rows = primary[primary.method == method]
        assert len(rows) == 16 and rows.training_n.eq(15).all()
        for r in rows.itertuples():
            glyph = artists["agreement-" + method + "-" + r.sample].find(ns + "path")
            style = glyph.get("style", "").lower()
            assert "stroke: " + color.lower() in style
            assert ("fill: " + (color.lower() if r.truth == r.prediction else "#ffffff")) in style
        for i, known in enumerate(GROUPS):
            for j, guess in enumerate(GROUPS):
                count = ((rows.truth == known) & (rows.prediction == guess)).sum()
                txt = artists[f"matrix-count-{method}-{i}-{j}"].find(ns + "text")
                assert txt.text == str(count)
                pct = artists[f"matrix-percent-{method}-{i}-{j}"].find(ns + "text")
                assert pct.text == f"{count / rows.truth.eq(known).sum():.1%}"
        checks[method] = int(rows.prediction.eq(rows.truth).sum())
    coverage = read("sequence_coverage.tsv").set_index("library_id", verify_integrity=True)
    main_donors = primary.loc[primary.method == METHODS[0], ["library_id", "sample"]]
    depth_counts = {
        str(dp): int((coverage.loc[main_donors.library_id, f"coding_bp_dp{dp}"] > 0).sum())
        for dp in (3, 5, 10)
    }
    assert depth_counts == {"3": 4, "5": 2, "10": 0}
    panel = metrics.loc["blood_3class", "sequence_panel", "centroid"]
    assert panel.called == 0 and np.isnan(panel.accuracy_among_calls)
    held = predictions.query("cohort=='november_holdout'")
    assert held.library_id.nunique() == 4 and held.training_n.eq(12).all()
    detail = {
        "pages": 1,
        "panels": list(BOUNDS),
        "clinical_groups": ["ALL", "AML", "Control"],
        "independent_donors": 16,
        "correct": checks,
        "individual_donor_marks_verified": 48,
        "confusion_cells_verified": 27,
        "donors_with_coverage": depth_counts,
        "all_text_inside_exported_panels": True,
        "benchmark_configurations_verified": len(metrics),
        "render_manifest_sha256": sha(ROOT / "provenance/rendering.json"),
        "panel_manifest_sha256": sha(ROOT / "provenance/subpanels.json"),
    }
    (ROOT / "provenance/validation.json").write_text(json.dumps(detail, indent=2) + "\n")
    print(
        f"Verified single-page S5, seven panels and {len(metrics)} benchmark configurations; matches {checks}."
    )


if __name__ == "__main__":
    main()
