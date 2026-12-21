"""Produce stand-alone, cropped PDF and PNG files with a verifiable manifest."""

import json
import re
from pathlib import Path
import sys
import tempfile
import pymupdf as pdf

SHARED = Path(__file__).resolve().parent
ROOT = SHARED.parents[1]
from export import sha, save_panel, DPI


def export(BASE, stem, expected):
    source = BASE / (stem + ".pdf")
    legend = BASE / (stem + "_legend.txt")
    panels = BASE / "subpanels"
    panels.mkdir(exist_ok=True)
    boxes = json.loads((BASE / "provenance/panels.json").read_text())
    assert "".join(boxes) == expected
    info = dict(
        figure=BASE.name,
        source=source.name,
        source_sha256=sha(source),
        pages=1,
        dpi=DPI,
        export_code={p.name: sha(p) for p in [Path(__file__), SHARED / "export.py"]},
        panels=[],
        files={},
        legend=legend.name,
        legend_sha256=sha(legend),
    )
    with pdf.open(source) as doc, tempfile.TemporaryDirectory(dir=BASE) as temp:
        page = doc[0]
        assert len(doc) == 1 and page.rect.height <= 1.6 * page.rect.width
        assert "\ufffd" not in page.get_text()
        assert abs(sum(pdf.Rect(*r).get_area() for r in boxes.values()) / page.rect.get_area() - 1) < 1e-5
        if stem == "Figure_8":
            required = dict(
                A=["EB50", "17 reference cell states", "EBF1", "GSE280090"],
                B=["This Study", "GSE280090", "MEF2B", "PAX5", "Diagnosis", "Study", "AML (28)", "ALL (17)", "Ctrl (7)"],
                C=["This Study", "GSE280090", "MEF2B", "PAX5"],
                D=["This Study", "Neutrophil", "Monocyte", "CpGs measured", "Top 3 EB50 shares", "GSE280090", "Combined"],
                E=["CpG network", "Five-fold cross-validation", "Study predictions", "Training epoch", "ALL score",
                   "GSE280090", "95% CI"],
                F=["SHAP by case", "Mean |SHAP|", "9 study cases"],
                G=["One marker set at a time", "Balanced accuracy", "Macro F1", "GSE280090", "This Study"],
                H=["Performance", "Correct", "Classifier", "AUC", "GSE280090", "Ridge logistic"],
            )
            assert not re.search(r"\bns\b", page.get_text())
        else:
            required = dict(
                A=["596 TF names", "1,199 site sets"],
                B=["ZBTB7A", "HES1"],
                C=["GSE222679"],
                D=["14 of 16"],
                E=["EBF1"],
                F=["PDGFRA"],
                G=["5hmC"],
                H=["GSE280038"],
            )
        for panel, labels in required.items():
            panel_text = page.get_text(clip=pdf.Rect(boxes[panel]))
            assert all(t in panel_text for t in labels), (panel, labels, panel_text)
            if stem == "Figure_8" and panel in "DEF":
                import csv
                with (BASE / "composition/results/genomic_context.tsv").open() as table:
                    names = {r["sample"] for r in csv.DictReader(table, delimiter="\t")
                             if panel == "D" or r["diagnosis"] != "Control"}
                assert len(names) == (16 if panel == "D" else 9) and all(n in panel_text for n in names), panel
                assert not re.search(r"\bL\d+\b", panel_text), panel
            if stem == "Figure_8" and panel in "FG":
                with (BASE / "composition/results/subtype_importance.tsv").open() as table:
                    rows = list(csv.DictReader(table, delimiter="\t"))
                assert len(rows) == 17
                for row in rows:
                    assert row["state"].replace("Naive", "Naïve") in panel_text
                    if panel == "F":
                        assert f"{float(row['mean_abs_shap']):.3f}" in panel_text
            if stem == "Figure_8" and panel == "C":
                assert "0 = measured matches expected" not in panel_text
            if stem == "Figure_8" and panel in {"B", "C"}:
                assert re.search(r"\*{1,4}", panel_text), panel
        words = page.get_text("words")
        for word in words:
            mid = pdf.Point((word[0] + word[2]) / 2, (word[1] + word[3]) / 2)
            assigned = [pdf.Rect(*box) for box in boxes.values() if mid in pdf.Rect(*box)]
            assert len(assigned) == 1 and pdf.Rect(*word[:4]) in assigned[0], (word, assigned)
        for key, r in boxes.items():
            region = pdf.Rect(*r) & page.rect
            dst = Path(temp) / f"{stem}_{key}.pdf"
            pixels = save_panel(doc, 0, [region], dst)
            with pdf.open(dst) as cropped:
                txt = cropped[0].get_text().split()
                assert key in txt and len(txt) >= 9, (key, txt)
            info["panels"].append(
                dict(
                    panel=key,
                    source_page=1,
                    stem=dst.stem,
                    pixels=pixels,
                    source_boxes_pt=[list(region)],
                )
            )
            for path in (dst, dst.with_suffix(".png")):
                info["files"][path.name] = sha(path)
        assert sha(source) == info["source_sha256"]
        for name in info["files"]:
            (Path(temp) / name).replace(panels / name)
        audit = Path(temp) / "subpanels.json"
        audit.write_text(json.dumps(info, indent=2) + "\n")
        audit.replace(BASE / "provenance/subpanels.json")
    print(f"{stem} verified with {len(boxes)} panel pairs")


if __name__ == "__main__":
    (name,) = sys.argv[1:]
    stem = {"Fig8": "Figure_8", "Supp7": "Supplementary_Figure_7"}[name]
    export(ROOT / name, stem, "ABCDEFGH")
