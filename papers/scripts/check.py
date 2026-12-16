"""Audit the finished plates, their geometry, the corpus and the paper source hashes."""

import json
import subprocess
from shutil import copyfile
from layout import original_path, HERE, OUT, PAPER, PLAN, ORIGINAL_ART, hashfile, pdf, snapshot
from PIL import Image
from collections import Counter
import numpy as np
import csv
import unicodedata

Image.MAX_IMAGE_PIXELS = 180_000_000


def words(page):
    return Counter("".join(unicodedata.normalize("NFKC", page.get_text()).split()))


def pixels(path):
    with Image.open(path.with_suffix(".png")) as im:
        im.verify()
        return list(im.size)


def photo_signatures(page):
    return Counter(
        (im["width"], im["height"], im["digest"].hex())
        for im in page.get_image_info(hashes=True)
        if im["height"] > 90 and im["width"] > 100
    )


def archive_sources(pages):
    """Register final files only. Supplementary Figure 1 also has an original enlarged atlas."""
    checks = {}
    for key, info in pages.items():
        plate = OUT / info["reference"]
        files = [plate, plate.with_suffix(".png"), plate.with_name(plate.stem + "_legend.txt")]
        if key != "Supp1":
            svg = plate.with_suffix(".svg")
            if key in ORIGINAL_ART:
                copyfile(original_path(info["reference"]).with_suffix(".svg"), svg)
            elif key != "Graphical_Abstract":
                subprocess.run(["pdftocairo", "-svg", plate, svg], check=True)
            with svg.open("rb") as f:
                assert b"<svg" in f.read(1024)
            files.append(svg)
        files.extend(
            plate.parent / "subpanels" / (item["stem"] + suffix)
            for item in info["panels"]
            for suffix in (".pdf", ".png")
        )
        for f in files:
            checks[str(f.relative_to(OUT))] = hashfile(f)
    return checks


def verify_figure1_borders(page, strokes):
    """Check the two CNA columns, the two score scales and the borderless legend."""
    source = PAPER / "Fig1/source_data"
    with (source / "selected_cna_summary.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    with (source / "figure_methylome_rows.tsv").open() as f:
        scores = Counter(
            r["model"] for r in csv.DictReader(f, delimiter="\t") if r["display_status"] == "completed"
        )

    pathology = page.search_for("Pathology")[0]
    headers = [r for r in page.search_for("CNA calls") if r.x1 < pathology.x0]
    score_headers = sorted(page.search_for("Score"), key=lambda r: r.x0)
    assert len(headers) == len(score_headers) == 2
    counts = Counter()
    for shape in strokes:
        assert 0 < shape["width"] <= 0.551, ("Thick Figure 1 bar outline", shape["rect"])
        rect = shape["rect"]
        if headers[0].x0 - 1 <= rect.x0 and rect.x1 <= headers[0].x1:
            assert shape["type"] == "fs" and shape["fill_opacity"] == 1
            counts["calls"] += 1
            continue
        # The right edge of the 0–1 track lies under the centre of its header.
        for model, header in zip(("MARLIN", "Sturgeon"), score_headers):
            if rect.y0 > header.y1 and abs(rect.x1 - (header.x0 + header.x1) / 2) < 1:
                assert shape["type"] == "s" and rect.width > rect.height
                assert abs(shape["width"] - 0.55) < 0.001
                counts[model] += 1
                break
        else:
            raise AssertionError(("Unexpected Figure 1 outline", rect))
    markers = [
        s
        for s in page.get_drawings()
        if s["type"] == "f"
        and s["items"][0][0] == "c"
        and pathology.x0 <= s["rect"].x0 < pathology.x1
        and pathology.y1 < s["rect"].y0 < headers[1].y0
    ]
    assert len(markers) == len({r["pathology_family"] for r in rows if r["collection"] == "FFPE"})
    # Check the printed CNA values in row order, including the distinction between NA and 0.
    labels = [
        (y, label)
        for x, y, right, _, label, *_ in page.get_text("words")
        if headers[0].x0 <= x and abs(right - headers[0].x1) < 4 and (label == "NA" or label.isdigit())
    ]
    expected_labels = [
        r["accepted_events"] if r["final_cna_assessment"] == "assessable" else "NA" for r in rows
    ]
    assert [label for _, label in sorted(labels)] == expected_labels, (labels, expected_labels)
    blocks = page.get_text("dict", flags=pdf.TEXTFLAGS_DICT & ~pdf.TEXT_PRESERVE_IMAGES)["blocks"]
    missing = [s for b in blocks for line in b["lines"] for s in line["spans"] if s["text"] == "NA"]
    assert len(missing) == expected_labels.count("NA")
    assert not any(s["flags"] & pdf.TEXT_FONT_BOLD for s in missing)
    expected = {
        "calls": sum(int(r["accepted_events"] or 0) > 0 for r in rows),
        **scores,
    }
    assert counts == expected, (counts, expected)
    return dict(counts)


def proof():
    pages = snapshot()
    limits = json.loads(PLAN.read_text())["tables"]
    for n, h in limits.items():
        assert hashfile(OUT / n) == h
    report = {}
    for k, it in pages.items():
        path = OUT / it["reference"]
        original = original_path(it["reference"])
        im = pixels(path)
        assert im == pixels(original)
        preserved = k in ORIGINAL_ART
        assert (hashfile(path) == hashfile(original)) == preserved, k
        if preserved:
            assert hashfile(path.with_suffix(".png")) == hashfile(original.with_suffix(".png"))
        details = dict(pdf=it["reference"], sha256=hashfile(path), size=it["size"], pixels=im, panels=[])
        details["original_artwork"] = preserved
        with pdf.open(path) as doc, pdf.open(original) as ref:
            page = doc[0]
            assert len(doc) == 1 and list(page.rect) == it["size"]
            if preserved:
                # A matching file hash alone cannot catch a source renderer that
                # added the shared black stroke. Inspect actual rectangular paths.
                strokes = [
                    shape
                    for shape in page.get_drawings()
                    if shape["color"] == (0.0, 0.0, 0.0)
                    and shape["type"] in ("fs", "s")
                    and len(shape["items"]) == 1
                    and shape["items"][0][0] in ("re", "qu")
                    and not shape["rect"].is_empty
                ]
                if k == "Fig1":
                    details["border_locations"] = verify_figure1_borders(page, strokes)
                else:
                    assert not strokes, (k, "Unexpected black outlines", len(strokes))
                details["black_box_outlines"] = len(strokes)
                if k == "Fig4":
                    text = page.get_text()
                    assert "LocalStudya2d6a6a8276176f8" in text and "Microglial reference DNA" not in text
                    assert "Cultured cells" not in text and "IBA-1 immunostaining" not in text
            if k not in ["Supp3", "Supp5", "Graphical_Abstract"]:
                details["same_label_characters"] = words(ref[0]) == words(page)
                assert details["same_label_characters"], k
            if k in ["Fig3", "Fig6"]:
                old = photo_signatures(ref[0])
                new = photo_signatures(page)
                details["raster_matches"] = sum((old & new).values())
                details["original_rasters"] = sum(old.values())
                print(k, "matching rasters", sum((old & new).values()), "of", sum(old.values()))
                assert old == new
            content = page.get_text(
                "dict",
                flags=pdf.TEXTFLAGS_DICT & ~pdf.TEXT_PRESERVE_IMAGES,
                clip=pdf.Rect(-100, -100, page.rect.width + 100, page.rect.height + 100),
            )
            outside = []
            for b in content["blocks"]:
                for line in b.get("lines", []):
                    for s in line["spans"]:
                        if not s["text"].strip():
                            continue
                        rect = pdf.Rect(s["bbox"])
                        if not (page.rect + (-2, -2, 2, 2)).contains(rect):
                            outside.append(s["text"][:32])
            if outside:
                print(k, "inspect", outside[:9])
            details["text_outside_2pt"] = outside
            for panel in it["panels"]:
                sub = path.parent / "subpanels" / (panel["stem"] + ".pdf")
                assert pixels(sub) == panel["pixels"]
                if preserved:
                    for ext in (".pdf", ".png"):
                        assert hashfile(sub.with_suffix(ext)) == hashfile(
                            original.parent / "subpanels" / (panel["stem"] + ext)
                        )
                region = pdf.Rect(*panel["source_boxes_pt"][0])
                with pdf.open(sub) as d:
                    part = d[0]
                    assert len(d) == 1 and list(part.rect) == panel["box"]
                    assert len(part.get_text().strip()) > 2

                    # Compare ink coverage between the page crop and its stand-alone panel.
                    def ink(p, r):
                        m = pdf.Matrix(0.72, 0.72)
                        bitmap = p.get_pixmap(matrix=m, clip=r, colorspace=pdf.csGRAY, alpha=False)
                        return (255 - np.frombuffer(bitmap.samples, dtype=np.uint8)).mean()

                    cut = ink(page, region)
                    saved = ink(part, part.rect)
                    assert saved > 1 and abs(saved - cut) / cut < 0.14, (k, panel["panel"], saved, cut)
                details["panels"].append(
                    dict(
                        panel=panel["panel"],
                        source_boxes_pt=panel["source_boxes_pt"],
                        box=panel["box"],
                        pixels=panel["pixels"],
                        sha256=hashfile(sub),
                        crop_ink_difference_pct=round(100 * (saved - cut) / cut, 3),
                    )
                )
        report[k] = details
    return report


def corpus():
    rows = list(csv.DictReader(open(HERE / "catalog.csv")))
    assert len(rows) >= 100 and len(rows) == len(list((HERE / "pdf").glob("*.pdf")))
    for field in ["pmcid", "doi", "sha256"]:
        assert len(set(a[field] for a in rows)) == len(rows)
    for r in rows:
        assert r["license"] == "CC BY" and hashfile(HERE / r["file"]) == r["sha256"]
        with pdf.open(HERE / r["file"]) as doc:
            assert len(doc) == int(r["pages"]) and not doc.needs_pass
    group = {r["pmcid"]: r["split"] for r in csv.DictReader(open(HERE / "analysis/splits.csv"))}
    assert set(group) == {r["pmcid"] for r in rows}
    samples = list(map(json.loads, (HERE / "analysis/exercises.jsonl").read_text().splitlines()))
    assert all(group[r["pmcid"]] == r["split"] for r in samples)
    used = {r["pmcid"] for r in samples}
    return dict(
        pdfs=len(rows),
        pages=sum(int(r["pages"]) for r in rows),
        subjects=Counter(r["topic"] for r in rows),
        split=Counter(group.values()),
        represented=Counter(group[x] for x in used),
        examples=Counter(r["split"] for r in samples),
    )


if __name__ == "__main__":
    c = corpus()
    print(c, flush=True)
    results = proof()
    checks = dict(
        corpus=c,
        originals_unchanged=True,
        tables_identical=12,
        subpanels=sum(len(v["panels"]) for v in results.values()),
        pages=results,
        artwork_sha256=archive_sources(json.loads(PLAN.read_text())["pages"]),
    )
    (HERE / "analysis/verification.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(len(results), "pages and", checks["subpanels"], "panels verified.")
