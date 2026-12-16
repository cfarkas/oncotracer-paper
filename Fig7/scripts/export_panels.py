"""Produce stand-alone, cropped PDF and PNG files with a verifiable manifest."""

import json
from pathlib import Path
import sys
import tempfile
import pymupdf as pdf

from output_paths import BASE, FIGURE

SHARED = FIGURE.parent / "run_settings/paper_figures"
sys.path.insert(0, str(SHARED))
from export import sha, save_panel, DPI


def main():
    source = BASE / "Figure_7.pdf"
    legend = BASE / "Figure_7_legend.txt"
    panels = BASE / "subpanels"
    panels.mkdir(exist_ok=True)
    boxes = json.loads((BASE / "provenance/panels.json").read_text())
    assert "".join(boxes) == "ABCDEFGHIJK"
    info = dict(
        figure="Fig7",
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
        assert (
            abs(sum(pdf.Rect(*r).get_area() for r in boxes.values()) / page.rect.get_area() - 1) < 1e-5
        )
        words = page.get_text("words")
        for word in words:
            mid = pdf.Point((word[0] + word[2]) / 2, (word[1] + word[3]) / 2)
            assigned = [pdf.Rect(*box) for box in boxes.values() if mid in pdf.Rect(*box)]
            assert len(assigned) == 1 and pdf.Rect(*word[:4]) in assigned[0], (word, assigned)
        for key, r in boxes.items():
            region = pdf.Rect(*r) & page.rect
            dst = Path(temp) / f"Figure_7_{key}.pdf"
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
    print("One page and eleven panel pairs verified")


if __name__ == "__main__":
    main()
