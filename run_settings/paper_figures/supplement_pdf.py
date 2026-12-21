"""Combine the seven supplementary figures and their external legends without rasterizing artwork."""

from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf as pdf

from manuscript_pdf import normalized

PAPER = Path(__file__).resolve().parents[2]
OUTPUT = PAPER / "dossiers/OncoTracer_supplementary_figures.pdf"
CSS = """body { margin: 0; font-family: serif; font-size: 10.3pt;
               line-height: 1.22; text-align: justify; color: #171717; }"""


def add_figure(book, i):
    stem = PAPER / f"Supp{i}/Supplementary_Figure_{i}"
    legend = stem.with_name(stem.name + "_legend.txt").read_text().strip()
    label, text = legend.split(". ", 1)
    assert label == f"Supplementary Figure {i}"
    caption = f"<b>{label}.</b> {escape(text)}"
    with pdf.open(stem.with_suffix(".pdf")) as original:
        assert len(original) == 1
        shape = original[0].rect
        width = 825 if shape.width > shape.height else 623
        height = width * shape.height / shape.width
        pad = 30
        top = height + pad + 12
        # Measure the rendered caption before assigning the page height.
        with pdf.open() as probe:
            temp = probe.new_page(width=width, height=400)
            unused, _ = temp.insert_htmlbox(temp.rect, caption, css=CSS, scale_low=1)
            assert unused >= 0
        bottom = top + 400 - unused + 2
        # Keep the complete caption and full vector figure on the same page.
        # Tall figures need extra room at the sides once the legend is included.
        page_width = max(width + 2 * pad, (bottom + pad) / 1.59)
        left = (page_width - width) / 2
        page = book.new_page(width=page_width, height=bottom + pad)
        page.show_pdf_page(pdf.Rect(left, pad, left + width, height + pad), original, 0)
        free, _ = page.insert_htmlbox(
            pdf.Rect(left, top, left + width, bottom), caption, css=CSS, scale_low=1
        )
        assert free >= 0
        return label, legend


def main():
    with TemporaryDirectory(dir=OUTPUT.parent) as tmp:
        path = Path(tmp) / OUTPUT.name
        with pdf.open() as book:
            fields = [add_figure(book, i) for i in range(1, 8)]
            book.set_toc([[1, label, i] for i, (label, _) in enumerate(fields, 1)])
            book.set_metadata({"title": "OncoTracer | Supplementary Figures 1–7"})
            book.subset_fonts()
            book.save(path, garbage=4, deflate=True)
        with pdf.open(path) as check:
            assert len(check) == 7
            for page, (_, legend) in zip(check, fields):
                assert normalized(legend) in normalized(page.get_text()), page.number + 1
                assert page.get_xobjects(), page.number + 1
        path.replace(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
