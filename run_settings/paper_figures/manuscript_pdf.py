"""Export the Word page layout with the original vector artwork on each figure page."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import unicodedata
from xml.etree import ElementTree
from zipfile import ZipFile

import pymupdf as pdf

PAPER = Path(__file__).resolve().parents[2]
MANUSCRIPT = PAPER / "OncoTracer_Bioinformatics.docx"


def checksum(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).lower() if c.isalnum())


def main():
    with tempfile.TemporaryDirectory(dir=PAPER / "run_settings/paper_code_review") as tmp:
        tmp = Path(tmp)
        subprocess.run(["libreoffice", "-env:UserInstallation=" + (tmp / "office").as_uri(), "--headless",
                        "--convert-to", "pdf", "--outdir", str(tmp), str(MANUSCRIPT)], check=True)
        office = tmp / MANUSCRIPT.with_suffix(".pdf").name
        result = tmp / "publication.pdf"
        figures = {}
        with pdf.open(office) as doc:
            for number, page in enumerate(doc, 1):
                embedded = page.get_image_info(xrefs=True)
                if not embedded:
                    continue
                caption = page.get_text()
                header = re.search(r"Figure\s+([1-6])\.", caption)
                if len(embedded) != 1 or not header:
                    raise ValueError(f"Page {number} must contain one full figure and its legend, found {len(embedded)} images and caption {caption[:75]!r}")
                idx = int(header[1])
                base = PAPER / f"Fig{idx}"
                stem = f"Figure_{idx}"
                complete_legend = (base / (stem + "_legend.txt")).read_text()
                if normalized(complete_legend) not in normalized(caption):
                    raise ValueError(f"Legend {idx} is incomplete or falls on a separate page")
                item = embedded[0]
                rect = pdf.Rect(item["bbox"])
                if not page.rect.contains(rect) or idx in figures:
                    raise ValueError("Unexpected artwork position or duplicated figure")
                original = base / (stem + ".pdf")
                with pdf.open(original) as art:
                    if len(art) != 1 or abs((rect.width / rect.height) / (art[0].rect.width / art[0].rect.height) - 1) > .003:
                        raise ValueError(f"Figure {idx} was cropped or distorted")
                    page.delete_image(item["xref"])
                    page.show_pdf_page(rect, art, 0, overlay=True)
                figures[idx] = {"page": number, "width_cm": round(rect.width / 72 * 2.54, 2),
                                "height_cm": round(rect.height / 72 * 2.54, 2), "source_pdf_sha256": checksum(original)}
            if list(figures) != list(range(1, 7)):
                raise ValueError("Expected the six main figures in publication order")
            doc.save(result, garbage=4, deflate=True)
        with pdf.open(result) as final:
            for idx, receipt in figures.items():
                target = final[receipt["page"] - 1]
                with pdf.open(PAPER / f"Fig{idx}/Figure_{idx}.pdf") as original:
                    words = {w[4] for w in original[0].get_text("words")}
                retained = {w[4] for w in target.get_text("words")}
                if not words or len(words & retained) / len(words) < .97:
                    raise ValueError(f"Figure {idx} lost searchable vector labels")
            pages = len(final)
        with ZipFile(MANUSCRIPT) as word:
            doc = ElementTree.fromstring(word.read("word/document.xml"))
            ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
            tables = len(doc.findall(".//w:tbl", ns))
            styles = ElementTree.fromstring(word.read("word/styles.xml"))
            body_alignment = styles.find(".//w:style[@w:styleId='Normal']/w:pPr/w:jc", ns)
            attr = "{%s}val" % ns["w"]
            if body_alignment is None or body_alignment.get(attr) != "both":
                raise ValueError("Word body text must be justified")
            justified = 0
            for para in doc.findall("./w:body/w:p", ns):
                if not any(run.text for run in para.findall(".//w:t", ns)):
                    continue
                local_style = para.find("./w:pPr/w:pStyle", ns)
                if local_style is not None and local_style.get(attr) != "Normal":
                    continue
                local_alignment = para.find("./w:pPr/w:jc", ns)
                if local_alignment is not None and local_alignment.get(attr) != "both":
                    raise ValueError("A body paragraph or figure legend overrides text justification")
                justified += 1
        if tables != 2:
            raise ValueError("Two numerical tables are required")
        result.replace(MANUSCRIPT.with_suffix(".pdf"))
        audit = {"verified_figures_embedded": list(figures), "figure_pages": figures, "numerical_tables": tables,
                 "pages": pages, "justified_body_and_legend_paragraphs": justified, "docx_sha256": checksum(MANUSCRIPT), "pdf_sha256": checksum(MANUSCRIPT.with_suffix(".pdf")),
                 "source_report_sha256": checksum(PAPER / "dossiers/reports/informe_ID_v09.pdf"),
                 "submission_status": "For the authors to review: LocalLocal2a9e7f04d339fba9 consent, final authorship, contribution statements and conflicts."}
        (PAPER / "run_settings/paper_code_review/manuscript.json").write_text(json.dumps(audit, indent=2) + "\n")
        print(f"{pages} pages. Verified the six complete vector figures with their corresponding legends.")


if __name__ == "__main__":
    main()
