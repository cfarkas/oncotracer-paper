"""Verify both editable manuscripts, reference lists, artwork and tables. Build reading copies."""

from hashlib import sha256
import json
import re
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pymupdf as pdf

from manuscript_pdf import PAPER, checksum, normalized
import publication_figures as platesrc
from journal_assets import BIO, GB, GR, TABLES, SUPPLEMENT, table
from journal_references import SOURCES

AUDIT = PAPER / "run_settings/paper_code_review"
DOSSIERS = PAPER / "dossiers"
GB_NAME = "OncoTracer_Genome_Biology"
GR_NAME = "OncoTracer_Genome_Research"
NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}


def xml_text(node):
    return "".join(t.text or "" for t in node.findall(".//w:t", NS))


def word_details(path):
    with ZipFile(path) as z:
        assert not any("vbaproject" in n.lower() for n in z.namelist())
        root = ElementTree.fromstring(z.read("word/document.xml"))
        assert not root.findall(".//w:del", NS)
        assert not root.findall(".//w:ins", NS)
        body = root.find("w:body", NS)
        paras = [xml_text(p) for p in body.findall("./w:p", NS)]
        tables = [
            [[xml_text(c) for c in row.findall("w:tc", NS)] for row in tbl.findall("w:tr", NS)]
            for tbl in body.findall("./w:tbl", NS)
        ]
        return paras, tables, len(root.findall(".//w:drawing", NS))


def proof(folder, stem):
    receipt = json.loads((AUDIT / (stem + "_proof.json")).read_text())
    data = json.loads((AUDIT / (stem + "_structure.json")).read_text())
    assert receipt["docx"] == checksum(folder / (stem + ".docx"))
    assert receipt["pdf"] == checksum(folder / (stem + ".pdf"))
    paragraphs, tables, pics = word_details(folder / (stem + ".docx"))
    words = "\n".join(paragraphs)
    assert not any(
        bad in words
        for bad in (
            "((Nordlund",
            "et al. (Tian",
            "No image or score was available",
            "No image or quantitative",
            "Figure 7. Genomic",
            "blood marrow",
            "/media/server/",
            "Supplementary Fig. 9",
            "TODO",
        )
    )
    if stem == GB_NAME:
        assert pics == 0 and receipt["lines"] > 0 and 0 < data["abstract_words"] <= 250
        body = words.split("\nReferences\n")[0]
        seen = []
        for group in re.findall(r"\[([0-9, ]+)\]", body):
            for n in map(int, group.split(",")):
                if n not in seen:
                    seen.append(n)
        assert seen == list(range(1, len(data["references"]) + 1)), seen
        assert "https://" not in body
        assert all(f"Additional file {n} (" in words for n in (1,2)) and "Additional file 3 (" not in words
        headings = [
            "Abstract",
            "Keywords",
            "Background",
            "Results",
            "Discussion",
            "Conclusions",
            "Methods",
            "Abbreviations",
            "Declarations",
            "References",
            "Figure legends",
            "Additional files",
        ]
        assert (
            max((folder / "Figures" / f"Figure_{n}.pdf").stat().st_size for n in platesrc.MAIN)
            < 10_000_000
        )
        assert all(p.stat().st_size < 20_000_000 for p in GB.glob("Additional file *"))
    elif stem == GR_NAME:
        assert pics == len(platesrc.MAIN) and not receipt["lines"] and 0 < data["abstract_words"] <= 250
        assert len(receipt["plates"]) == len(platesrc.MAIN)
        headings = [
            "Abstract",
            "Introduction",
            "Results",
            "Discussion",
            "Methods",
            "Software availability",
            "Data access",
            "Competing interest statement",
            "Acknowledgments",
            "References",
        ]
        assert not re.findall(r"\[\w+[\w, ]*\]", words)
        with pdf.open(folder / (stem + ".pdf")) as doc:
            for num, item in receipt["plates"].items():
                assert item["sha256"] == checksum(platesrc.artwork(num))
                first = next(
                    idx
                    for idx, p in enumerate(doc, 1)
                    if re.search(rf"(?<!Supplemental )Fig\.\s*{num}[A-K]?\b", p.get_text())
                )
                assert 1 <= item["page"] - first <= 3, (num, first, item["page"])
    else:
        headings = [
            "Supplemental methods",
            "Supplemental results",
            "Public data sources",
            "Supplemental references",
        ]
        assert pics == 0 and not tables
        # The supplemental text reuses the Genome Biology methods and results.
        assert data.get("source_sha256") == checksum(GB / (GB_NAME + ".docx")), (
            "Regenerate the Genome Research supplement after rebuilding Genome Biology."
        )
        assert {"GSE280090", "GSE184269", "GSE339321", "GSE35069", "GSE303678", "GSE326618"} <= set(data["datasets"])
    cursor = 0
    for heading in headings:
        cursor = paragraphs.index(heading, cursor) + 1
    for key in data["references"]:
        r = SOURCES[key]
        ref = r["doi"] if "doi" in r else r["url"]
        assert ref in words, (stem, key)
    if stem in (GB_NAME, GR_NAME):
        assert tables == word_details(PAPER / "OncoTracer_Bioinformatics.docx")[1]
        assert len(tables) == 2
        for marker in (
            "630",
            "648",
            "6,032",
            "0.03×",
            "0.907",
            "0.899",
            "64.3%",
            "70.5%",
            "78.7%",
            "73.5%",
            "78.3%",
            "84.2%",
            "0.219",
            "LocalStudya2d6a6a8276176f8",
            "LocalStudy6f449086d666035d",
            "v7.0.0",
            "v6.3.1",
            "22q",
            "3q",
            "Fig. 5",
            "Fig. 6",
            "Fig. 7",
            "GSE303678",
            "0.774",
            "0.592",
            "0.0083",
            "Holm-adjusted P = 0.033",
            "Holm-adjusted P = 0.067",
            "Fig. 7E",
            "Fig. 8",
            "389,109",
            "296,737",
            "1.73",
            "Fig. 8B",
            "Fig. 8D",
            "Fig. 8E",
            "Fig. 8F,G",
            "Fig. 8H",
            "34 of 36",
            "0.893",
            "0.708",
            "0.935",
            "66.4",
            "22,182,464",
            "140,278",
            "138,710",
            "0.914",
            "0.989",
            "8,640 simulated mixtures",
            "HOXB13",
            "0.475",
            "GSE76270",
            "GSE58477",
            "EBF1",
            "4,796",
            "ZBTB7A",
            "0.0508",
            "33 factors",
        ):
            assert marker in words or marker in str(tables), (stem, marker)
        for n in platesrc.MAIN:
            assert f"Figure {n}. " in words
    with pdf.open(folder / (stem + ".pdf")) as doc:
        # Ignore margin line numbers and the footer where a paragraph spans pages.
        content = normalized(
            "".join(
                w[4]
                for p in doc
                for w in p.get_text("words")
                if not (stem == GB_NAME and w[2] < 72)
                and not (
                    w[1] > p.rect.height - 43
                    and w[4].isdigit()
                    and abs(0.5 * (w[0] + w[2] - p.rect.width)) < 12
                )
            )
        )
        lost = [s[:95] for s in paragraphs if len(s) > 80 and normalized(s) not in content]
        assert not lost, ("Check Word-to-PDF text preservation", len(lost), lost[:3])
    print(
        stem,
        receipt["pages"],
        "pages,",
        len(data["references"]),
        "references,",
        len(tables),
        "tables,",
        pics,
        "plates",
    )
    return receipt


def table_check():
    from journal_assets import WORKBOOK
    files = [TABLES / "Contents.txt", WORKBOOK, *platesrc.BOOKS, *[table(i) for i in range(1,13)]]
    for path in (GR/"Supplemental_Tables.zip", GB/"Additional file 2.zip"):
        with ZipFile(path) as archive:
            assert archive.namelist()==[f.name for f in files]
            for f in files:
                assert sha256(archive.read(f.name)).hexdigest()==checksum(f), f.name
    assert set(GB.glob("Additional file *.zip")) == {GB/"Additional file 2.zip"}
    print("Twelve figure tables and all four workbooks verified in both journal packages.")


def artwork():
    # PDF3's upload copy is downsampled. Compare its complete appearance with the retained master.
    def pixels(path):
        with pdf.open(path) as d:
            assert len(d) == 1
            page = d[0]
            p = page.get_pixmap(
                matrix=pdf.Matrix(1500 / page.rect.width, 1500 / page.rect.width), alpha=False
            )
            return np.frombuffer(p.samples, dtype=np.uint8).reshape(
                p.height, p.width, p.n
            ), page.get_text()

    for n in platesrc.MAIN:
        original = platesrc.artwork(n)
        assert checksum(GR / "Figures" / original.name) == checksum(original)
        gb = GB / "Figures" / original.name
        if n != 3:
            assert checksum(gb) == checksum(original)
        else:
            a, src = pixels(original)
            b, dst = pixels(gb)
            h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
            mae = np.abs(a[:h, :w].astype(float) - b[:h, :w]).mean()
            assert mae < 6 and abs(a.shape[0] - b.shape[0]) <= 1, mae
            assert len(set(src.split()) & set(dst.split())) / len(set(src.split())) > 0.94
            print("Figure 3 mean absolute pixel difference on a 0–255 scale", round(float(mae), 3))
    assert checksum(GB / "Additional file 1.pdf") == checksum(SUPPLEMENT)


def collect(target, inputs):
    """Keep all submitted pages intact. Use bookmarks to distinguish the source documents."""
    with pdf.open() as result:
        toc = []
        for title, source in inputs:
            with pdf.open(source) as doc:
                offset = len(result)
                toc.append([1, title, offset + 1])
                toc.extend(
                    [level + 1, text, num + offset] for level, text, num in doc.get_toc() if num > 0
                )
                result.insert_pdf(doc)
        result.set_toc(toc)
        result.set_metadata(
            dict(title=target.stem.replace("_", " "), author="Vinka Azócar Drápela and Carlos Farkas")
        )
        temp = target.with_suffix(".work.pdf")
        result.save(temp, garbage=3, deflate=True)
        pages = len(result)
    with pdf.open(temp) as doc:
        assert len(doc) == pages and doc.get_toc()
        assert all(len(page.get_text().strip()) > 10 for page in doc)
    temp.replace(target)
    return dict(pages=pages, sha256=checksum(target))


def main():
    gb = proof(GB, GB_NAME)
    gr = proof(GR, GR_NAME)
    appendix = proof(GR, "Supplemental_Text")
    artwork()
    table_check()
    supplemental = collect(
        GR / "Supplemental_Material.pdf",
        [("Supplemental text", GR / "Supplemental_Text.pdf"), ("Supplemental Figures 1–7", SUPPLEMENT)],
    )
    assert supplemental["pages"] == appendix["pages"] + 7
    review = collect(
        DOSSIERS / (GB_NAME + "_review.pdf"),
        [
            ("Genome Biology manuscript", GB / (GB_NAME + ".pdf")),
            *[(f"Figure {i}", platesrc.artwork(i)) for i in platesrc.MAIN],
            ("Additional file 1", SUPPLEMENT),
        ],
    )
    assert review["pages"] == gb["pages"] + len(platesrc.MAIN) + 7
    joint = collect(
        DOSSIERS / (GR_NAME + "_review.pdf"),
        [
            ("Genome Research manuscript", GR / (GR_NAME + ".pdf")),
            ("Supplemental material", GR / "Supplemental_Material.pdf"),
        ],
    )
    assert joint["pages"] == gr["pages"] + supplemental["pages"]
    for path in [PAPER / "OncoTracer_Bioinformatics.pdf", PAPER / "OncoTracer_Bioinformatics.docx"]:
        assert checksum(path) == checksum(BIO / path.name)
    for i in platesrc.MAIN:
        path = platesrc.artwork(i)
        assert checksum(path) == checksum(BIO / "Figures" / path.name)
    assert checksum(BIO / "Supplementary_Figures.pdf") == checksum(SUPPLEMENT)
    assert checksum(BIO / "Supplementary_Tables.zip") == checksum(GB / "Additional file 2.zip")
    bio = collect(
        DOSSIERS / "OncoTracer_Bioinformatics_review.pdf",
        [
            ("Graphical abstract", BIO / "Graphical_Abstract/OncoTracer_graphical_abstract.pdf"),
            ("Bioinformatics manuscript", BIO / "OncoTracer_Bioinformatics.pdf"),
            ("Supplementary figures", BIO / "Supplementary_Figures.pdf"),
        ],
    )
    checks = {
        str(p.relative_to(PAPER)): checksum(p)
        for folder in (GR, GB, BIO)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and not p.name.startswith(".")
    }
    state = dict(
        working_files=checks,
        bioinformatics=bio,
        genome_biology=review,
        genome_research=joint,
        supplemental=supplemental,
        source=checksum(PAPER / "OncoTracer_Bioinformatics.docx"),
    )
    (AUDIT / "journal_packages.json").write_text(json.dumps(state, indent=2) + "\n")
    print("Verified three reading copies and journal directories.")


if __name__ == "__main__":
    main()
