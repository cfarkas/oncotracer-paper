"""Create Genome Research review proofs with figures near their first citations."""

import csv
import json
import re
import subprocess
import unicodedata

from docx import Document
from docx.enum.section import WD_SECTION, WD_ORIENT
from docx.shared import Cm, Pt

from format_journals import Article, AUDIT, HERE, PY_PDF, PAPER, copy, embed_fonts, legend
from journal_assets import GB, GR, file_digest
from journal_references import SOURCES
from journal_review import CHECK

ARTICLE = HERE / "manuscript_sources/Genome_Research.md"
TITLE = ARTICLE.read_text().splitlines()[0].removeprefix("# ")
MASTER = PAPER / "OncoTracer_Bioinformatics.docx"


def publication_year(key):
    # Two different papers have the same first author and year.
    return str(SOURCES[key]["year"]) + (key[-1] if key.startswith("Assi") else "")


def author_year(key):
    entry = SOURCES[key]
    authors = [a.rsplit(" ", 1)[0] for a in entry["authors"]]
    short = " and ".join(authors) if len(authors) < 3 else authors[0] + " et al."
    return f"{short} {publication_year(key)}"


def order(key):
    v = SOURCES[key]
    family = unicodedata.normalize("NFKD", v["authors"][0]).encode("ascii", "ignore").lower()
    return family, publication_year(key), v["title"]


class GenomeResearch(Article):
    """Both proofs use the same analysis and citation records as the Genome Biology version."""

    def __init__(self, supplemental=False):
        super().__init__(Document(MASTER), True)
        self.supplemental = supplemental
        self.title = "Supplemental methods and results" if supplemental else TITLE
        self.doc.core_properties.title = self.title
        self.output = GR / (
            "Supplemental_Text.docx" if supplemental else "OncoTracer_Genome_Research.docx"
        )
        self.used = set()
        self.datasets = set()
        self.abstract = ""
        f = self.doc.styles["Normal"].paragraph_format
        f.line_spacing = 1.14 if supplemental else 1.17
        self.doc.styles["Normal"].font.size = Pt(11.5)
        self.doc.styles["LegendText"].font.size = Pt(10)
        self.doc.styles["Entry"].font.size = Pt(10.5)

    def cite(self, keys):
        papers = []
        for key in keys:
            record = SOURCES[key]
            if record["type"] == "data":
                self.datasets.add(key)
            elif record["type"] in ("website", "software"):
                papers.append(record["url"])
            else:
                self.used.add(key)
                papers.append(author_year(key))
        return "(" + "; ".join(papers) + ")" if papers else ""

    def bibliography(self):
        self.h("References" if not self.supplemental else "Supplemental references")
        for key in sorted(self.used, key=order):
            v = SOURCES[key]
            names = v["authors"]
            authors = ", ".join(names[:10]) + (", et al." if len(names) > 10 else ".")
            p = self.p(style="Entry")
            p.paragraph_format.keep_together = True
            p.paragraph_format.left_indent = Cm(0.65)
            p.paragraph_format.first_line_indent = Cm(-0.65)
            p.add_run(f"{authors} {publication_year(key)}. {v['title']}. ")
            p.add_run(v["journal"]).italic = True
            if v["journal"] in ("bioRxiv", "medRxiv"):
                p.add_run(" (preprint)")
            if v.get("volume"):
                p.add_run(" " + str(v["volume"])).bold = True
                if v.get("pages"):
                    p.add_run(": " + str(v["pages"]).replace("-", "–"))
            p.add_run(". doi:" + v["doi"] if "doi" in v else ". " + v["url"])

    def caption(self, number):
        title, body = legend(number, True)
        body = body.replace("Supplementary", "Supplemental")
        p = self.p(style="LegendText")
        p.add_run(title).bold = True
        p.add_run(body)
        p.paragraph_format.keep_together = True
        self.figures[number] = title + body

    def restore_text_page(self):
        # A dedicated figure page can be taller or wider than the adjacent manuscript pages.
        sec = self.doc.add_section(WD_SECTION.NEW_PAGE)
        sec.orientation = WD_ORIENT.PORTRAIT
        sec.page_width, sec.page_height = Cm(21), Cm(29.7)
        sec.top_margin = sec.bottom_margin = Cm(2.05)
        sec.left_margin = sec.right_margin = Cm(2.2)
        sec.footer_distance = Cm(1.02)

    def front(self):
        self.p(self.title, "PaperTitle")
        if self.supplemental:
            self.p(TITLE, "Authors")
        self.p("Vinka Azócar Drápela¹˒² and Carlos Farkas²", "Authors")
        if not self.supplemental:
            self.p("¹ " + copy.ADMIN + ".", "Affiliation")
            self.p("² " + copy.LAB + ".", "Affiliation")
            self.p("Correspondence (provisional)    Carlos Farkas, LocalContact78ae6a191da572eb", "Affiliation")
            self.p("Running title    Methylation in low-pass nanopore genomes", "Affiliation")
            self.p(
                "Keywords    DNA methylation, nanopore sequencing, cell composition, transcription factor motifs, leukemia",
                "Affiliation",
            )

    def software(self):
        self.h("Software availability", 2)
        self.p(copy.COHORT_REFERENCE)
        self.p(
            "OncoTracer v6.3.1 produced the primary profiles. The compare-cna command in v7.0.0 produced "
            "the secondary comparison with blood controls. The original event counts were retained. "
            "Source code and versioned executables are available at https://github.com/cfarkas/oncotracer/releases. "
            "The secondary comparison used the container carlosfarkas/oncotracer:7.0.0."
        )

    def declarations(self):
        self.h("Data access")
        self.p(
            "Public reference and replication series are listed in Supplemental Methods with their "
            "accessions. The table archive contains Supplemental Tables 1–12 and source workbooks for Figures 7 and 8 and Supplemental Figure 7. The responsible institution "
            "holds the study sequences and clinical records. A controlled-access accession or a secure "
            "reviewer link for the newly generated human data remains to be provided."
        )
        self.h("Competing interest statement")
        self.p(copy.INTERESTS)
        self.h("Acknowledgments")
        self.p(copy.FUNDING)
        p = self.p()
        p.add_run("Author contributions. ").italic = True
        p.add_run(copy.ROLES)

    def main_text(self):
        # Panel 6F has different denominators for the membrane and nuclear stains.
        article = ARTICLE.read_text()
        with (PAPER / "Fig6/source_data/marrow_intensity.tsv").open() as f:
            measurements = list(csv.DictReader(f, delimiter="\t"))
        for row in measurements:
            key = row["marker"]
            if key == "ZEB2":
                key += "-" + row["series"].split("-")[0]
            count = f"{row['high_n']} of {row['n']} ({float(row['high_pct']):.1f}%)"
            assert "{" + key + "}" in article
            article = article.replace("{" + key + "}", count)
        paragraphs = article.strip().split("\n\n")
        self.front()
        for i, block in enumerate(paragraphs[1:], 1):
            if block.startswith("### "):
                self.h(block[4:], 2)
            elif block.startswith("## "):
                self.h(block[3:])
            elif block.startswith("@figure "):
                n = int(block.split()[1])
                assert f"Fig. {n}" in "\n".join(paragraphs[:i])
                self.plate(n)
                if not paragraphs[i + 1].startswith("@figure "):
                    self.restore_text_page()
            elif block.startswith("@table "):
                n = int(block.split()[1])
                assert f"Table {n}" in "\n".join(paragraphs[:i])
                self.table(n)
            elif block == "@ethics":
                self.h("Ethics and consent", 2)
                self.p(copy.ETHICS + " " + copy.PUBLICATION)
                self.h("Use of language models", 2)
                self.p(copy.AI)
            elif block == "@software":
                self.software()
            elif block == "@declarations":
                self.declarations()
            else:
                assert not block.startswith("@")
                if paragraphs[i - 1] == "## Abstract":
                    self.abstract = block
                self.p(re.sub(r"\[([a-zA-Z0-9, ]+)\]", lambda m: self.cite(m[1].split(", ")), block))
        assert 0 < len(self.abstract.split()) <= 250
        self.bibliography()

    def extended_text(self):
        self.front()
        self.p(
            "This file gives the complete methods, numerical results and sensitivity analyses for "
            "Figures 1–8 and Supplemental Figures 1–7. Tables 1 and 2 appear in the main article. "
            "The table archive includes an index, Supplemental Tables 1–12 and source data for Figures 7 and 8 and Supplemental Figure 7."
        )
        # Reuse the detailed paragraphs after editorial corrections and preserve all numeric measurements.
        source = GB / "OncoTracer_Genome_Biology.docx"
        self.source_sha256 = file_digest(source).hex()
        src = Document(source)
        keys = json.loads((AUDIT / "OncoTracer_Genome_Biology_structure.json").read_text())["references"]
        blocks = {}
        current = ""
        for p in src.paragraphs:
            if p.style.name == "Heading 1":
                current = p.text
                blocks[current] = []
            elif current:
                blocks[current].append(p)
        for section in ("Methods", "Results"):
            self.h("Supplemental " + section.lower())
            for p in blocks[section]:
                s = p.text.strip()
                if (
                    not s
                    or p.style.name == "LegendText"
                    or s.startswith("Supplementary Figures 1–7 accompany")
                ):
                    continue
                if p.style.name == "Heading 2":
                    self.h(s, 2)
                    continue
                s = re.sub(
                    r"\[([0-9, ]+)\]",
                    lambda m: self.cite([keys[int(t) - 1] for t in m[1].split(",")]),
                    s,
                )
                s = re.sub(r"([A-Z][\w-]+(?: [A-Z])? et al\.) \(\1 (\d{4})\)", r"\1 (\2)", s)
                s = s.replace(
                    "((Nordlund et al. 2013), their supplementary file 2)",
                    "(Nordlund et al. 2013, Supplemental File 2)",
                )
                s = s.replace("Tian Y et al. (Tian et al. 2026)", "Tian et al. (2026)")
                s = re.sub(r", \((https?://[^)]+)\)\)", r", \1)", s)
                s = re.sub(r" +([.,)])", r"\1", s)
                s = re.sub(r" {2,}", " ", s)
                self.p(s.replace("Supplementary", "Supplemental"))
        self.h("Public data sources")
        for key in sorted(self.datasets):
            rec = SOURCES[key]
            p = self.p(style="Entry")
            p.paragraph_format.keep_together = True
            p.add_run(key + ". ").bold = True
            p.add_run(
                rec["title"] + ". " + ("https://doi.org/" + rec["doi"] if "doi" in rec else rec["url"])
            )
        self.bibliography()

    def export(self):
        (self.extended_text if self.supplemental else self.main_text)()
        from human_genes import format_symbols
        format_symbols(self.doc)
        self.doc.save(self.output)
        embed_fonts(self.output)
        meta = dict(
            title=self.title,
            abstract_words=len(self.abstract.split()),
            references=sorted(self.used, key=order),
            datasets=sorted(self.datasets),
            captions=self.figures,
            alt={},
        )
        if self.supplemental:
            meta["source_sha256"] = self.source_sha256
        (AUDIT / (self.output.stem + "_structure.json")).write_text(
            json.dumps(meta, indent=2, ensure_ascii=False)
        )
        print(
            self.output.name,
            meta["abstract_words"],
            "abstract words,",
            len(self.used),
            "references",
            flush=True,
        )
        subprocess.run([PY_PDF, HERE / "journal_pdf.py", self.output], check=True)


def checklist():
    (GR / "Author_review.txt").write_text(
        CHECK
        + """
Genome Research
The proposed category is Research. The initial PDF includes editable-source tables and eight full figures near their first citations. The Word file contains the same legends and inline artwork. Supplemental_Material.pdf combines the full methods and results with the seven supplemental figures. The table index accompanies 12 CSVs, the table workbook and separate workbooks for Figures 7 and 8 and Supplementary Figure 7 in Supplemental_Tables.zip. Supplemental_Text.docx is the editable source. Do not submit duplicate files.

Finalize controlled data access and reviewer links before submission. Prepare a cover letter addressing significance, data deposits, nomenclature, language-model use and permissions. Check production length, artwork dimensions and print colors. Manuscript proof pages are not typeset journal pages.

https://genome.cshlp.org/ifora_overview
https://genome.cshlp.org/ifora_mssubmission
https://genome.cshlp.org/ifora_weblinks
https://genome.cshlp.org/ifora_Artificial
"""
    )


if __name__ == "__main__":
    import sys

    checklist()
    if "--main" not in sys.argv:
        GenomeResearch(True).export()
    if "--supplement" not in sys.argv:
        GenomeResearch().export()
