"""Produce NAR and Genome Biology research manuscripts from a common, checked analysis."""

import io
import json
from pathlib import Path
import publication_figures as platesrc
import re
import subprocess
import sys
from uuid import UUID, uuid5, NAMESPACE_URL
from zipfile import ZipFile, ZIP_DEFLATED

from docx import Document
from docx.enum.section import WD_SECTION, WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.enum.style import WD_STYLE_TYPE
from docx.shared import Cm, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from lxml import etree as ET
from pypdf import PdfReader

from journal_assets import PAPER, GB, NAR
from journal_references import References, SOURCES
import journal_text as copy

HERE = Path(__file__).resolve().parent
AUDIT = PAPER / "run_settings/paper_code_review"
PY_PDF = "LocalDisk66e19dbc80814b23/anaconda3/envs/lazyslide311/bin/python"
SECTIONS = ("1 Introduction", "2 System and methods", "3 Results", "4 Discussion")
BLACK = RGBColor(0, 0, 0)


def element(tag, **attributes):
    e = OxmlElement("w:" + tag)
    for key, value in attributes.items():
        e.set(qn("w:" + key), str(value))
    return e


def embed_fonts(path):
    """Embed the redistributable Liberation families using Word's obfuscated font format."""
    with ZipFile(path) as z:
        parts = {name: z.read(name) for name in z.namelist()}
    root = ET.fromstring(parts["word/fontTable.xml"])
    mime = ET.fromstring(parts["[Content_Types].xml"])
    ET.SubElement(
        mime,
        ET.QName(mime.nsmap[None], "Default"),
        Extension="odttf",
        ContentType="application/vnd.openxmlformats-officedocument.obfuscatedFont",
    )
    ns = "http://schemas.openxmlformats.org/package/2006/relationships"
    rels = ET.Element(ET.QName(ns, "Relationships"), nsmap={None: ns})
    for family in ("Liberation Serif", "Liberation Sans"):
        found = next((x for x in root if x.get(qn("w:name")) == family), None)
        if found is None:
            found = element("font", name=family)
            root.append(found)
        for style in ("Regular", "Bold", "Italic", "BoldItalic"):
            base = family.replace(" ", "") + "-" + style
            buf = bytearray(Path("/usr/share/fonts/truetype/liberation/" + base + ".ttf").read_bytes())
            key = "{" + str(uuid5(NAMESPACE_URL, base)).upper() + "}"
            mask = UUID(key).bytes[::-1]
            for pos in range(32):
                buf[pos] ^= mask[pos % 16]
            name = f"fonts/{base}.odttf"
            parts["word/" + name] = bytes(buf)
            rid = "rId" + str(len(rels) + 1)
            ET.SubElement(
                rels,
                ET.QName(ns, "Relationship"),
                Id=rid,
                Target=name,
                Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/font",
            )
            embed = element("embed" + style, fontKey=key, subsetted="0")
            embed.set(qn("r:id"), rid)
            found.append(embed)
    for name, nodes in (
        ("word/fontTable.xml", root),
        ("word/_rels/fontTable.xml.rels", rels),
        ("[Content_Types].xml", mime),
    ):
        parts[name] = ET.tostring(nodes, encoding="UTF-8", xml_declaration=True, standalone=True)
    with ZipFile(path, "w", ZIP_DEFLATED) as out:
        for name, data in parts.items():
            out.writestr(name, data)


def sections(source):
    blocks = {label: [] for label in SECTIONS}
    label = ""
    for p in source.paragraphs:
        text = p.text.strip()
        if text == "Data availability":
            break
        if p.style.name == "Heading 1":
            label = text
        elif label in blocks and text:
            blocks[label].append((p.style.name, text))
    assert all(blocks.values()) and len(source.tables) == 2
    return blocks


def legend(number, nar):
    raw = platesrc.caption(number).read_text().strip()
    prefix = f"Figure {number}. "
    assert raw.startswith(prefix)
    title, body = re.split(r"\.\s+", raw.removeprefix(prefix), maxsplit=1)
    if not nar and number == 5:
        # Keep the study groups, denominators and testing families in the
        # shorter journal legend. Reuse the full text for panels I and J.
        _, tail = body.split("(I) ", 1)
        body = (
            "(A, B) Coverage and variants at predicted motifs. B shows log₁₀(count + 1). "
            "(C, D) Chromosome profiles and 100-bp bins in leukemia (9 patients) and central nervous system "
            "(CNS) tumors (10). In D, 630/648 significant center–flank contrasts (5mC + 5hmC, 16 participants) replicated in 38 independent leukemias (teal, same direction and q < 0.05). "
            "(E) Mean 5-methylcytosine (5mC) for the three lowest permutation P values per comparison "
            "among 754 motifs. Controls (7), acute lymphoblastic leukemia (ALL, 6), acute myeloid leukemia "
            "(AML, 3) and CNS tumors differ in tissue and cell composition. None of 6,032 tests passed "
            "Benjamini–Hochberg correction. (F) One read per covered participant at the leading ALL and "
            "CNS motifs (gold). Sites were selected by coverage. (G) Median 5mC and 5-hydroxymethylcytosine "
            "at motif centers. C and G use two-sided label permutations with Benjamini–Hochberg correction "
            "across two and 80 tests, respectively. Asterisks indicate q < 0.05. "
            "(H) Mean modification in flanking DNA minus motif centers across 14 motifs selected in "
            "GSE280090 (11 B-lineage ALL, 25 AML). Points represent individuals and lines show group means. "
            "Exact two-sided tests permuted participant labels. Discovery P is nominal after motif selection. No individual motif passed correction locally. "
            "(I) " + tail
        )
    if not nar and number == 6:
        title = "Acute myeloid leukemia (A–F) and a central nervous system tumor (G–K)"
    if not nar and number == 7:
        # The source workbook is identified immediately below the last legend.
        body = body.removesuffix(" Figure 7 source data accompany the supplementary tables.")
        head, rest = body.split("(E) ", 1)
        _, tail = rest.split("(F) ", 1)
        body = (
            head + "(E) Switch frequencies relative to random ordering at fixed modification count. "
            "Δ compares mean blood scores for three leukemia cases and seven controls. Exact permutation "
            "P values use Holm correction. Two-switch points represent participants and bars show means. "
            "Marrow cases are descriptive. (F) " + tail
        )
    if not nar:
        assert len(title.split()) <= 15 and len(body.split()) <= 300, (number, len(body.split()))
    if number == 8:
        # Avoid stretching short lines between successive panel descriptions.
        body = " ".join(body.split())
    return prefix + title + ". ", body


class Article:
    def __init__(self, source, nar):
        self.source, self.nar = source, nar
        self.blocks = sections(source)
        self.ref = References(nar)
        self.output = NAR / "OncoTracer_NAR.docx" if nar else GB / "OncoTracer_Genome_Biology.docx"
        self.doc = d = Document()
        self.title = copy.NAR_TITLE if nar else copy.GB_TITLE
        d.core_properties.title = self.title
        d.core_properties.author = "Vinka Azócar Drápela and Carlos Farkas"
        d.core_properties.subject = "Research article · author review"
        d.core_properties.comments = ""
        self.format_page()
        self.abstract = copy.NAR_ABSTRACT if nar else " ".join(copy.GB_ABSTRACT.values())
        assert len(self.abstract.split()) <= (200 if nar else 250)
        self.figures = {}

    def style(self, name, size, bold=False, sans=False, left=False, before=0, after=5):
        styles = self.doc.styles
        s = styles[name] if name in styles else styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        if name != "Normal":
            s.base_style = styles["Normal"]
        s.font.name = "Liberation Sans" if sans else "Liberation Serif"
        s.font.size, s.font.bold, s.font.color.rgb = Pt(size), bold, BLACK
        r = s.element.get_or_add_rPr().rFonts
        for item in list(r.attrib):
            if item.lower().endswith("theme"):
                del r.attrib[item]
        f = s.paragraph_format
        f.space_before, f.space_after = Pt(before), Pt(after)
        f.alignment = Align.LEFT if left else Align.JUSTIFY
        f.line_spacing = 1.0 if self.nar else 2.0
        f.widow_control = True
        if name.startswith("Heading") or name in ("PaperTitle", "Authors"):
            f.keep_with_next = True
            f.keep_together = True
        return s

    def format_page(self):
        d = self.doc
        sec = d.sections[0]
        sec.page_width, sec.page_height = Cm(21), Cm(29.7)
        sec.left_margin = Cm(2.2 if self.nar else 2.65)
        sec.right_margin = Cm(2.2)
        sec.top_margin = sec.bottom_margin = Cm(2.05)
        sec.footer_distance = Cm(1.02)
        sec._sectPr.find(qn("w:cols")).set(qn("w:num"), "1")
        if self.nar:
            d.settings.element.append(element("embedTrueTypeFonts"))
        else:
            lines = element("lnNumType", start=0, countBy=1, restart="continuous", distance=350)
            sec._sectPr.insert_element_before(lines, "w:pgNumType", "w:cols")
        self.style("Normal", 11.5 if self.nar else 12, after=5 if self.nar else 3)
        self.style("PaperTitle", 18 if self.nar else 17, True, True, True, after=7)
        self.style("Authors", 12, True, left=True)
        self.style("Affiliation", 10.5 if self.nar else 11, left=True)
        self.style("Heading 1", 14, True, True, True, 11, 4)
        self.style("Heading 2", 11.5, True, True, True, 8, 3)
        self.style("TableText", 9.5, sans=True, left=True, after=1)
        self.style("LegendText", 9.5 if self.nar else 11, before=3, after=2)
        self.style("Entry", 10 if self.nar else 11, left=True, after=4)
        self.style("Term", 10.5, left=True, after=1)
        self.style("Layout", 1, left=True, after=0)
        foot = sec.footer.paragraphs[0]
        foot.alignment = Align.CENTER
        foot.paragraph_format.space_before = foot.paragraph_format.space_after = Pt(0)
        foot.paragraph_format.line_spacing = 1.0
        foot._p.get_or_add_pPr().append(element("suppressLineNumbers"))
        r = foot.add_run()
        r.font.name, r.font.size = "Liberation Serif", Pt(10)
        r._r.append(element("fldChar", fldCharType="begin"))
        command = element("instrText")
        command.text = " PAGE "
        r._r.append(command)
        r._r.append(element("fldChar", fldCharType="end"))

    def p(self, text="", style="Normal"):
        return self.doc.add_paragraph(text, style=style)

    def h(self, title, level=1):
        return self.p(title, "Heading " + str(level))

    def front(self):
        self.p(self.title, "PaperTitle")
        self.p("Vinka Azócar Drápela¹˒² and Carlos Farkas²", "Authors")
        self.p("¹ " + copy.ADMIN + ". Correspondence address as for affiliation 2.", "Affiliation")
        self.p("² " + copy.LAB + ".", "Affiliation")
        if not self.nar:
            self.p("Vinka Azócar Drápela  ·  LocalContactfd984072327c6efa", "Affiliation")
        self.p("Corresponding author (provisional)  ·  Carlos Farkas, LocalContact78ae6a191da572eb", "Affiliation")
        self.h("Abstract")
        if self.nar:
            self.p(self.abstract)
        else:
            for heading, paragraph in copy.GB_ABSTRACT.items():
                self.h(heading, 2)
                self.p(paragraph)
            self.h("Keywords")
            self.p(copy.KEYWORDS)

    def table(self, number):
        src = self.source.tables[number - 1]
        if number == 1:
            title = "Cell detection and fraction error across blood mixture benchmarks."
            note = (
                "Each estimator was evaluated on the same mixtures within each set. Error is mean total "
                "variation in percentage points (pp). SM-NNLS uses stable-marker nonnegative least squares."
            )
        else:
            title = "Class-balanced prediction in additional cellular specimens."
            note = (
                "Each entry gives leukemia/control counts and the gain in bits with the fitted model held "
                "fixed. A dash indicates that the test set contained only one class."
            )
        cap = self.p(style="LegendText")
        cap.add_run(f"Table {number}. {title} ").bold = True
        cap.add_run(note)
        cap.paragraph_format.keep_together = cap.paragraph_format.keep_with_next = True
        t = self.doc.add_table(rows=len(src.rows), cols=len(src.columns))
        t.autofit = False
        widths = [4.1, 4.9, 3.25, 3.7] if number == 1 else [7.0, 4.4, 4.55]
        for col, width in zip(t.columns, widths):
            col.width = Cm(width)
        for i, row in enumerate(t.rows):
            props = row._tr.get_or_add_trPr()
            props.append(element("cantSplit"))
            if i == 0:
                props.append(element("tblHeader"))
            for j, cell in enumerate(row.cells):
                cell.width = Cm(widths[j])
                borders = element("tcBorders")
                thick = i in (0, len(src.rows) - 1)
                if i == 0:
                    borders.append(element("top", val="single", sz="9", color="151515"))
                borders.append(
                    element(
                        "bottom",
                        val="single",
                        sz="8" if thick else "3",
                        color="151515" if thick else "DADADA",
                    )
                )
                cell._tc.get_or_add_tcPr().append(borders)
                p = cell.paragraphs[0]
                p.style = "TableText"
                if j >= (2 if number == 1 else 1):
                    p.alignment = Align.RIGHT
                p.add_run(src.cell(i, j).text).bold = i == 0
                p.paragraph_format.keep_with_next = i < len(src.rows) - 1

    def methods_start(self):
        self.h("Study design and specimens", 2)
        self.p(copy.STUDY)
        if self.nar:
            self.p(copy.ETHICS)
            self.p(copy.PUBLICATION)
            self.h("Reagents", 2)
            self.p(copy.REAGENTS)
            self.h("Biological resources", 2)
            self.p(copy.RESOURCES)
            self.h("Programs, algorithms and data sources", 2)
            self.p(self.software())
            self.p(
                "The accession identifiers in the text link to the reference profiles and external test "
                "cohorts. Supplementary Tables 1–12 document the analyses in Figures 1–6 and Supplementary "
                "Figures 1–6. Separate workbooks document Figures 7 and 8 and Supplementary Figure 7."
            )
        else:
            self.p(copy.REAGENTS)
        self.h("Statistical analyses", 2)
        self.p(copy.STATISTICS)

    def software(self):
        def link(version):
            return "(" + SOURCES[version]["url"] + ")" if self.nar else self.ref.cite(version)

        versions = (
            f"Primary analyses used OncoTracer v6.3.1 {link('6.3.1')}. The separate comparison of "
            f"regional read depth against controls used OncoTracer v7.0.0 {link('7.0.0')}. "
            "The secondary analysis preserved the original event counts. "
        )
        cohort = copy.COHORT_REFERENCE.replace(copy.COHORT_LINK, link("cohort-v1"))
        return versions + cohort.replace("at " + copy.PAPER_URL, link("paper-scripts"))

    def body(self, idx):
        title = (
            ["Introduction", "Materials and methods", "Results", "Discussion"]
            if self.nar
            else ["Background", "Methods", "Results", "Discussion"]
        )[idx]
        self.h(title)
        if idx == 1:
            self.methods_start()
        if idx == 2 and not self.nar:
            self.p(copy.GB_COHORT)
            self.p(
                "Supplementary Figures 1–7 accompany the eight main figures (Additional file 1). "
                "Supplementary Tables 1–5 support Figures 1–5 and Table 6 supports Figure 6. Tables 7–12 cover "
                "Supplementary Figures 1–6. Additional file 2 also contains workbooks for Figures 7 and 8 and Supplementary Figure 7."
            )
        for style, raw in self.blocks[SECTIONS[idx]]:
            if style.startswith("Heading"):
                sub = re.sub(r"^\d+\.\d+\s+", "", raw)
                self.h(sub, 2)
                if raw.startswith("3.2 ") and not self.nar:
                    self.p(copy.GB_MODELS)
                continue
            if raw.startswith("Table "):
                self.table(int(raw[6]))
                continue
            s = raw.replace(
                "Steinicke et al. (2025), Supplementary Table 11",
                "the clinical annotations in Supplementary Table 11 of Steinicke et al. (2025)",
            )
            s = s.replace("GEO series", "Gene Expression Omnibus (GEO) series")
            s = s.replace("in This Study", "in the local series")
            s = s.replace(
                "The evidentiary question differs for tumor-only candidate variants: recurrence in reads does not establish that an alteration arose in the tumor. Nanopore methylation provides another observable on the same molecules.",
                "Repeated observations of a variant in a tumor sample cannot establish whether it arose in the tumor or was inherited. Nanopore sequencing also records methylation on the same DNA molecules.",
            )
            s = s.replace(
                "Here the application is sparse patient sequencing: a useful estimator must recover both the presence of a type and its relative contribution under uneven coverage.",
                "Uneven coverage makes it difficult both to detect a cell type and to estimate its relative contribution.",
            )
            s = s.replace(
                "Overlapping mates counted once; conflicting mates were excluded.",
                "We counted overlapping mates once and excluded conflicting mates.",
            )
            s = s.replace(
                "matched the reference chemistry; unmapped", "matched the reference chemistry. Unmapped"
            )
            s = s.replace(
                "Repeated synthetic mixtures increase the precision of an estimate under a given atlas; they do not establish transfer to new brain donors.",
                "Repeated synthetic mixtures measure precision within an atlas. Transfer to new brain donors remains untested.",
            )
            s = s.replace(
                "95% CI 6.84 to 20.29; raw two-sided P = 0.00164; Supplementary Table 4",
                "95% confidence interval 6.84 to 20.29, raw two-sided P = 0.00164, Supplementary Table 4",
            )
            s = s.replace(
                "we compared CNS tissue, ALL and AML pairwise",
                "we compared CNS tissue, ALL and acute myeloid leukemia (AML) pairwise",
            )
            if not self.nar:
                s = s.replace("CTCF (MA0139.1,", "CCCTC-binding factor (CTCF, MA0139.1,")
                s = s.replace("37.9 pp for B-ALL", "37.9 pp for B-lineage ALL (B-ALL)")
                s = s.replace(
                    "correctly (AUC 0.952)",
                    "correctly (area under the receiver operating characteristic curve, AUC 0.952)",
                )
                s = s.replace(
                    "All 16 coverage patterns supported depths up to 0.03×.",
                    "For the depth analysis, we used the observed coverage patterns of all 16 blood and marrow libraries. Each supported depths up to 0.03×.",
                )
                s = s.replace(
                    "For the CNS cohorts, a depth-weighted",
                    "We analyzed brain DNA with two independent references, the seven cell types of Tian and colleagues and the 38 states of Zhou and colleagues. A depth-weighted",
                )
            if raw.startswith("The bulk VAE detected"):
                self.comparator()
            s = s.replace("GELU activations", "Gaussian error linear unit activations")
            s = s.replace("SiLU activations", "sigmoid linear unit activations")
            s = s.replace("bulk VAE detected", "bulk variational autoencoder detected")
            s = s.replace(
                "Independent coding-SNV review",
                "Independent review of coding single-nucleotide variants (SNVs)",
            )
            s = s.replace("QC-failed alignments", "alignments that failed quality control")
            s = s.replace(
                "VUS count showed", "The count of variants of uncertain significance (VUS) showed"
            )
            s = s.replace(
                "EB50 averages two models for each type: a supervised encoder–decoder (ED) and a Bayesian read mixture (BRM).",
                "For each type, EB50 averages the estimates of a supervised encoder–decoder (ED) and a Bayesian read mixture (BRM).",
            )
            s = (
                s.replace("favoured", "favored")
                .replace("favour ", "favor ")
                .replace("tumour ", "tumor ")
            )
            if raw.startswith("Ten Illumina and 16 Nanopore"):
                s += " Table 2 gives the results for the additional specimens."
            if raw.startswith("With a known and predicted fraction threshold"):
                s += " Table 1 compares detection with quantitative fraction error."
            if raw.startswith("We retained the original OncoTracer") and not self.nar:
                s = s.replace("v6.3.1", "v6.3.1 " + self.ref.cite("6.3.1"))
                s = s.replace("v7.0.0", "v7.0.0 " + self.ref.cite("7.0.0"))
            self.p(self.ref.convert(s))
        if idx == 0:
            self.p(
                self.ref.convert(
                    "Experiments in primary human tissues have compared methylation calls across nanopore "
                    "chemistries (Genner et al. 2025). Where many molecules cover the same interval, "
                    "PoreMeth2 measures both mean methylation and the diversity of patterns across molecules "
                    "(Mattei et al. 2025). Shallow sequencing often yields only one molecule at a given site. "
                    "Published classifiers can assign brain tumors and acute leukemias from sparse methylation "
                    "profiles (Brändl et al. 2025, Steinicke et al. 2025). We evaluated how the information "
                    "retained at low coverage depends on the scale of measurement, from individual sites to "
                    "regulatory sequences and cell populations."
                )
            )
        if idx == 1:
            self.h("Use of language models", 2)
            self.p(copy.AI)
        if idx == 3:
            self.p(
                self.ref.convert(
                    "Published benchmarks have evaluated sequencing workflows against independently measured "
                    "methylation levels (Lin et al. 2025), cell mixtures of known composition (Amblard et al. 2025) "
                    "and well-characterized variant reference sets (Eveleigh et al. 2026). Our external leukemia "
                    "series tests the reproducibility of sequence-associated methylation. Establishing absolute "
                    "cell fraction accuracy requires independently measured proportions from the same specimens. "
                    "These two validation questions require different reference measurements."
                )
            )

    def comparator(self):
        # Keep the independent choice and the six-donor evaluation distinct, even if the ranking changes.
        groups = {
            (r.cells[0].text, r.cells[1].text): [c.text for c in r.cells[2:]]
            for r in self.source.tables[0].rows[1:]
        }
        select, baseline = groups["Selection", "EB50"], groups["Selection", "SM-NNLS"]
        final, simple = groups["Reserved", "EB50"], groups["Reserved", "SM-NNLS"]
        assert float(select[0]) > float(baseline[0])
        assert float(simple[0]) > float(final[0]) and float(simple[1]) < float(final[1])
        self.p(
            f"EB50 had the higher macro F1 in the study used for selection ({select[0]} versus "
            f"{baseline[0]} for SM-NNLS). The ranking reversed in the six held-out donors. SM-NNLS "
            f"achieved a macro F1 of {simple[0]} and a mean fraction error of {simple[1]} percentage "
            f"points, compared with {final[0]} and {final[1]} for EB50. We retained the original choice "
            "to keep the final evaluation separate from model selection."
        )

    def endmatter(self):
        data = (
            "Additional file 2 contains Supplementary Tables 1–12 and source workbooks for Figures 7 and 8 and Supplementary Figure 7. "
            "Public datasets are identified in the text and Supplementary Tables 5, 9 and 12. The responsible institution holds the clinical "
            "registry and participant-level sequencing data. The institutional process for controlled access "
            "requires confirmation."
        )
        if self.nar:
            self.h("Data availability")
            self.p(data)
            self.h("Supplementary data")
            self.p("Supplementary Data are available at NAR Online.")
            for header, body in [
                (
                    "Acknowledgements",
                    "The use of language models is described in Materials and methods.",
                ),
                ("Author contributions", copy.ROLES),
                ("Funding", copy.FUNDING),
                ("Conflict of interest", copy.INTERESTS),
            ]:
                self.h(header)
                self.p(body)
        else:
            self.h("Abbreviations")
            for name, definition in copy.ABBREVIATIONS:
                line = self.p(style="Term")
                line.add_run(name + "    ").bold = True
                line.add_run(definition)
            self.h("Declarations")
            for header, body in [
                ("Ethics approval and consent to participate", copy.ETHICS),
                ("Consent for publication", copy.PUBLICATION),
                ("Availability of data and materials", self.software() + " " + data),
                ("Competing interests", copy.INTERESTS),
                ("Funding", copy.FUNDING),
                ("Authors’ contributions", copy.ROLES),
                ("Acknowledgements", "The use of language models is described in Methods."),
            ]:
                self.h(header, 2)
                self.p(body)
        self.h("References")
        for n, entry in enumerate(self.ref.entries(), 1):
            p = self.p(f"{n}.\t{entry}", "Entry")
            p.paragraph_format.left_indent = Cm(0.79)
            p.paragraph_format.first_line_indent = Cm(-0.79)
            p.paragraph_format.tab_stops.add_tab_stop(Cm(0.79))
            p.paragraph_format.keep_together = True
        if not self.nar:
            self.h("Figure legends")
            for n in platesrc.MAIN:
                self.caption(n)
            self.h("Additional files")
            items = [
                (
                    "PDF",
                    "Supplementary Figures 1–7",
                    "Variant evidence, model performance, depth and assay comparisons.",
                ),
                (
                    "ZIP",
                    "Supplementary Tables 1–12 and figure source data",
                    "Twelve tables in Excel and CSV and workbooks for Figures 7 and 8 and Supplementary Figure 7.",
                ),
            ]
            for i, (ext, header, descr) in enumerate(items, 1):
                self.h(f"Additional file {i} ({ext}). {header}", 2)
                self.p(descr)

    def caption(self, number):
        title, body = legend(number, self.nar)
        p = self.p(style="LegendText")
        p.add_run(title).bold = True
        p.add_run(body)
        # Keep short legends on a single page in the line-numbered manuscript.
        p.paragraph_format.keep_together = True
        if self.nar:
            p.paragraph_format.keep_with_next = True
            alt = self.p(style="LegendText")
            alt.add_run("Alt text: ").bold = True
            alt.add_run(copy.ALT[number])
            alt.paragraph_format.keep_together = True
        self.figures[number] = title + body

    def plate(self, number):
        sec = self.doc.add_section(WD_SECTION.NEW_PAGE)
        size = {
            1: (30.0, 27.6),
            2: (24.4, 33.0),
            3: (27.8, 41.0),
            4: (27.8, 41.0),
            5: (28.4, 45.1),
            6: (28.4, 45.1),
            7: (28.4, 45.1),
            8: (31.9, 50.2),
        }
        w, h = size[number]
        sec.orientation = WD_ORIENT.LANDSCAPE if w > h else WD_ORIENT.PORTRAIT
        sec.page_width, sec.page_height = Cm(w), Cm(h)
        sec.left_margin = sec.right_margin = Cm(1.15)
        sec.top_margin = sec.bottom_margin = Cm(1.1)
        sec.footer_distance = Cm(0.47)
        path = self.output.parent / f"Figures/Figure_{number}.pdf"
        box = PdfReader(path).pages[0].mediabox
        reserve = {1: 5.0, 2: 4.5, 3: 5.2, 4: 6.3, 5: 7.6, 6: 8.2, 7: 5.9, 8: 7.0}[number]
        width = min(w - 2.35, (h - 2.2 - reserve) * float(box.width / box.height))
        if number == 8:
            # Preserve the print width of B–H when the schematic is shorter.
            width = min(width, 27.36905)
        png = subprocess.check_output(
            ["pdftocairo", "-singlefile", "-png", "-scale-to-x", "3600", "-scale-to-y", "-1", path, "-"]
        )
        p = self.p(style="Layout")
        p.alignment = Align.CENTER
        p.paragraph_format.keep_with_next = True
        pic = p.add_run().add_picture(io.BytesIO(png), width=Cm(width))
        pic._inline.docPr.set("descr", copy.ALT[number])
        self.caption(number)

    def render(self):
        self.front()
        for i in [0, 1, 2, 3] if self.nar else [0, 2, 3, 1]:
            if not self.nar and i == 1:
                self.h("Conclusions")
                self.p(copy.CONCLUSIONS)
            self.body(i)
        self.endmatter()
        if self.nar:
            for n in platesrc.MAIN:
                self.plate(n)
        from human_genes import format_symbols
        format_symbols(self.doc)
        self.doc.save(self.output)
        if self.nar:
            embed_fonts(self.output)
        detail = dict(
            abstract_words=len(self.abstract.split()),
            references=self.ref.keys,
            captions=self.figures,
            alt=copy.ALT if self.nar else {},
            title=self.title,
        )
        (AUDIT / (self.output.stem + "_structure.json")).write_text(
            json.dumps(detail, indent=2, ensure_ascii=False)
        )
        print(
            self.output.name,
            detail["abstract_words"],
            "abstract words,",
            len(self.ref.keys),
            "references",
            flush=True,
        )
        subprocess.run([PY_PDF, HERE / "journal_pdf.py", self.output], check=True)


if __name__ == "__main__":
    source = Document(PAPER / "OncoTracer_Bioinformatics.docx")
    for nar in (False, True):
        if ("NAR" if nar else "GB") in (sys.argv[1:] or ["GB"]):
            Article(source, nar).render()
