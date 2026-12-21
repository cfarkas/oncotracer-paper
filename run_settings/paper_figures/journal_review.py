"""Prepare private editorial notes and the pre-submission checks for the authors."""

from pathlib import Path
import subprocess
import tempfile

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pypdf import PdfReader

from journal_assets import PAPER, GB, BIO, NAR

REVIEW = PAPER / "dossiers/reports"
BASE = "OncoTracer_journal_assessment"
CHECK = """Internal review copy, 20 December 2026

Choose one journal before submitting. No files have been sent to a journal.
Do not upload this checklist or any working directory.

Scientific checks
• The 64 libraries include seven cross-platform pairs. The 27 nanopore libraries represent 19 patient codes and seven control codes.
• Keep the selection cohort and the final six donors separate. Only five blood types have positive examples in the final mixtures.
• The exact-set test, cell-level macro F1 and quantitative error answer different questions. Table 1 reports the change in rank between selection and the final evaluation.
• Retain the paired platform comparison alongside the analysis of nine patients and seven controls. The latter uses nanopore data alone.
• The 630 replications concern motif center versus flank. No individual center passed the disease screen after correction over 6,032 tests.
• Figure 1 and Figure 6 distinguish the primary 6.3.1 calls from the control-relative v7 analysis. Confirmatory copy-number data are unavailable for the two illustrated cases.
• Panels 6F and 6K each represent one culture. Check the imaging consent, antibody records and catalog numbers. Review saturation exclusions and thresholds in Supplementary Table 6. The high and low groups in 6F describe within-scan brightness. They cannot establish lineage, clinical positivity or the fraction of cells in the original tissue.
• Figure 8 includes 16 study and 36 public profiles. The stars in B and C refer to the public cohort. C repeats eight tests from B. D shows study markers and the two B-cell comparisons. E shows the network, five-fold learning curves and study predictions. F ranks all 17 inputs by mean absolute SHAP. G evaluates each marker set alone. H compares five classifiers in the two cohorts. All nine study cases enter transfer testing, including the three mixed records excluded from within-material contrasts. The exact accuracy interval spans 66.4% to 100%. The combined analysis reuses the public cases. Labels refer to reference regions. A bulk read has no cell label. The separate 136 tests in the source workbook yielded no adjusted association. Review the 24 clinical tests, 294 site–flank tests per cohort and separate site-only tests. The scores do not estimate malignant DNA percentage.
• The 26 archival libraries were sequenced on Illumina. Our results do not estimate a nanopore failure rate for fixed tissue. Confirm prospective specimen handling with the clinicians and pathology service.

Author decisions
• Confirm author order, corresponding author and email, approved affiliations, the postal address for the joint doctoral program and individual contributions. The source report is provisional. The institutional mailing address follows https://sitios.ucsc.cl/direccion-investigacion/wp-content/uploads/sites/125/2021/07/RVRIP-N%C2%BA-40-AFILIACION-UCSC.pdf
• Check the scope of both ethics approvals, the LocalLocal2a9e7f04d339fba9 consent record, any waiver, and consent to publish coded patient results and images. Do not assume consent.
• Verify the funding instrument and grant number, funder role, acknowledgements, competing interests and language-model disclosure. The authors should independently review the source code, figures, analyses and prose.
• Confirm the controlled access process for human sequencing records and the public archive for the article-specific scripts and model parameters. The software release alone does not reproduce the entire study.
• Review every coded table, image and supplementary file for privacy, consent and third-party permissions. Some tables contain sample-level genomic information. Keep these local unless the responsible institution approves sharing. Arrange controlled access where appropriate.
• Confirm every declaration and replace provisional statements before submission. The current files are for the authors’ review.
"""


def checklists():
    (NAR / "Author_review.txt").write_text(
        CHECK
        + """
Nucleic Acids Research
Use OncoTracer_NAR.pdf for single-file review. Its editable Word source contains the tables and all six plates. Supply the graphical abstract separately, selecting one of the two formats. The stock NAR Online supplementary statement anticipates publication. No material is live there. Include language-model disclosure in the cover letter as well. Confirm access, licensing and any size limits in the portal before transferring the supplement.

https://academic.oup.com/nar/pages/author-guidelines
https://academic.oup.com/nar/pages/criteria_scope
"""
    )
    (BIO / "Author_review.txt").write_text(
        CHECK
        + """
Bioinformatics
The manuscript and PDF contain eight main figures. The separate Figures directory holds full PDF artwork. Supplementary_Figures.pdf contains seven figures and their legends. Supplementary_Tables.zip contains 12 numbered tables and source workbooks for Figures 7 and 8 and Supplementary Figure 7.
Check article length, declarations, clinical metadata and access permissions. The Graphical_Abstract directory contains the separate artwork and legend. Only the internal review copy opens with the graphical abstract.
"""
    )
    (GB / "Author_review.txt").write_text(
        CHECK
        + """
Genome Biology
The manuscript contains editable tables, declarations and eight legends. Upload the eight PDFs in Figures separately in order. The combined reading copy in dossiers is for internal review only. Additional file 1 contains the seven supplementary figures with their legends. Additional file 2 contains the 12 numbered tables, their CSV files, a guide and separate workbooks for Figures 7 and 8 and Supplementary Figure 7. Figure 3 retains its vector text and uses a 300 dpi copy of the histology images. Full resolution is retained in the paper workspace.

https://link.springer.com/journal/13059/submission-guidelines/research
https://link.springer.com/journal/13059/submission-guidelines
"""
    )


def link(p, label, url):
    item = OxmlElement("w:hyperlink")
    item.set(qn("r:id"), p.part.relate_to(url, RT.HYPERLINK, is_external=True))
    run = p.add_run(label)
    run.underline = True
    run.font.color.rgb = RGBColor.from_string("175775")
    item.append(run._r)
    p._p.append(item)


def memo():
    d = Document()
    d.core_properties.author = "OncoTracer study team"
    d.core_properties.title = "OncoTracer | Journal fit and validation priorities"
    sec = d.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2)
    sec.top_margin = sec.bottom_margin = Cm(1.7)
    s = d.styles["Normal"]
    s.font.name = "Liberation Serif"
    s.font.size = Pt(11.5)
    s.paragraph_format.space_after = Pt(6)
    s.paragraph_format.line_spacing = 1.06

    def heading(label, size=13):
        p = d.add_paragraph()
        p.paragraph_format.space_before = Pt(5)
        p.paragraph_format.space_after = Pt(3)
        run = p.add_run(label)
        run.bold = True
        run.font.name = "Liberation Sans"
        run.font.size = Pt(size)

    def paragraph(*items):
        p = d.add_paragraph()
        for x in items:
            if isinstance(x, tuple):
                link(p, *x)
            else:
                p.add_run(x)

    heading("OncoTracer   /   Editorial assessment", 18)
    paragraph("For the authors   ·   Selected papers published 13 December 2024 to 13 December 2026")
    heading("First choice near an impact factor of six")
    paragraph(
        ("Genome Research", "https://ooir.org/j.php?issn=1088-9051"),
        " (",
        ("Q1", "https://researchcloud.net/journal/1549-5469"),
        ", 2025 Journal Impact Factor 6.3) is my first choice for a genomics paper. Its 2025 studies of ",
        ("nanopore methylation in human tissue", "https://genome.cshlp.org/content/35/4/632"),
        " and ",
        ("PoreMeth2", "https://genome.cshlp.org/content/35/11/2501"),
        " provide close precedents. Lead with the signals that replicate at sparse coverage. Show where accuracy fails as depth falls. ",
        ("Clinical Epigenetics", "https://link.springer.com/journal/13148"),
        " (5.7) is the second choice if matched cell measurements become available.",
    )
    heading("Alternative routes for a software or benchmark paper")
    paragraph(
        "For a software-led version I would send a presubmission inquiry to ",
        ("NAR Cancer", "https://academic.oup.com/narcancer/pages/criteria_scope"),
        " about its Cancer Data Resources category. The workflow, two clinical examples and repeatable comparison of genomic and methylation signals form a coherent resource. Show what researchers can reproduce with the public release, which analyses require separate scripts, how the software is used and who will maintain it. A ",
        ("2025 study in the journal", "https://academic.oup.com/narcancer/article/7/4/zcaf038/8306942"),
        " compared nanopore classifications with integrated neuropathological diagnoses. Our two illustrated cases provide examples, with no independent estimate of diagnostic accuracy.",
    )
    paragraph(
        "If the benchmark leads the paper, ",
        ("NAR Genomics and Bioinformatics", "https://academic.oup.com/nargab/pages/scope_and_criteria"),
        " explicitly welcomes comparative benchmarks. The title and abstract should identify the question an investigator can answer at a fixed sequencing depth.",
    )
    heading("Evidence that supports the paper")
    paragraph(
        "In an external leukemia series, 630 of 648 methylation contrasts between motif centers and flanks replicated. Shared sequence context and related motifs can contribute to this agreement. The disease screen had no discovery after 6,032 comparisons. The EBF2 association persisted after excluding reference intervals, although the two measurements still share a methylome."
    )
    paragraph(
        "At 0.03×, training with public cases shifted local macro F1 from 78.7% to 73.5% for ALL and from 78.3% to 84.2% for AML against controls. Only three local patients had AML. In seven paired specimens the combined nanopore and genomic Illumina results were 29.0% and 55.5%, respectively (P = 0.219). Keep both comparisons visible. They address different populations and prediction tasks."
    )
    heading("Evidence needed for Genome Biology and Nucleic Acids Research")
    paragraph(
        "Genome Biology is the stronger of the two targets for a broad benchmarking paper. ",
        ("Amblard et al. (2025)", "https://link.springer.com/article/10.1186/s13059-025-03897-9"),
        " evaluated 20 algorithms using simulations, physical mixtures and in vivo measurements. ",
        ("Eveleigh et al. (2026)", "https://link.springer.com/article/10.1186/s13059-026-04048-4"),
        " compared technologies against high-confidence reference calls across depth and genomic context. The key gap is independent truth for the specific claim being made.",
    )
    paragraph(
        ("Nucleic Acids Research", "https://academic.oup.com/nar/pages/criteria_scope"),
        " expects a substantial validated advance for computational methods. ",
        ("Lin et al. (2025)", "https://pmc.ncbi.nlm.nih.gov/articles/PMC12539629/"),
        " used experimental measurements to score methylation workflows. EB50 won at selection, but stable-marker nonnegative least squares had higher macro F1 (0.907 versus 0.899) and lower fraction error (12.85 versus 18.02 percentage points) in the six held-out donors.",
    )
    heading("The most informative next study")
    paragraph(
        "Freeze the estimators and depth series before opening a new cohort. Compare each model with known DNA mixtures and independently measured cell fractions from the same specimens. Keep blood and marrow separate. Measure uncertainty across independent donors. Include the 12 reference types without positive examples in the current final set. A platform claim also needs paired material across diagnoses and comparable controls."
    )
    paragraph(
        "For a clinical paper, consider the independent assay evidence in ",
        ("Clinical Epigenetics (2025)", "https://link.springer.com/article/10.1186/s13148-025-01960-7"),
        " and the prospective comparison in ",
        ("Genome Medicine (2025)", "https://link.springer.com/article/10.1186/s13073-025-01427-7"),
        ".",
    )
    REVIEW.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        path = Path(t) / (BASE + ".docx")
        d.save(path)
        subprocess.run(
            [
                "libreoffice",
                "-env:UserInstallation=" + (Path(t) / "profile").as_uri(),
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                REVIEW,
                path,
            ],
            check=True,
        )
    reader = PdfReader(REVIEW / (BASE + ".pdf"))
    print(len(reader.pages), "pages", sum(len(p.get("/Annots", [])) for p in reader.pages), "links")


if __name__ == "__main__":
    checklists()
    memo()
