"""Rebuild the two paper formats in isolation. Only reviewed model suggestions enter prose."""

from pathlib import Path
import json
import re
import shutil

HERE = Path(__file__).resolve().parents[1]
PAPER = HERE.parent
OUT = HERE / "edition"
CODE = Path("run_settings/paper_figures")
dest = OUT / CODE
for d in [
    "run_settings/paper_code_review",
    "dossiers/reports",
    "Genome_Biology",
    "Genome_Research",
    "Supplementary_Tables",
]:
    (OUT / d).mkdir(parents=True, exist_ok=True)
dest.mkdir(parents=True, exist_ok=True)
for tool in [
    "format_bioinformatics",
    "manuscript_pdf",
    "human_genes",
    "journal_assets",
    "format_journals",
    "genome_research",
    "journal_pdf",
    "journal_review",
    "journal_references",
    "verify_journals",
    "supplement_pdf",
    "journal_text",
]:
    shutil.copy2(PAPER / CODE / (tool + ".py"), dest)
shutil.copytree(PAPER / CODE / "manuscript_sources", dest / "manuscript_sources", dirs_exist_ok=True)
for rel in [
    "dossiers/OncoTracer_Supplementary_Tables.xlsx",
    "Supplementary_Tables/Contents.txt",
    *[f"Supplementary_Tables/Supp_Table{i}.csv" for i in range(1, 13)],
]:
    shutil.copy2(PAPER / rel, OUT / rel)


def change(txt, a, b):
    assert a in txt, a[:90]
    return txt.replace(a, b)


def replace_para(txt, prefix, new):
    match = [i for i in txt.splitlines() if i.startswith(prefix)]
    assert len(match) == 1, prefix
    return change(txt, match[0], new)


def paragraph(txt, prefix, new):
    return replace_para(txt, 'para("' + prefix, 'para("' + new + '")')


def replace_section(txt, start, end, value):
    return txt[: txt.index(start)] + value + "\n" + txt[txt.index(end, txt.index(start)) :]


report = dest / "manuscript_pdf.py"
report.write_text(
    change(
        report.read_text(),
        'checksum(PAPER / "dossiers/reports/informe_ID_v09.pdf")',
        'checksum(PAPER.parents[1] / "dossiers/reports/informe_ID_v09.pdf")',
    )
)
title = "Cell composition and regulatory motif methylation from low-pass nanopore cancer genomes"
disclosure = "A local Qwen3-4B-Instruct-2507 adapter trained on open-access articles suggested wording and graph types for this revision. The adapter did not generate study measurements or select the statistical models."
master = dest / "format_bioinformatics.py"
text = change(master.read_text(), "(P/path).open", "(P.parents[1]/path).open")
text = replace_para(text, 'title="', 'title="' + title + '"')
text = change(text, "{1: 1.85,", "{1: 2.12,")
text = replace_para(
    text, '("Motivation"', '("Motivation","What does native methylation add to shallow cancer genomes?"),'
)
text = replace_para(
    text,
    '("Results"',
    '("Results","We analyzed 27 nanopore and 37 Illumina libraries. In 576 mixtures from six held-out donors, blood cell detection reached 79.0% precision and 87.0% recall. Five of 17 types had positive examples. Of 648 center–flank methylation differences, 630 replicated in 38 independent leukemias. At 0.03×, cell fractions yielded mean macro F1 of 78.7% for acute lymphoblastic leukemia versus controls and 78.3% for acute myeloid leukemia versus controls. Adding public cases shifted these scores to 73.5% and 84.2%, respectively. Only three local donors had myeloid leukemia."),',
)
text = paragraph(
    text,
    "A pathologist interpreting",
    "A tumor biopsy contains DNA from several cell populations. Their relative contributions can affect both copy-number profiles and methylation measurements. The Illumina libraries in this study provided sequence and depth. Native nanopore reads also recorded modifications at cytosine–guanine dinucleotides (CpGs). Even a shallow library may contain many informative observations when we pool CpGs that mark a lineage or occupy similar positions within a transcription factor motif.",
)
text = paragraph(
    text,
    "We tested three questions.",
    "We measured how well methylation recovered known cell fractions and asked whether methylation patterns around transcription factor motifs recurred in an independent leukemia cohort. We evaluated cell detection and fraction error on the same mixtures (De Ridder et al. 2024). To assess classification, we first compared features extracted from identical nanopore reads at fixed depth. We then compared platforms in the subset of specimens sequenced by both methods.",
)
text = paragraph(
    text,
    "Reference groups were separated",
    "We split reference groups before selecting markers or making mixtures. Three outer folds yielded 1,728 evaluations. We used 576 GSE35069 mixtures to select the model and 576 mixtures from six held-out GSE184269 donors to evaluate it. We applied a 5% presence threshold to known and predicted fractions. For each type with known positives we calculated F1, the harmonic mean of precision and recall. Macro F1 weights these types equally, preventing common types from dominating the score. Pooled precision, sensitivity and specificity use decisions across all 17 types. Fraction error is half the sum of absolute differences in percentage points (pp).",
)
text = paragraph(
    text,
    "The same shallow nanopore",
    "Pooling reads over chromosomal intervals revealed broad copy-number changes. Pooling methylation over lineage markers estimated how much DNA each cell type contributed. A third analysis aligned CpGs by their position relative to transcription factor motifs. Of 648 differences between motif centers and flanks, 630 recurred in an independent leukemia series. No individual motif center passed correction across disease comparisons. The replicated signal therefore describes the local sequence context. Whether it can distinguish diseases remains open.",
)
text = paragraph(
    text,
    "Higher detection scores",
    "The choice of estimator depended on the endpoint. EB50 made fewer false-positive calls than stable-marker NNLS in the held-out mixtures. Other methods estimated fractions more accurately. The 576 mixtures drew on just six donors and contained positives for five cell types. The 5% cutoff defines a benchmark. Establishing a clinical detection limit would require dilution series and independent measurements of the same specimens.",
)
text = change(text, "The source report acknowledges", disclosure + " The source report acknowledges")
text = change(
    text,
    "The seven paired specimens included only one tumor entity.",
    "The paired analysis included only five ALL cases and two controls.",
)
master.write_text(text)
gb = dest / "journal_text.py"
s = gb.read_text()
s = replace_section(s, "GB_TITLE =", "NAR_ABSTRACT =", "GB_TITLE = " + repr(title) + "\n")
abstract = {
    "Background": "Low-pass whole-genome sequencing can detect broad gains and losses even when few individual loci have adequate coverage. We asked whether pooling native methylation calls from the same reads could recover cell composition and methylation patterns at regulatory motifs.",
    "Results": "We analyzed 27 nanopore libraries at a median depth of 0.17× and 37 Illumina libraries. In 17 lymphomas, nuclear staining area correlated with the number of copy-number events (r = 0.77, q = 0.023). In 576 mixtures from six held-out donors, blood cell detection reached 79.0% precision and 87.0% recall at a 5% threshold. Five of 17 reference types had positive examples. Methylation differed between the centers and flanks of 648 of 754 transcription factor motifs. Of these, 630 replicated in 38 independent leukemia samples. No motif center passed correction across 6,032 disease comparisons. At 0.03×, the mean macro F1 for cell fractions changed from 78.7% to 73.5% for acute lymphoblastic leukemia versus controls and from 78.3% to 84.2% for acute myeloid leukemia versus controls after adding public cases to training. Only three local donors had myeloid leukemia.",
    "Conclusions": "Retaining native methylation calls allows investigators to estimate cell composition and examine regulatory sequences in shallow cancer genomes. The usefulness of these estimates for choosing confirmatory assays requires prospective testing.",
}
s = replace_section(
    s,
    "GB_ABSTRACT =",
    "KEYWORDS =",
    "GB_ABSTRACT = " + json.dumps(abstract, ensure_ascii=False, indent=4) + "\n",
)
s = replace_section(
    s,
    "CONCLUSIONS =",
    "ETHICS =",
    """CONCLUSIONS = (
    "Native methylation calls extended the analysis of shallow cancer genomes beyond copy number. "
    "The most reproducible findings were the differences between motif centers and flanking DNA. "
    "Adding public cases raised the local myeloid leukemia score and lowered the lymphoblastic leukemia score. Neither change was statistically significant. "
    "A prospective study could test whether returning these measurements changes the choice or yield of confirmatory assays."
)
""",
)
s = change(s, "AI = (\n", 'AI = (\n    "' + disclosure + ' "\n')
gb.write_text(s)

gr = dest / "manuscript_sources/Genome_Research.md"
s = gr.read_text()
review = {"text_29_2", "text_65_1", "text_97_1", "text_105_1", "text_115_1"}
# Suggestions are experimental. Rebuilding only uses the reviewed, frozen pairs.
accepted = json.loads((HERE / "analysis/accepted_edits.json").read_text())
assert {rec["panel"] for rec in accepted} == review
for rec in accepted:
    assert re.findall(r"\d+", rec["source"]) == re.findall(r"\d+", rec["suggestion"])
    s = change(s, rec["source"], rec["suggestion"])
s = replace_para(s, "# Low-pass", "# " + title)
s = replace_para(
    s,
    "A low-pass cancer genome",
    "Broad copy-number changes are detectable in shallow cancer genomes. We asked what the same reads reveal about cell composition and regulatory sequences when they retain native methylation. We analyzed 27 nanopore libraries from blood, marrow, and tumor tissue at a median depth of 0.17× and 37 Illumina libraries. In 576 mixtures from six held-out donors, blood cell detection reached 79.0% precision and 87.0% recall at a 5% threshold. Five of 17 reference types had positive examples. Methylation differed between the centers and flanks of 648 of 754 transcription factor motifs. Of these, 630 replicated in 38 independent leukemia samples. No motif center passed correction across 6,032 disease comparisons. At 0.03×, adding public cases to training changed mean macro F1 from 78.7% to 73.5% for acute lymphoblastic leukemia versus controls and from 78.3% to 84.2% for acute myeloid leukemia versus controls. Only three local donors had myeloid leukemia. Retaining native methylation calls makes it possible to revisit cellular composition and regulatory sequence profiles in low-pass cancer genomes.",
)
s = replace_para(
    s,
    "A low-pass genome can",
    "At low sequencing depth, a chromosomal gain can be visible even when few sites have enough reads for genotyping. Estimating the gain requires summing reads over large intervals. The choice of sites to pool also matters for DNA methylation. A set of lineage markers can reveal which cell populations contributed DNA. Aligning CpGs to many occurrences of a motif can reveal a spatial pattern. Reads spanning two loci can show whether those loci carry modifications on the same molecule.",
)
s = replace_para(
    s,
    "We used OncoTracer to",
    "We used OncoTracer to analyze blood, bone marrow, and solid tumors. We measured detection and fraction error in mixtures of known composition, then tested whether methylation patterns around regulatory motifs recurred in an independent leukemia series. To quantify what methylation added to classification, we compared features extracted from the same reads. We restricted the platform comparison to specimens sequenced on both instruments.",
)
s = replace_para(
    s,
    "The ranking changed in",
    "The ranking changed in 576 test mixtures from six held-out donors (Table 1). SM-NNLS achieved a macro F1 of 0.907 compared with 0.899 for EB50 and had a lower mean fraction error. A bulk variational autoencoder (bVAE) also reduced fraction error relative to EB50. We kept the choice made on the selection set so the test donors remained independent of model selection.",
)
s = replace_para(
    s,
    "We separated reference groups before",
    "We split reference groups before selecting features. The final encoder used 9,496 regions and 36,000 synthetic mixtures. Twelve clinical coverage maps supplied the regional read depths used to simulate sparsity. For each study library, the model used all qualifying markers observed in that library. We selected the model on GSE35069 mixtures and evaluated it on mixtures from six held-out GSE184269 donors. We applied a 5% threshold to both known and estimated fractions. We calculated F1 as the harmonic mean of precision and recall for each type with known positives. Averaging those scores gives each represented cell type equal weight. We measured fraction error as half the sum of absolute differences in percentage points over all 17 types.",
)
s = replace_para(
    s,
    "The practical implication",
    "We recommend retaining the modification calls, their confidence scores, and their positions on individual reads when sequencing native DNA at low depth. Investigators can then estimate composition, compare methylation around motifs, and revisit multiple sites on one molecule without resequencing. Whether these measurements improve diagnosis remains uncertain. A platform comparison will require independent donors, matched specimens across several tumor lineages, and a prespecified decision rule.",
)
gr.write_text(s)
print("Edited master and both journal sources", len(accepted), "reviewed sentence edits")
