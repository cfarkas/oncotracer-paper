"""Format the authors' submitted research report and existing project manuscript as an editable Original Paper."""
import csv
import json
import re
import io
import subprocess
import os
import sys
from pathlib import Path
from docx import Document
from docx.enum.section import WD_SECTION, WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

P = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).resolve().parent / "manuscript_sources"
author_paragraphs = json.loads((SOURCE / "author_paragraphs.json").read_text())["paragraphs"]
report = (SOURCE/"informe_ID_v09.columns.txt").read_text()
d = Document()
styles = d.styles
for name,size in [("Normal",9.15),("Title",18.5),("Heading 1",13.5),("Heading 2",10.5)]:
    st=styles[name]
    st.font.name="Liberation Serif";st.font.size=Pt(size);st.font.color.rgb=RGBColor.from_string("161616")
    st.paragraph_format.space_after=Pt(2.7 if name=="Normal" else 3)
    st.paragraph_format.space_before=Pt(6 if "Heading" in name else 0)
    st.paragraph_format.line_spacing=1.01
styles["Normal"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
for name in ("Title", "Heading 1", "Heading 2"):
    styles[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
section = d.sections[0]
section.page_width=Cm(21);section.page_height=Cm(29.7)
section.left_margin=Cm(1.65);section.right_margin=Cm(1.65)
section.top_margin=Cm(1.45);section.bottom_margin=Cm(1.4)
section.footer_distance=Cm(.65)
footer=section.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
footer.add_run("OncoTracer   ·   ").font.size=Pt(8)
field=OxmlElement("w:fldSimple");field.set(qn("w:instr"),"PAGE");footer._p.append(field)

def para(text):
    return d.add_paragraph(text)

def h(text,level=1):
    d.add_heading(text,level=level)

def label(prefix,text):
    p=d.add_paragraph();p.add_run(prefix+"  ").bold=True;p.add_run(text);return p

def segment(start,end):
    a=report.index(start); b=report.index(end,a)
    text=report[a:b].strip()
    text=re.sub(r"([A-Za-z])-\n([a-z])",r"\1\2",text)
    return re.sub(r"\s+"," ",text)

def draft(paragraph_number):
    # Only imported paragraphs use the original topic-based table numbering.
    text = author_paragraphs[str(paragraph_number)]
    references = {
        16: ("Tables 2 and 3", "Table 2"),
        18: ("Tables 4 and 5", "Table 3"),
        28: ("Table 14", "Table 10"),
        33: ("Table 9", "Table 4"),
        39: ("Table 10", "Table 4"),
    }
    if paragraph_number in references:
        old, new = references[paragraph_number]
        text = text.replace("Supplementary " + old, "Supplementary " + new)
    if paragraph_number == 39:
        text = text.split("Single-site deletion effects")[0] + (
            "For each cell type shown in Fig. 4G, we report the five gene-overlapping CpGs "
            "whose individual removal most affected the estimated difference between ALL and controls "
            "(Supplementary Table 4).")
    return text

def src_table(path,sep="\t"):
    with (P/path).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f,delimiter=sep))

def matched_row(frame,**criteria):
    matches=[row for row in frame if all(row[k]==v for k,v in criteria.items())]
    if len(matches)!=1:raise ValueError(criteria)
    return matches[0]

def small_table(header,rows,widths):
    table=d.add_table(rows=1,cols=len(header))
    table.autofit=False;table.alignment=WD_TABLE_ALIGNMENT.LEFT
    for col,width in zip(table.columns,widths):col.width=Cm(width)
    for row,values in enumerate([header,*rows]):
        cells=table.rows[0].cells if row==0 else table.add_row().cells
        for i,(c,val,w) in enumerate(zip(cells,values,widths)):
            c.width=Cm(w)
            p=c.paragraphs[0];p.paragraph_format.space_after=Pt(2);p.paragraph_format.space_before=Pt(1)
            t=p.add_run(str(val));t.bold=row==0;t.font.size=Pt(8.4)
            if i>1:p.alignment=WD_ALIGN_PARAGRAPH.RIGHT
            if row in [0,len(rows)]:
                pr=c._tc.get_or_add_tcPr();b=OxmlElement("w:tcBorders");edge=OxmlElement("w:bottom")
                edge.set(qn("w:val"),"single");edge.set(qn("w:sz"),"5");edge.set(qn("w:color"),"606060");b.append(edge);pr.append(b)
        row_pr=table.rows[row]._tr.get_or_add_trPr();row_pr.append(OxmlElement("w:cantSplit"))
        if row==0:row_pr.append(OxmlElement("w:tblHeader"))
    d.add_paragraph().paragraph_format.space_after=Pt(0)

def caption(text):
    p=label(*text.split(" | ",1));p.paragraph_format.keep_with_next=True

def columns(count):
    sec=d.add_section(WD_SECTION.CONTINUOUS)
    el=sec._sectPr.find(qn("w:cols"))
    el.set(qn("w:num"),str(count));el.set(qn("w:space"),"300")

def add_figure_page(number):
    """Fit one publication figure and its complete legend on a dedicated page."""
    orientation = WD_ORIENT.LANDSCAPE if number == 1 else WD_ORIENT.PORTRAIT
    sec = d.add_section(WD_SECTION.NEW_PAGE)
    sec.orientation = orientation
    landscape = orientation == WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = (Cm(29.7), Cm(21)) if landscape else (Cm(21), Cm(29.7))
    if number in (3, 4, 5, 6):
        # Leave room for motif profiles and molecule tracks at reading size.
        sec.page_width, sec.page_height = Cm(27.8), Cm({3: 40.5, 4: 40.5, 5: 44.3, 6: 44.3}[number])
    sec.left_margin = sec.right_margin = Cm(1.1)
    sec.top_margin, sec.bottom_margin = Cm(1.15), Cm(1.3)
    cols = sec._sectPr.find(qn("w:cols"))
    cols.set(qn("w:num"), "1")
    if landscape or number in (3, 4, 5, 6):
        sec.top_margin, sec.bottom_margin = Cm(.8), Cm(.9)
    sec.header_distance = sec.footer_distance = Cm(.52)
    base = P / f"Fig{number}"
    source_pdf = base / f"Figure_{number}.pdf"
    stem = base / f"Figure_{number}_legend.txt"
    from pypdf import PdfReader
    box = PdfReader(source_pdf).pages[0].mediabox
    aspect = float(box.width) / float(box.height)
    # Reserve space for the full external legend. Preserve the native aspect ratio.
    reserve = {1: 1.85, 2: 3.9, 3: 4.1, 4: 5.1, 5: 6.6, 6: 7.1}[number]
    usable_w = (sec.page_width - sec.left_margin - sec.right_margin) / 360000
    usable_h = (sec.page_height - sec.top_margin - sec.bottom_margin) / 360000 - reserve
    width = min(usable_w - .03, usable_h * aspect)
    pixels = round(width / 2.54 * 480)
    png = subprocess.check_output(["pdftocairo", "-singlefile", "-png", "-scale-to-x", str(pixels),
                                   "-scale-to-y", "-1", str(source_pdf), "-"])
    pic = d.add_paragraph()
    pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pic.paragraph_format.space_before = pic.paragraph_format.space_after = Pt(0)
    shape = pic.add_run().add_picture(io.BytesIO(png), width=Cm(width))
    shape._inline.docPr.set("descr", f"Complete Figure {number}")
    cap = d.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    cap.paragraph_format.space_before = Pt(4)
    cap.paragraph_format.space_after = Pt(1)
    cap.paragraph_format.keep_together = True
    legend = stem.read_text().strip().removeprefix(f"Figure {number}. ")
    cap.add_run(f"Figure {number}. ").bold = True
    cap.add_run(legend)
    for run in cap.runs:
        run.font.size = Pt(9)

for edge in styles["Title"]._element.xpath(".//w:pBdr"):
    edge.getparent().remove(edge)
title="Low-pass nanopore sequencing profiles copy number, cell composition and motif methylation in cancer"
h(title,0)
para("Vinka Azócar Drápela¹˒² and Carlos Farkas²")
para("¹PhD Program in Artificial Intelligence, UdeC, UCSC, UBB and USM, Chile. ²Laboratorio de Investigación en Ciencias Biomédicas, Universidad Católica de la Santísima Concepción, Concepción, Chile.")
h("Abstract")
abstract = [
("Motivation","We asked what native methylation adds to low-pass cancer genomes used for copy-number profiling."),
("Results","We analyzed 27 nanopore libraries (median depth 0.17×) and 37 Illumina libraries. Nuclear staining area tracked copy-number burden in 17 lymphomas. Nanopore methylation detected blood cell types with 79.0% precision and 87.0% recall in 576 mixtures from six held-out donors. Of 648 methylation differences between motif centers and flanks, 630 replicated in 38 external leukemias. At 0.03×, cell fractions yielded mean macro F1 of 78.7% for acute lymphoblastic leukemia versus controls and 78.3% for acute myeloid leukemia versus controls. Adding public cases shifted these scores to 73.5% and 84.2%, respectively. Only three local donors had myeloid leukemia."),
("Availability and implementation","OncoTracer is available at https://github.com/cfarkas/oncotracer. Analysis scripts accompany the study."),
("Contact","LocalContactfd984072327c6efa and LocalContact78ae6a191da572eb"),
("Supplementary information","Supplementary figures and machine-readable tables accompany the manuscript.")]
assert sum(len((a+" "+b).split()) for a,b in abstract)<=150
for a,b in abstract:label(a,b)
para("Keywords: low-pass whole-genome sequencing, nanopore sequencing, DNA methylation, tissue deconvolution, leukemia.")
columns(2)
h("1 Introduction")
para("Low-pass whole-genome sequencing measures broad chromosomal gains and losses by combining reads across large intervals. The same depth rarely supports direct genotyping at a particular site. Reference haplotypes can help infer common genotypes (Li et al. 2026), but a tumor-only observation cannot establish somatic origin.")
para("A pathologist interpreting a copy-number profile also needs to know which cells contributed DNA. The conventional Illumina libraries used here preserved sequence and read depth without a methylation assay. Native nanopore reads additionally report chemical modifications at cytosine–guanine dinucleotides (CpGs). A single genome offers few observations at any one CpG. Pooling sites selected for a cell lineage or a transcription factor motif may recover a signal that individual sites cannot resolve.")
para("We tested three questions. How accurately can sparse methylation recover known cell mixtures? Which regulatory sequence patterns recur in independent leukemias? Does cell composition improve prediction of recorded diagnoses at fixed depth? We separated comparisons among features from the same reads from comparisons between platforms. We assessed detection and fraction error on common mixtures (De Ridder et al. 2024).")
para("Cytosine modification can be measured directly from native nanopore current (Simpson et al. 2017). Katsman et al. (2022) used sparse nanopore methylation for cell-of-origin inference in plasma. Here the inputs include peripheral blood, bone marrow and solid tissue. We used known cell mixtures to separate detection of a cell type from estimation of its fractional DNA contribution.")
para("Shallow nanopore whole-genome sequencing has previously combined methylation classification with copy-number profiling in brain tumors (Euskirchen et al. 2017). A multiplex PromethION protocol now uses low-pass tumor genomes for both methylation profiling and copy-number analysis (Oxford Nanopore Technologies 2026b). We asked how much sequencing is needed to recover cell composition and whether retaining two cytosine states separately improves recovery.")
h("2 System and methods")
h("2.1 Libraries and reference sequence",2)
para(draft(13));para(draft(45))
para("We retained the original OncoTracer v6.3.1 copy-number calls. In a secondary analysis, we applied OncoTracer v7.0.0 to the unsegmented QDNAseq counts from all 27 nanopore libraries. For each library, expected depth came from bins of similar GC content and mappability on other autosomes. We subtracted the median log₂ ratio in seven peripheral blood controls, using at least five eligible controls per region and excluding the tested library.")
para("We required an absolute log₂ difference of at least 0.30 for a chromosome arm or 0.20 in at least two consecutive 20-Mb windows with the same direction. We raised both cutoffs to the largest leave-one-out control deviation where necessary. Odd and even bins and at least three of four contiguous blocks had to agree by ≥0.15. Each region required ≥100 observed and expected reads and ≥60% covered length. In seven paired libraries, we compared the direction with the median of the Illumina segments in each retained region, requiring a shift of ≥0.15 in the same direction. We repeated the analysis seven times, omitting one normal donor per run. Overlapping arms and windows were evaluated separately.")

h("2.2 Blood and brain reference mixtures",2)
para(draft(47))
para(segment("The references were 247","and methylation was represented").rstrip(", ")+".")
para("Coverage maps were obtained from 12 clinical alignments. Each map spans the marker set and records a separate depth for each region. Clinical predictions used all eligible observed markers in each library. A coverage map supplied the sampling pattern for a synthetic mixture and supplied no cell-type labels.")
para(draft(49))
h("2.3 Fraction estimators",2)
para(draft(22).replace("a supervised encoder–decoder", "a supervised encoder–decoder (ED)"))
para("The supervised encoder used dense layers of 512, 256 and 64 units, GELU activations and 20% dropout. It was fitted with AdamW at 0.001 using batches of 256. The bulk variational autoencoder (bVAE) used a 38-element input, dense layers of 64 and 48 units, SiLU activations, a logistic-normal latent composition and a masked beta-binomial decoder. Training used AdamW at 0.001 with batches of 128 for 32 epochs. CelFiE estimates mixtures from counts (Caggiano et al. 2021). MethylVI provides a single-cell precedent for variational inference with methylation counts (scvi-tools 2026).")
h("2.4 Evaluation and calibration",2)
para("Reference groups were separated before marker selection or mixing. Three outer folds produced 1,728 evaluations. GSE35069 supplied 576 mixtures for method selection. Another 576 mixtures, assembled from six reserved GSE184269 donors, were opened for reporting. A cell type was present at a known or predicted fraction of at least 5%. Macro F1 gives each type with positive examples equal weight by averaging its own F1. Pooled precision, sensitivity and specificity summarize the individual decisions across all 17 types. Total variation error is half the sum of absolute fraction differences, in percentage points (pp).")
para("The paired tests used each mixture’s predictions from both estimators. Exact McNemar tests count discordant decisions (McNemar 1947). The report resampled whole mixtures for precision and macro F1. Several mixtures share donors, so uncertainty across those mixtures does not estimate variability in a new population of patients.")
para("We tested 49 pairs of component temperatures (Supplementary Table 9). Each transformation divides log probabilities by a positive temperature, then rescales the fractions to sum to one. The 50:50 weights and 5% cutoff are fixed. The inner calibration set of each fit selects temperatures by macro F1, with fraction error breaking ties. The selected pair is evaluated on the corresponding outer fold. The final calibration is evaluated on GSE35069 and reported separately on GSE184269.")
para("For each donor, we summed naïve and memory B-cell fractions. We compared the resulting scores between acute lymphoblastic leukemia (ALL) and controls by the area under the receiver operating characteristic curve (AUC). We enumerated the paired donor bootstrap distribution within groups for percentile intervals. This analysis followed inspection of 24 estimators and is exploratory. In known mixtures we also replaced the EB50 B-cell total with the ED total, using either the EB50 or ED subtype proportions. Both rules scaled the 15 remaining EB50 fractions proportionally to preserve a unit sum.")
h("2.5 Depth and cytosine modification",2)
para("We retained whole reads with probability equal to target divided by native autosomal depth. Nested samples spanned 0.01× to 2× where coverage permitted. Twelve subsamples per depth and blood or marrow library were compared to that library’s full EB50 profile by Pearson correlation. The samples overlap, so this measures stability. For accuracy we simulated the same 48 known compositions on each coverage map using six reserved GSE184269 donors and five positive cell types. Each molecule drew one source and a regional methylation probability from a beta distribution with concentration three. We scored the frozen model on all 17 outputs.")
para("In GSE339321 (Xu et al. 2026), seven donors supplied paired glutamatergic and GABAergic neuron profiles. We withheld both populations from one donor at a time. In fixed 16-kb windows covered in every profile, we sampled 1,024 CpG observations at each of five fractions from 0 to 100% in 25-point steps, 40 times per fraction. We projected the same counts onto the segment between training references by coverage-weighted least squares using 5-methylcytosine (5mC) alone, pooled with 5-hydroxymethylcytosine (5hmC), or both separately. We used two-sided paired sign tests across donors.")
para("For the native profiles we counted explicit CpG states with probability ≥0.80 and base and mapping quality ≥20 in primary autosomal alignments. We randomly divided each library’s reads into two groups. To assess agreement we retained chromosomes with ≥100 confident observations in each group. All 11 central nervous system (CNS) libraries came from tumor tissue, including LocalStudya2d6a6a8276176f8.")
para("Of 9,406 CpGs associated with pediatric ALL in diagnostic specimens with >80% blasts (Nordlund et al. 2013, Additional file 2), 9,404 mapped uniquely to intact GRCh38 CpGs. We averaged the two modified states together over covered sites, giving each site equal weight, and subtracted the published mean for four normal cell populations at those sites. Six covered donor–site pairs lacked a normal reference value and contributed only to coverage totals. We report descriptive two-sided exact Mann–Whitney tests with raw P values.")
para("At 0.03×, we separately compared six acute lymphoblastic leukemia (ALL) and three acute myeloid leukemia (AML) donors with the same seven controls. For each of 12 random orders per library, we retained whole reads up to the closest autosomal base count. Each draw supplied 22 chromosome depth ratios, six substitution proportions, chromosome-specific 5mC and 5hmC rates and 17 EB50 fractions. A substitution required three observations, two supporting the same alternate base and no other allele. We refitted 27 feature combinations separately for each diagnosis, holding out one donor per fold. We fitted class-balanced ridge logistic regression (C = 1) after selecting and standardizing features in the training fold and scaling each block by the square root of its dimension.")
para("We calculated macro F1 within each draw to give equal weight to the case and control classes, then averaged the 12 scores. The draws quantify subsampling variability in the same donors. We averaged log₂ gains over a uniform prediction by donor and then by class. We resampled donors within diagnosis 10,000 times for conditional intervals and refitted models after permuting diagnostic labels within specimen categories. With all seven controls in peripheral blood, only 36 ALL and eight AML assignments were possible.")
para('For the platform comparison we retained five ALL specimens and two controls sequenced on both platforms. We excluded cell-free DNA and unmatched draws. For Illumina we sampled whole templates in 12 reproducible random orders, stopping at the nearest template to 0.03× autosomal depth. Overlapping mates contributed at most one concordant base per site. Both platforms used primary nonduplicate alignments with mapping quality ≥20, and base quality ≥20 for substitutions. The denominator was 2,875,001,522 autosomal bases.')
para('We used the same classifier, holdouts and genomic features on both platforms. A sensitivity analysis reserved one case and one control together, averaging each donor’s held-out probabilities across eligible folds. We computed accuracy, the unweighted mean of class F1 scores (macro-F1) and mean recall across classes (balanced accuracy) within each draw, then averaged the 12 results. Two-sided comparisons swapped the full set of predictions for each donor in all 128 ways. These exploratory comparisons condition on overlapping training folds. Repeated subsamples do not increase the number of independent specimens.')
h("2.6 Methylation at motifs and transcription starts",2)
para("We adapted the motif-centered comparisons of Tian Y et al. (2026). We scanned both strands of GRCh38 autosomes with 841 nonredundant JASPAR 2022 CORE vertebrate profiles (Castro-Mondragon et al. 2022). Scores used a 41% GC background, a pseudocount of 0.8 and a per-strand tail probability ≤10⁻⁵. Of these profiles, 754 could reach the cutoff. We counted distinct CpGs wholly within a sequence match for coverage. For each matrix we compared the pooled modified fraction within 100 bp of the center with two 100-bp flanks 1.4–1.5 kb away. We merged overlapping windows within each category and removed central sites from the flanks.")
para("We tested differences across 16 donors by all 65,536 paired sign changes and compared six ALL cases with seven controls by all 1,716 assignments. Tests were two-sided. Benjamini–Hochberg adjustment covered three encodings (5mC, 5hmC and pooled) across matrices, separately for the location screen and the two disease contrasts (central fraction and center minus flanks).")
para("We selected ten leukemia-associated factors and ten factors implicated in neural development or glioma (Roberts and Mullighan 2020, Assi et al. 2019a,b, Laug et al. 2018, Vue et al. 2020). For each factor we chose the matrix covering the most reference CpGs within 100 bp. We combined counts from repeated libraries per donor before computing fractions and required 20 confident observations per estimate. We compared nine leukemia donors with ten CNS tissue donors using all 92,378 assignments of the tissue labels and a two-sided median difference. We adjusted the two global tests together and the 80 factor tests together. We repeated the global comparisons at ≥0.03× and, separately, after omitting each donor in turn. Each omission repeated the two-mark correction.")
para("In a separate exploratory screen we compared CNS tissue, ALL and AML pairwise across 754 motifs. We tested the difference in donor means using all label assignments among donors with ≥20 calls per window and at least three donors per group. A single correction covered 9,048 tests across three comparisons, two marks and two measures (center and center minus flanks). We selected eight illustrative profiles for their shape or hematopoietic relevance, independently of these P values.")
para('For the comparison with blood controls, we tested 5mC and 5hmC at 754 motif centers separately for ALL, AML and CNS tumors, and compared ALL directly with CNS tumors. We permuted group labels among donors with ≥20 calls and adjusted across all 6,032 tests. For the leading 5mC motif in ALL and CNS versus controls, we broke ties by matrix identifier. Sites required a CpG in the motif and eight in its 200-bp center. We ranked sites by the smallest group donor count with at least four confident calls, then total donors and CpG count. We display one spanning alignment with the most central calls per eligible donor.')
para("For ZEB1 and ZEB2 we used reproducible ENCODE chromatin immunoprecipitation sequencing peaks from GM12878 and K562 cells, respectively (ENCSR000BND and ENCSR004GKA). Of these two factors, only ZEB1 had a matrix in our JASPAR release. We assigned CpGs to the nearest summit for each factor and compared the central 200 bp with two 100-bp flanks 1.4–1.5 kb away in blood and marrow. Six two-sided sign tests covered both factors and all three encodings. A sensitivity analysis compared the same peaks within donors and excluded neighborhoods within 1.5 kb of CpG islands or transcription starts.")
para("For read illustrations, we required a transcription start within 350 bp of the summit and a ZEB1 motif or shared CACCTG E-box on either strand within 100 bp (Li et al. 2017). We excluded centromeres and segmental duplications. For each factor, we ranked loci by donors with spanning reads, then by total CpGs on one read per donor. We chose the read with the most confident CpG calls per donor, irrespective of methylation state. We recovered aligned segments and CpG calls from the original nanopore alignments.")
para("Following the single-read approach of Lee et al. (2020), we measured CpG modification within 500 bp on either side of 29,101 RefSeq transcription starts and predicted CCCTC-binding factor (CTCF) motifs (MA0139.1). We required five confident observations and coverage on both sides. Each CpG was assigned to its nearest center within each anchor class. We compared sites inside and outside UCSC CpG islands and repeated the comparison after matching the number of measured CpGs per read. We also paired each promoter with a CTCF motif on the same read, retaining one closest pair 1–10 kb apart and restricting both centers to positions outside islands. For the two case heatmaps, we aligned each anchor by strand, pooled confident calls in 50-bp bins within 1 kb of its center and ranked molecules by promoter modification. Both heatmaps retain the same rows. The profiles summarize the fraction of modified calls per bin for each promoter stratum. We compared CTCF modification for low (≤20%) and high (≥80%) promoter modification within donors. We required at least five molecules in each promoter stratum. We applied two-sided Wilcoxon signed-rank tests and adjusted the blood and CNS tests together. The initial blood-only sensitivity analyses used a separate family of five paired tests. Sensitivity analyses standardized 1-kb distance strata to common counts and examined identical promoter–motif pairs within a donor.")
para("We obtained CTCF binding and bisulfite data from GSE50610 (Maurano et al. 2015). We retained the highest-scoring motif in clusters with successive gaps <200 bp and mapped intact 150-bp windows to hg19. At K562 sites with peaks in both decitabine replicates, we distinguished binding retained from at least two of three mock replicates from binding gained after treatment (no mock peaks). We averaged bisulfite fractions over CpGs covered at least eight times in both conditions. This assay combines modified cytosines.")
para("Within 2.5 kb of a transcription start and separately at distal sites, we paired gained and retained sites without replacement by CpG count and island status, minimizing the total difference in log distance to the nearest start. In each donor we pooled modified and total calls per class (≥20 calls) and used paired Wilcoxon tests with adjustment across four comparisons. We independently applied the peak rule in HCT116 cells before and after disruption of DNMT1 and DNMT3B. We counted unique starts with concordant CTCF annotations and no initial histone H3 lysine 27 acetylation (H3K27ac) peak within 1 kb. A two-sided Fisher test compared acquisition of this promoter mark between classes.")
para("To measure within-site co-methylation, we included intermediate promoter fractions and retained repeated pairs with variation at both ends. We subtracted each donor–pair mean from each fraction and computed a Pearson correlation per donor. We shuffled the CTCF fractions across reads within each donor and pair 200,000 times. Two-sided permutation tests used the absolute correlation for each donor and the absolute unweighted mean across donors. We adjusted the individual tests over 12 evaluable donors.")
para("We intersected existing PASS biallelic single-nucleotide variant (SNV) calls with motif cores and surrounding windows, requiring genotype quality ≥20, depth ≥3 and at least two alternate observations. We rescored both orientations of each overlapping matrix after substitution. At heterozygous calls with three or more reads per allele and depth ≤15, we masked variant-overlapping CpGs and required at least three remaining shared observations per read within 500 bp. We permuted allele labels across reads within each locus and adjusted across all tests. We tracked local alleles without inferring chromosome-scale haplotypes.")
para("We tested two additional sets of candidate loci in LocalStudy6f449086d666035d and the two deepest CNS tissue libraries. One set comprised variants in central windows outside all motif cores. For the other we anchored the comparison on the nearest of the 20 selected motifs within 500 bp of a variant, requiring each alignment to span both sites. Each set had a separate multiplicity adjustment. Supplementary Table 5 summarizes overlap with centromeres and segmental duplications.")
para("For matched-depth predictions, we extracted motif modification rates, local substitution spectra and single-read summaries anew from each shared read draw. We required 20 calls per motif rate. Only features complete and variable in the training donors entered each fold. We used the training mean for missing test entries. Features were independent of the differential screen. A separate sensitivity analysis evaluated the original full-depth SNV calls. We adjusted ten additional specimen-restricted permutation tests for multiple comparisons.")
para('For LocalStudy6f449086d666035d and LocalStudya2d6a6a8276176f8, we reconstructed all output scores of the frozen MARLIN and Sturgeon models from the CpG calls in Figure 1C. We permuted the observed probes 32 times per specimen. For each permutation we retained nested subsets at 13 fractions from 1% to 100%, setting the remaining probes to missing. We recorded the score of the original leading class and its strongest competitor. This measures within-specimen stability under probe loss. We reset measured probes in each autosomal 100-kb interval to the missing state, keeping every other input fixed. The score change was 100 times the full minus masked score of the original leading class. We repeated the scan with a 50-kb offset and jointly masked the top 1–100 intervals in the original ranking.')
para('We linked published genes to measured classifier probes in coding RefSeq gene spans extended 2 kb upstream and masked one gene at a time. We masked each HOX cluster from the first through last coding RefSeq gene span plus 10 kb at each end. For each cluster we compared the absolute change in class log odds with nonoverlapping blocks of consecutive non-HOX autosomal probes of equal count. We repeated the test restricting spans to 0.5–2 times the cluster span. We added one to both the tail count and denominator and adjusted eight case–cluster comparisons separately for each matching rule. For local CpG tracks we retained island and non-island sites. CTCF peaks from ENCODE K562 experiments ENCSR000EGM and ENCSR000DWE provided positional annotations. We did not measure CTCF occupancy in the patient samples.')
h("2.7 Diagnostic information in cellular specimens",2)
para("We fitted separate class-balanced ridge logistic models (C = 1) on the same five acute lymphoblastic leukemia (ALL) donors and two controls. The outcome for additional patients was acute leukemia or control. Both assays supplied 22 autosomal copy-number ratios and the six proportions of directly called substitutions. The Nanopore assay also supplied two CpG rates from 4,096 molecules per library (Dorado 1.1.1 HAC v5.2.0, Oxford Nanopore Technologies 2026a) and 17 frozen EB50 fractions. Training donors determined feature selection and standardization. Each feature block was scaled by the square root of its retained dimension. The sensitivity analysis bounded test measurements to the training range. Depth was evaluated separately.")
para("All measurements from each donor remained on the same side of the training and test split. Registry linkage identified two separately collected peripheral-blood AML specimens from one donor. Cell-free DNA was excluded. Predictive gain in bits equals one minus log loss in base two, giving cases and controls equal weight (Gneiting and Raftery 2007). This score evaluates confidence in the recorded diagnosis relative to equal prior probabilities. For unrelated controls we enumerated every assignment of two of seven scores to Illumina. In the common blood comparison the single AML donor supplied the case score. We also exchanged its two assay scores within donor. Two-sided exact P values compare absolute gain differences under the corresponding exchangeability assumption (Winkler et al. 2014).")
h("2.8 External tests in public methylomes",2)
para("We searched GEO, ENA, PubMed, Europe PMC and public nanopore releases for human cellular DNA, excluding plasma and other cell-free DNA. Supplementary Table 12 identifies the datasets used to assess coverage and reproducibility. Earlier work established methylation-based leukemia and brain tumor classification (Steinicke et al. 2025, Marchi et al. 2025, Vermeulen et al. 2023) and single-molecule profiling of regulatory pairs (Margalit et al. 2021). We evaluated specific measurements that could be reconstructed from each release.")
para("We split whole reads at six budgets from 50,000 to one million confident autosomal CpG observations. We assigned intact molecules at random to two groups. For each library we took the median of 12 chromosome-level correlations per budget. The comparison retained libraries reaching every budget. GSE237874 contributed five 5mC profiles from adults with glioma, including one peripheral brain specimen. We used their CHM13 chromosome assignments. Four barcodes from the Oxford Nanopore tumor methylation profiling dataset (ONT Open Data) contributed 5mC and 5hmC (Oxford Nanopore Technologies 2026c). We used the first complete batch of multiplex whole-genome run REP1 for each barcode, without assigning diagnoses to barcodes. We repeated the promoter–CTCF analysis using the same filters and permutations.")
para("We linked 39 nanopore profiles in GSE280090 to Steinicke et al. (2025), Supplementary Table 11. The blood and marrow analysis included 38 samples and excluded pericardial fluid. We matched autosomal hg19 CpG counts to GRCh38 dyads in unique forward alignment blocks spanning both bases. We applied the original center and flank windows to all 754 motif profiles. We used 100,000 random donor-wise sign changes and controlled the false discovery rate across 2,262 tests. Replication required a common direction and q < 0.05 in both datasets.")
para("We evaluated 37 GSE280090 blood or marrow cases with unambiguous ALL or AML labels. These comprised 11 B-lineage ALL (B-ALL), one early T-cell precursor ALL and 25 AML cases. We excluded the mixed-phenotype leukemia from classification. For each of 12 draws we thinned modified and unmodified counts independently to an expected 590,996 autosomal CpG calls, the local median at 0.03×. This matches call counts without preserving linkage along reads. Using only the 17 EB50 fractions, we first trained locally and averaged the 12 probabilities per public case before assigning the most probable class. We then added public cases to the training folds and scored the same held-out local donors as before. Secondary tasks combined the leukemias against controls, compared ALL with AML, or retained three classes. We assessed score differences by swapping the two sets of predictions within each donor across all possible assignments. These two-sided tests condition on overlapping fitted folds.")
h("2.9 Histology and clinical associations",2)
para("We summarized six stain and texture measurements from hematoxylin and eosin (H&E) images. At each section we took the median across fields passing the Figure 3 quality criteria and then the median across sections per case. We tested age, lymphoma group, nodal origin, depth, copy-number burden and variant counts. For each of 203 recurrent variants of uncertain significance (VUS), at least three cases had a recorded candidate and three lacked one. Absence from a call set leaves genotype uncertain.")
para("Only one local blast count matched both collection date and specimen type. We therefore examined recorded blast percentages in GSE280090, separating marrow aspirate (n=25), marrow biopsy (n=16) and specimen-matched flow cytometry (n=32). Ranges and text entries were omitted. We analyzed estimated B-cell DNA separately by summing the naïve and memory B-cell fractions from EB50. In addition to motif profiles, we screened 200-bp windows around transcription starts, predicted CTCF motifs and ZEB1 or ZEB2 reference peaks. We required five confident calls at three or more CpGs in ≥31 of 38 profiles. We retained 60,180 of 241,652 windows. For within-lineage checks we required ten recorded values per assay.")
para("We tested 620,369 group comparisons and 535,474 continuous associations in total. For continuous exposures we tested Pearson correlation with at least six complete pairs. For group comparisons we used two-sided unpaired Student t tests with a common variance and at least three observations per group. We split quantitative predictors at the cohort median, assigning ties to the lower group. Supplementary Tables 3 and 5 report the plotted associations and testing denominators. We retained the full screen in the analysis files. Benjamini–Hochberg adjustment was applied separately by feature family and test type. We also report adjustment pooled across families. We checked all 33 selected blast–window comparisons by enumerating label assignments or sampling 200,000 when enumeration exceeded that limit. Checks included Welch tests, label permutations, covariate adjustment and omission of individual cases. These analyses were exploratory.")
para("For the exploratory motif set test we selected all pooled center–flank contrasts with q < 0.05 for B-ALL versus AML in GSE280090. We oriented each contrast by its external direction and tested their mean in the nine local leukemia donors. All 84 assignments of six ALL and three AML labels preserved dependence between motifs. We compared absolute means and separately counted concordant signs.")
para("We transferred the external B-ALL versus AML contrast to the nine local leukemia donors. Within each overlapping cluster of windows with q < 0.05, we retained the lowest-P window. For each covered window we subtracted the midpoint of the two external diagnostic means from the local modified fraction. We took the mean of these centered values for windows higher in B-ALL and subtracted the mean for windows lower in B-ALL. Each observed window had equal weight, with one or more confident calls required. We tested the absolute difference in group means over all 84 label assignments.")
para("We assigned each tested window to the nearest transcription start and counted each gene once per direction. We tested Gene Ontology biological processes from the Enrichr 2025 collection (Kuleshov et al. 2016) with 10–500 genes in the tested background. To account for unequal numbers of windows per gene we stratified genes by this count, convolved the stratum-specific hypergeometric distributions and tested upper tails. We adjusted across both directions and all eligible terms.")
para('Primary leukemia cells from five specimens were cultured in methylcellulose and then StemSpan. We verified the original flow cytometry files and summarized a single acquisition per culture, retaining existing singlet gates and compensation. We varied the allowed fraction of positive unstained events from 0.05% to 5%. Viability could not be evaluated reliably. For LocalStudya2d6a6a8276176f8 we selected fields for cell visibility from merged Leica acquisitions (field 2 for ZEB2/IBA-1 and field 1 for ZEB1/IBA-1 and ZEB2/GFAP). We used a common linear intensity scale for maximum projections across 20 planes per channel. Green identifies ZEB1 or ZEB2, red identifies IBA-1 or GFAP, and blue identifies 4′,6-diamidino-2-phenylindole (DAPI). Insets show a 2.24-fold enlargement. We analyzed the four full fields, including both ZEB2/IBA-1 acquisitions. Image crops served only for display.')
para("We segmented the DAPI projections with Cellpose 4.2.1.1 (cpsam_v2, Pachitariu et al. 2025). Of 728 masks, we excluded nine near image edges, 45 outside 20–400 µm² and 13 with weak DAPI signal. Masks required a perinuclear area of at least 10 µm². We measured ZEB1 and ZEB2 in nuclei and IBA-1 and GFAP in 3-µm rings assigned to the nearest nucleus. For each channel and field, we estimated background from mean intensities in 13 × 13 pixel windows at least 20 µm from any mask. DAPI intensity had to exceed the 99th background percentile. We excluded each region containing at least one saturated pixel (65,535) in the measured antibody channel. We subtracted the median background from each retained mean, keeping negative values. Boxes show the median and interquartile range, with whiskers at the 5th and 95th percentiles. Supplementary Table 6 also gives the ratio of each corrected intensity to the median of the unsaturated regions for that marker and field. For paired analyses we required both the nucleus and its ring to be unsaturated in their respective channels. We calculated Spearman correlations and compared ring medians in the upper and lower quartiles of nuclear intensity separately within each field. Exclusion preferentially removes bright regions. All four fields came from one culture, so these comparisons are descriptive.")
h("3 Results")
h("3.1 Copy number, variants and histology",2)
para(draft(14))
para(draft(16))
para(draft(18))
depth_checks = src_table("Fig1/source_data/relative_cna_decisions.tsv")
paired_depth = src_table("Fig1/source_data/relative_cna_paired.tsv")
control_checks = [r for r in depth_checks if r["role"]=="normal" and r["decision"]!="insufficient"]
retained = [r for r in depth_checks if r["decision"] in ("gain","loss")]
assert len(depth_checks)==27*172 and not any(r["role"]=="normal" for r in retained)
assert len(control_checks)==1064 and len({r["sample"] for r in retained})==12
paired_calls = [r for r in paired_depth if r["same_direction_015"]]
assert len({r["sample"] for r in paired_calls})==3
assert all(float(r["same_direction_015"])==1 for r in paired_calls)
assert sum(r["scale"]=="arm" for r in paired_calls)==40 and len(paired_calls)==167
assert sum(r["sample"]=="LocalStudy581b0c2270ee518b" for r in paired_calls)==147
para("The secondary read-depth analysis retained at least one change in 12 of 27 nanopore libraries. One library had insufficient reads. No change passed in 1,064 evaluable regions across the seven controls. Of 105 arms and 414 windows with changes, 100 arms and 405 windows retained their direction and passed the cutoffs in all seven sensitivity analyses. Among the seven cross-platform pairs, three specimens had retained changes. All 40 arm calls and 127 windows in those three specimens showed the same direction in the Illumina profiles (Fig. 1C, Supplementary Table 1). One specimen contributed 35 arms and 112 windows. These overlapping intervals cannot be treated as independent validation samples.")

para("Fourteen DNA breakpoint candidates had split-template support (Fig. 2E, Supplementary Fig. 1). Among 7,810 hereditary-panel candidate observations, two passed independent-template review (Supplementary Fig. 2). Neither carried a pathogenic or likely pathogenic classification. Constitutional origin requires independent confirmation.")
L=src_table("analyses/single_layer_diagnosis/metrics.tsv")
correct=[matched_row(L,cohort="blood_3class",estimator="centroid",method=m)["correct"] for m in ["cnv_chromosomes","native_sbs6","methyl_eb50"]]
para(f"At native depth, a nearest-centroid classifier trained on the remaining donors identified the recorded diagnosis in {correct[0]}/16 from copy number, {correct[1]}/16 from substitution proportions and {correct[2]}/16 from methylation-derived fractions (Supplementary Fig. 5). The latter classified five of six ALL cases, two of three acute myeloid leukemia (AML) cases and six of seven controls correctly. LocalLocal2a9e7f04d339fba9 was included as investigator-confirmed AML.")
para("Among 78 continuous comparisons in 17 Illumina-sequenced lymphomas, only the association between nuclear staining and copy-number event count survived correction. We measured the fraction of tissue area stained as nuclei across 837 fields from 21 sections. This fraction increased with the number of accepted copy-number events (r = 0.77, q = 0.023, Fig. 3E, Supplementary Table 3). Adjustment for age, large B-cell histology and depth gave a partial r of 0.69. VUS count showed little association (r = −0.17, q = 0.79). None of the 1,314 grouped comparisons passed adjustment, including the copy-number median split (P = 0.00016, q = 0.21).")
h("3.2 Detection and fraction error",2)
para(draft(28))
bench=[r for r in src_table("Supplementary_Tables/Supp_Table9.csv",",") if r["section"] in ("blood_benchmarks","brain_benchmarks")]
tuned=src_table("analyses/eb50_calibration/source_data/performance.tsv")
rows=[]
for part,lab in [("outer_pooled","Outer folds"),("GSE35069_independent_study","Selection"),("GSE184269_unseen_donors","Reserved")]:
    for model,name in [("encoder_decoder","ED"),("encoder_BRM_consensus","EB50"),("bulk_vae","bVAE"),("NNLS_reproducible","SM-NNLS"),("EB50_temperature","EB50 tuned")]:
        r=(matched_row(tuned,partition=part,method=model) if model=="EB50_temperature" else
           matched_row(bench,panel="Blood · 17 states",partition=part,method=model))
        rows.append([lab,name,f'{float(r["macro_f1"]):.3f}',f'{float(r["mean_TV_pp"]):.2f}'])
caption("Table 1. | Detection and mean fraction error in identical blood mixtures within each evaluation set.")
small_table(["Set","Estimator","Macro F1","Error (pp)"],rows,[2.15,2.15,1.8,2.15])
para("The bulk VAE detected 1,166 of 1,412 positive cell-type instances in the reserved mixtures and made 182 false-positive calls, compared with 326 for EB50. EB50 recovered the exact set of types in 265 mixtures and bVAE in 295. The exact paired P value for the difference in complete-set recovery was 0.011, above the multiplicity threshold of 0.01 for five questions in the report. Replacing EB50 required improvement on the independent selection study.")
para("Calibration selected temperatures of 1.15 for both component models. Macro F1 increased by 0.004 on the six reporting donors, but declined in the pooled outer folds. Quantitative error increased in all three pooled comparisons (Table 1, Supplementary Fig. 3C). We therefore kept the original EB50 estimator for clinical samples.")
para(draft(26).replace("(Table 1)", "(Supplementary Fig. 3)"))
para("The selected models estimated cell fractions in all 16 blood and marrow libraries. Of 11 CNS tumor libraries, 10 met the coverage criteria for the seven-type Tian reference and nine for the 38-state Zhou reference (Fig. 4, Supplementary Table 4). The methylation map included 10 CNS tissue libraries, 10 blood libraries and six marrow or mixed libraries.")
para('In CNS tumor LocalStudya2d6a6a8276176f8, Tian and Zhou references assigned 11.96% and 0.23% of tissue DNA to microglia, respectively (90% read-bootstrap intervals 9.26–15.22% and 0–7.89%, Fig. 4D–F and Supplementary Table 4). No alignment overlapped AIF1, which encodes IBA-1. We measured IBA-1 immunostaining in a culture derived from this tumor (Fig. 6K). Culture selection and the lack of a matched cell count preclude calibration of the tissue estimate against these images.')
h("3.3 Blood cell fractions and clinical interpretation",2)
para("The donor comparison in Figure 4G includes six acute lymphoblastic leukemia cases and seven controls (Supplementary Table 4).")
para(draft(33));para(draft(39));para(draft(41))
para("The ED B-lineage score ranked 40 of 42 ALL–control pairs correctly (AUC 0.952), compared with 34 for EB50 (0.810) and 36 for nonnegative least squares (0.857). The paired difference between ED and EB50 was 0.143 (95% bootstrap interval 0.000–0.381). The entire difference came from two peripheral-blood cases. All three methods ranked each of the four marrow or mixed cases above every control (Supplementary Table 4). No clinical measurement met the time, specimen and denominator criteria for direct comparison with a reference DNA fraction.")
para("In reserved mixtures, mean absolute B-lineage error was 2.64 pp for EB50 and 4.09 pp for ED. Replacing the B-cell total or both subtypes raised overall fraction error from 18.02 to 18.75 or 19.19 pp and reduced macro F1 from 0.899 to 0.885 or 0.883, respectively. We retained EB50 for composition and report ED separately for lineage ranking (Supplementary Table 4). The reserved study contained no memory B-cell positives at 5%.")
h("3.4 Sequencing depth and recovery of cell fractions",2)
para("All 16 coverage patterns supported depths up to 0.03×. Between 0.01× and 0.03×, mean macro F1 rose from 0.766 to 0.847, precision from 46.4% to 66.8% and recall from 75.1% to 81.8%. Mean total variation error fell from 39.2 to 24.2 pp. The median correlation with the full clinical estimate rose from 0.65 to 0.87 (Supplementary Fig. 6A–B). Only LocalLocal2a9e7f04d339fba9 supported 1× and 2×. Differences at higher depths therefore also reflect changes in the libraries studied.")
para("Of 594 library–chromosome pairs, 585 met the coverage requirement in both groups of reads. Median correlations between the groups were 0.76 for 5mC and 0.56 for 5hmC (Supplementary Fig. 6C, Supplementary Table 12). The lowest 5mC values occurred in LocalStudy20879c1ee3b8323a, a low-coverage CNS library. The tissue comparison retained this donor.")
para("Pooling 5mC and 5hmC gave the lowest absolute error for every held-out neuronal donor. Mean errors were 18.2 pp for the pooled signal, 29.3 pp for 5mC alone and 31.0 pp for separate channels (Supplementary Fig. 6D). Each paired comparison against pooling gave raw P = 0.016. The two-neuron comparison leaves the optimal blood encoding unresolved.")
para("At 242–7,861 covered ALL-associated CpGs per library, median differences from the normal reference were +15.3 pp for ALL and −4.8 pp for controls (P = 0.138). The four cases with marrow or mixed material had positive differences. The two blood-only ALL cases had a median of −6.0 pp (P = 0.50 versus controls). These site averages cannot calibrate a blast count (Supplementary Fig. 6E).")
para("In GSE280090, the median excess over the site-matched reference was 37.9 pp for B-ALL and 8.9 pp for AML (raw P = 0.0025). At the matched call count the medians were 37.2 and 9.0 pp (raw P = 0.0017, Supplementary Fig. 6F). The direction persisted in blood and marrow separately. This comparison addresses lineage among leukemia cases. The public series had no healthy controls.")
para("Agreement between the two 5mC profiles increased in every eligible library as the number of observations rose from 50,000 to one million. Median correlations rose from 0.09 to 0.63 in 23 local libraries, from 0.08 to 0.58 in five GSE237874 samples and from 0.03 to 0.67 in four Oxford Nanopore barcodes. At one million calls, median 5hmC correlations were 0.32 locally and 0.50 in the barcodes (Supplementary Fig. 6G). These measurements assess reproducibility across chromosomes. Accuracy at individual CpGs remains unknown.")
h("3.5 Local methylation around transcription factor binding sites",2)
para("Across 27 libraries, a median of 886,005 of 8,725,266 motif CpGs had a confident call (10.2%, range 0.03–82.0%). At motif cores, median 5hmC was lower in leukemia than in CNS tissue (2.80% versus 3.56%, P = 0.022, q = 0.043). The difference persisted at depths ≥0.03× (nine versus eight donors, raw P = 0.011). Omitting each donor in turn preserved the direction of the 5hmC difference in all 19 subsets (0.48–1.04 percentage points lower in leukemia), but only three retained q < 0.05. Median 5mC was similar (75.40% versus 73.85%, P = 0.304). All 20 motif centers had lower median 5hmC in leukemia, with 18 passing the 5% false discovery threshold across 80 factor tests. Relative to flanks, the decrease in 5mC was larger in leukemia at SPI1 (−12.4 versus −5.0 pp, q = 0.013) and larger in CNS tissue at NFIA (−1.0 versus −5.8 pp, q = 0.029). Disease and tissue source vary together in these comparisons (Fig. 5A, C, D, G, Supplementary Table 5).")
para("Of 243,713 single-nucleotide variant calls across 27 libraries, 56,313 overlapped a motif and another 162,609 lay within the surrounding 200-bp windows (Fig. 5B). Paired allele comparisons were possible at 2,631 locus–library combinations, including 2,585 in LocalLocal2a9e7f04d339fba9. None passed the 5% false discovery threshold (Supplementary Table 5). The classifier used substitution frequencies from depth-matched reads. Local allele-specific methylation tests were separate from the classifier.")
para("In 16 blood and marrow donors, pooled modification differed between the motif center and nearby flanks for 657 of 754 matrices at raw P < 0.05 and 648 (85.9%) at a 5% false discovery rate. Centers had lower modification for 467 motifs and higher modification for 181. Examples included NRF1 (−31.5 pp), CTCF (MA0139.1, −23.0 pp), ZEB1 (−3.2 pp) and RARA (+7.7 pp). Of 26 nominal differences between ALL and controls, none passed correction. Subtracting the flanks also yielded no corrected disease association (Supplementary Table 5).")
para('For 5mC, the NR3C1 motif averaged 77.5% in ALL and 74.4% in blood controls (P = 0.012). At NFIX the corresponding means were 51.8% in CNS tumors, 65.8% in controls and 66.8% in ALL (CNS versus controls P = 0.0011, ALL versus CNS P = 0.0042). No comparison passed correction (minimum q = 0.716). The illustrated reads come from single sites within each motif family. The CNS comparison combines disease and tissue differences (Fig. 5E–F).')
para("The broader screen separating CNS tissue, ALL and AML yielded no q < 0.05 in 9,048 comparisons. At SPI1 the mean 5mC contrast between center and flanks was −4.41 pp in CNS tissue and −11.28 pp in ALL (P = 0.000125, q = 0.066). This analysis differs from the targeted comparison of pooled leukemia and CNS tissue in both the groups and the number of tests (Supplementary Table 5).")
para("All 14 motif contrasts selected in GSE280090 were lower in B-ALL than in AML. All were also lower in local ALL than in AML (Fig. 5H). The mean local difference was −2.20 pp (two-sided exact P = 4/84 = 0.048). Concordance alone was less informative (P = 0.143). No single local contrast survived adjustment. The set test was exploratory, and the local ALL group included a broader range of diagnoses.")
para("At 4,360 ZEB1 and 23,463 ZEB2 reference peaks, all 16 donors had lower mean modification at the center than in the flanks. The means were 5.4% versus 65.7% for ZEB1 and 26.4% versus 72.2% for ZEB2 (each raw P = 0.000031). The decreases persisted at matched distal peaks outside promoter and CpG island neighborhoods in all 16 donors (median −42.3 and −25.6 pp). At illustrated peaks near the MBP and ZBTB5 transcription starts, nine donor reads per locus yielded 548 and 421 confident CpG calls, respectively. Of these, 19 and one were modified. Significance refers to the full peak sets (Fig. 5I, Supplementary Table 5).")
para("In GSE280090, 637 of the 648 local discoveries had the same direction and 630 also met the external false discovery threshold (97.2%, Supplementary Table 5). Across all 754 profiles, rank correlations were 0.992 for the pooled signal, 0.993 for 5mC and 0.525 for 5hmC. Replication was weaker for 5hmC alone (221/355). Related motifs share genomic sites, so these counts describe sequence profiles. They do not establish occupancy or leukemia-specific regulation.")
para("The EBF2 motif center–flank contrast decreased with the EB50 B-cell estimate in This Study (r = −0.86, n=16) and GSE280090 (r = −0.96, n=36, Fig. 5J). Excluding all EB50 reference intervals from motif measurements retained the association (r = −0.85 and −0.96). At NFIB, a similar local association failed to replicate (r = −0.86 locally and +0.34 externally, external q = 0.52). Both variables derive from the same methylome.")
para("In GSE280090 the ZNF143 center–flank contrast was more negative above 69% marrow aspirate blasts (−1.63 versus −1.21 pp, q = 0.036). At a ZEB2 reference peak near NADK, mean modification was 91.8% above the flow cytometry median of 32.8% blasts and 43.5% at or below it (q = 0.0042). Continuous associations remained after adjustment for age, specimen, lineage and call count (partial r = −0.71 and 0.69, respectively). Above the aspirate median, modification was lower at a CTCF motif near KCNN3 (10.5% versus 56.1%, q = 0.031) and higher at a ZEB2 reference peak near CRLF3 (57.2% versus 20.0%, q = 0.020). These comparisons use the patients with coverage at each locus.")
h("3.6 Promoter methylation and genomic profiles of two tumors",2)
para("In K562 cells, 239 promoter-proximal and 1,742 distal motifs gained CTCF peaks after decitabine treatment. At 114 distal sites assayed in both conditions, median methylation was 92.4% before and 89.0% after treatment. At 2,022 sites with retained binding the corresponding medians were 1.1% and 0% (Supplementary Table 6).")
para("We matched 228 promoter-proximal and 1,475 distal site pairs. All 16 local and 38 external blood or marrow donors had higher modification at sites classified as gained in K562. Near promoters, donor medians at gained versus retained sites were 17.5% versus 3.7% locally and 23.0% versus 7.6% externally. At distal sites they were 71.2% versus 23.3% and 74.5% versus 27.2%, respectively (all q < 0.001, Supplementary Table 6). In HCT116, new promoter H3K27ac peaks occurred at 48 of 232 starts near gained sites and 240 of 1,226 near retained sites (odds ratio 1.07, P = 0.719, Supplementary Table 6).")
para('Outside CpG islands, CTCF motif modification averaged 62.3% on molecules with low promoter modification and 79.0% on those with high promoter modification. Fifteen of 16 blood or marrow donors showed this pattern (q = 0.00012). All seven evaluable CNS donors showed the same direction (56.7% versus 80.3%, q = 0.016). Only 12 donor–locus pairs in two blood or marrow donors covered both promoter states at identical sites (Fig. 6B–C and H–I, Supplementary Table 6).')
para("Including intermediate promoter states yielded 1,121 informative repeated site pairs in 12 donors. Within sites, the mean donor correlation was 0.008 (P = 0.960). Two AML samples contributed 1,041 pairs. Correlations were positive in LocalLocal2a9e7f04d339fba9 (875 pairs, r = 0.158, P < 0.001, q < 0.001) and LocalStudy6f449086d666035d (166 pairs, r = 0.193, P = 0.0081, q = 0.049). The other ten donors contributed 1–18 pairs each. This depth imbalance limits comparisons by diagnosis (Supplementary Table 6).")
para("All four public tumor barcodes showed higher methylation near CTCF motifs when the promoter was highly modified (83.8% versus 56.1% across barcodes). Of 1,365 eligible molecules, 189 informed the within-site test at 88 repeated pairs. The mean correlation was positive but uncertain (r = 0.346, two-sided permutation P = 0.0510, Supplementary Table 6). The data support the across-site pattern. Evidence for coupling at fixed loci remains inconclusive.")
para("MARLIN assigned marrow specimen LocalStudy6f449086d666035d to HOX Grp 4 (score 0.975). Sturgeon assigned CNS tumor LocalStudya2d6a6a8276176f8 to myxopapillary ependymoma (EPN–MPE, 0.990). The original clinical description was a disseminated craniospinal leptomeningeal neoplasm. The myxopapillary designation was entered after sequencing and cannot independently validate the classifier. The leading classes were stable in all 32 draws from 40% probe retention in marrow and 10% in the CNS tumor (Fig. 6A and G). At 0.85× and 0.18× aligned depth, the libraries yielded 10,818 and 456 single-nucleotide calls, respectively. Neither had a confirmed somatic variant.")
para("Only the 32.55-Mb chromosome 21 gain in marrow passed the primary copy-number criteria. In LocalStudy6f449086d666035d, four consecutive 20-Mb windows on 3q showed reduced relative depth between 100 and 180 Mb. The boundaries describe the tested windows and do not locate breakpoints. In LocalStudya2d6a6a8276176f8, elevated depth on both arms of chromosomes 9 and 18 and lower depth on 10p and 22q overlapped changes reported in a series of 185 myxopapillary ependymomas (Bockmayr et al. 2022). The 22q contrast (log₂ ratio −0.303) passed in four of seven runs. The other highlighted regions, including all four 3q windows, passed in all seven. Both arms of chromosome 20 also showed increased depth. These post hoc comparisons used blood controls. Neither case had a paired Illumina profile to confirm these findings (Supplementary Table 6).")
para("We mapped genes from studies of AML and ependymoma to measured classifier probes (Fig. 6D and J). MARLIN covered all nine selected AML genes (Dickson et al. 2013, Umeda et al. 2024, Steinicke et al. 2025). Sturgeon covered four of ten selected ependymoma genes, ARL15, HNF1B, HOXB9 and HOXC13 (Barton et al. 2010, Ahmad et al. 2021, Vriend et al. 2022). Masking any one measured gene changed the leading score by less than 0.001 and preserved the leading class. These data describe the distribution of classifier evidence. They cannot establish gene expression or mutation status (Supplementary Table 6).")
para('No single interval changed the highest-scoring class among 18,949 and 12,686 measured intervals, respectively. Jointly masking the 100 strongest supporting intervals lowered the scores to 0.647 and 0.969 (Supplementary Table 6). The strongest 100-kb interval for the marrow classifier contained ten coding genes. Masking all 274 measured probes in this interval decreased the score by 0.001683. Masking only the four AIF1 probes decreased it by 0.000035 (Supplementary Table 6).')
para('Masking the entire HOXB cluster increased the MARLIN score by 0.00293 and decreased the Sturgeon score by 0.00241. The MARLIN change was unusual among 750 blocks matched by probe count (q = 0.032). Only 29 blocks also matched genomic span, and the result weakened (q = 0.247). None of 37 evaluable group comparisons for HOX clusters and promoters passed correction. The class names alone provide no evidence of HOX activation (Supplementary Table 6).')
para('At a CTCF motif on chromosome 17, a molecule from LocalStudy6f449086d666035d spanned the HOXB6 promoter and a molecule from LocalStudya2d6a6a8276176f8 spanned the HOXB5 promoter. Of 25 CpGs measured on both molecules around the motif, 11 carried 5mC on the first molecule and none on the second. One molecule per specimen cannot establish a difference between diseases (Supplementary Table 6).')
para('Among 43,528 singlets in the LocalStudy6f449086d666035d culture, 99.43% exceeded the CD13 threshold, compared with 81.95% in LocalLocal2a9e7f04d339fba9 and 4.69–99.27% across three ALL cultures. CD11b and CD34 estimates varied with the gate. These single acquisitions do not measure proliferation or establish a leukemia subtype. Histology for LocalStudy6f449086d666035d was pending at analysis (Fig. 6E–F, Supplementary Table 6).')
stains = src_table("Fig6/source_data/stain_pairs.tsv")
measurements = sum(int(r["nuclei"]) for r in stains)
associations = {(r["series"], int(r["field"])): r for r in src_table("Fig6/source_data/stain_associations.tsv")}
complete = sum(int(r["nuclei"]) for r in associations.values())
assert len(stains) == 6 and measurements == 1021 and complete == 417

def stain_stat(series, field):
    row = associations[series,field]
    return f"ρ = {float(row['spearman_rho']):.2f}, n = {row['nuclei']}"

para(f"Of 1,322 antibody measurements from 661 nuclei and their surrounding rings, {measurements:,} remained after excluding saturated regions "
     f"(Fig. 6K). The four fields from the LocalStudya2d6a6a8276176f8 culture yielded {complete} complete pairs. "
     f"Nuclear ZEB2 intensity correlated positively with perinuclear IBA-1 in both fields "
     f"({stain_stat('Iba1',1)} and {stain_stat('Iba1',2)}). "
     f"ZEB1 also correlated with IBA-1 ({stain_stat('ZEB1-Iba1',1)}). "
     f"ZEB2 showed little association with GFAP ({stain_stat('GFAP',1)}, Supplementary Table 6). "
     "Without matched negative controls or cell boundaries, these measurements cannot establish double positivity or validate tissue cell fractions.")
h("3.7 Classification at matched sequencing depth",2)
para('At 0.03×, genomic features in the seven paired specimens gave 59.5% accuracy and 55.5% macro-F1 on Illumina and 29.8% and 23.7% on nanopore sequencing. Including methylation and cell fractions on nanopore reads gave 41.7% accuracy and 29.0% macro-F1. Neither control was classified correctly in any of the 12 draws by this combined model. The paired macro-F1 difference from Illumina was −26.5 percentage points (two-sided P = 0.219, Supplementary Fig. 5F).')
para('Holding out one ALL case and one control together yielded 67.9% accuracy on both platforms, with macro-F1 of 63.1% for the Illumina genomic model and 40.3% for the combined nanopore model. Predicting ALL for every specimen would give 71.4% accuracy and 41.7% macro-F1. This imbalance makes accuracy alone difficult to interpret (Supplementary Table 11).')
depth_rows=src_table("analyses/depth_benchmark/paired/augmentation.tsv")
def macro_scores(task):
    row=matched_row(depth_rows,task=task,metric="macro_f1")
    return tuple(float(row[k]) for k in ("local","augmented","raw_p"))
lymph=macro_scores("ALL vs controls")
myelo=macro_scores("AML vs controls")
three=macro_scores("Three classes")
para(f'Among local donors, mean macro F1 for ALL versus controls was {lymph[0]:.1f}% using EB50 fractions and 41.3% using copy number and substitution proportions. For AML versus controls, the corresponding scores were {myelo[0]:.1f}% and 62.1%. Adding motif methylation to the cell fractions gave 75.1% and 73.2%, respectively. In the specimen-restricted tests, six of 36 ALL assignments and one of eight AML assignments equaled or exceeded the observed log gain for EB50 (Supplementary Table 11).')
para('When tested on GSE280090 alone, the locally fitted binary classifiers identified 11 of 12 ALL cases (91.7%, exact 95% confidence interval 61.5–99.8%) and 14 of 25 AML cases (56.0%, 34.9–75.6%). The series contained no controls, so external specificity could not be estimated.')
para(f'Adding the public cases to training reduced local ALL macro F1 to {lymph[1]:.1f}% (P = {lymph[2]:.3f}) and increased AML macro F1 to {myelo[1]:.1f}% (P = {myelo[2]:.3f}, Supplementary Fig. 5G). Across draws, AML recall increased from 61.1% to 91.7% while specificity decreased from 92.9% to 83.3%. The three-class score changed from {three[0]:.1f}% to {three[1]:.1f}% (P = {three[2]:.3f}). None of the five comparisons established a benefit of pooling. Only three local AML donors contributed to testing, and study origin partly tracked disease status because all controls came from this study.')
h("3.8 Regional modification and blast percentage",2)
para("Seventeen window–assay comparisons passed the 5% false discovery threshold for regional tests in GSE280090. Fifteen showed higher modification above the median blast percentage and two showed lower modification. At DPP6, mean modification rose from 14.8% to 54.1% at the CTCF window and from 17.3% to 61.9% at a transcription start 1,007 bp away (Supplementary Table 5). The two correlations with flow cytometry were 0.68 and 0.70. At SPHKAP the mean was 35.7% versus 82.4% across aspirate groups. At RGS7BP the same window tracked aspirate and flow measurements (r = 0.79 and 0.66) in overlapping patient sets.")
para("Pooling all families for adjustment retained the grouped associations at the DPP6 motif, SPHKAP and NADK. The DPP6 transcription start passed the pooled continuous test (q = 0.0067) but missed the pooled group threshold (q = 0.066). Within lineages, 16 regional group tests passed adjustment. None of the corresponding continuous tests passed. Some groups contained only three patients.")
para("Of 60,170 windows evaluable in 11 B-ALL and 25 AML cases, 516 were more modified and 174 less modified in B-ALL (Supplementary Table 5). The two sets mapped to 359 and 145 genes, respectively, among 15,321 tested genes. No biological process survived correction across 3,156 terms in both directions (minimum q = 0.277). The 586 non-overlapping representatives comprised 423 higher and 163 lower regions. All three local AML scores were negative, including LocalStudy6f449086d666035d, whereas four of six ALL scores were positive. The local difference was inconclusive (exact P = 0.107). The local ALL group was broader than the external B-ALL group, and the three AML samples included the two deepest libraries.")
para("The marrow library LocalStudy6f449086d666035d covered 366 of the 586 regions. Requiring two reads, five confident calls and three distinct CpGs retained 153 regions. Mean modification was 4.9% across 112 B-ALL-high regions and 88.1% across 41 B-ALL-low regions. Neither DPP6 window had coverage in this specimen. A single read spanned the SPHKAP window. The study has no passage series to assess whether the regional pattern persists during expansion in culture.")
h("3.9 Diagnostic information beyond paired specimens",2)
diagnostics = "analyses/multimodal_diagnosis/"
platform_scores = {(r["subset"], r["platform"], r["model"], r["sensitivity"]): r
                   for r in src_table(diagnostics+"additional_scores.tsv")}
platform_tests = {(r["contrast"], r["sensitivity"]):r for r in src_table(diagnostics+"platform_tests.tsv")}
fitted = {(r["cohort"], r["platform"], r["model"]):r for r in src_table(diagnostics+"scores.tsv")}
def full_assay_row(subset,platform):
    return platform_scores[subset,platform,"All ONT layers" if platform=="ONT" else "CNV + variants","Original"]
para("Ten Illumina and 16 Nanopore cellular libraries represented 18 donors (Table 2). Seven donors supplied matched training specimens. The test data comprised two blood draws from one AML donor, two Illumina-only controls, and three leukemia cases and five controls measured only by Nanopore. All three Nanopore-only cases were marrow specimens. The paired AML blood draws came from different dates.")
table2 = []
for name, subset in (("All additional specimens","All additional specimens"),("Blood AML and controls","Common peripheral-blood groups"),("Platform-exclusive donors","Platform-exclusive donors")):
    displayed=[]
    for platform in ("ONT","Illumina"):
        row=full_assay_row(subset,platform)
        gain="—" if row["gain_bits"]=="NA" else f'{float(row["gain_bits"]):+.2f}'
        displayed.append(f'{row["cases"]}/{row["controls"]}, {gain}')
    table2.append([name,*displayed])
caption("Table 2. | Frozen-model test cohorts. Each assay column gives leukemia/control counts and class-balanced predictive gain (bits).")
small_table(["Test set","Nanopore","Illumina"],table2,[3.7,2.0,2.0])
ctrl_test = platform_tests["Unpaired controls","Original"]
mixed_test = platform_tests["Common peripheral-blood groups","Original"]
bounded_test = platform_tests["Common peripheral-blood groups","Training range"]
para(f'Platform-exclusive controls gave an ONT-minus-Illumina difference of {float(ctrl_test["ont_minus_illumina_gain_bits"]):+.2f} bits in confidence assigned to the control diagnosis (two-sided exact P = {float(ctrl_test["p_two_sided"]):.3f}). Giving equal weight to the shared AML donor and the unrelated controls gave {float(mixed_test["ont_minus_illumina_gain_bits"]):+.2f} bits (P = {float(mixed_test["p_two_sided"]):.3f}). With test inputs bounded to the training ranges, the difference was {float(bounded_test["ont_minus_illumina_gain_bits"]):+.2f} bits (P = {float(bounded_test["p_two_sided"]):.3f}). A two-class Illumina score for strictly platform-exclusive donors is undefined because that group contained only controls (Table 2).')
ont_base=fitted["ONT blood and marrow","ONT","CNV + variants"]
ont_full=fitted["ONT blood and marrow","ONT","All ONT layers"]
para(f'In 16 Nanopore donors (six ALL, three AML, seven controls), including both CpG rates and EB50 fractions changed balanced accuracy from {100*float(ont_base["balanced_accuracy"]):.1f}% to {100*float(ont_full["balanced_accuracy"]):.1f}% in donor-held-out fits. Adding only the two global CpG rates yielded 32.5%. This analysis used the available sequencing depth, clinical variant calls and one held-out donor per diagnosis. Omitting cell fractions from this model increased balanced log loss by 0.69 bits per donor.')
h("4 Discussion")
para("The same shallow nanopore libraries supported broad copy-number profiles, estimates of cellular composition and measurements at regulatory sequences. Each depended on a different form of aggregation. Genomic intervals supplied read counts, sets of lineage markers supplied estimates of DNA fractions, and many occurrences of each motif supplied a spatial methylation profile. In an independent leukemia series, 630 of 648 differences between motif centers and flanks replicated. No individual motif center survived correction across disease comparisons. The former result establishes reproducibility of sequence-associated patterns. Disease specificity remains unresolved.")
para("Higher detection scores and lower fraction error favored different blood estimators. EB50 made fewer false-positive calls than stable-marker NNLS in the reserved set. Other estimators recovered fraction magnitudes more accurately. The 576 mixtures represented six donors and supplied positive examples for only five types. The 5% threshold defines this benchmark. Clinical limits of detection remain to be measured.")
para("B-lineage ranking, recovery of known fractions and measurement of blasts address different questions. A high B-lineage score can reflect normal B cells or leukemic cells with a similar methylome. Prospective validation needs simultaneous flow cytometry and sequencing from the same aliquot, with blood and marrow evaluated separately.")
para("The seven paired specimens included only one tumor entity. Quantifying the diagnostic contribution of each assay would require several independently confirmed tumor types, matched patients and a prespecified depth or cost.")
para("Platform differences reflect the fitted assays, acquisition depths and patient groups. Before subsampling, all paired leukemia specimens had greater nanopore depth than either paired control. One AML donor supplied both case measurements in the blood-only standardized test. A comparison of independent leukemia cohorts requires additional cellular leukemia cases on Illumina and matched acquisition depth and specimen type.")
para("A long read records methylation at two positions on one DNA molecule. It gives their linear separation but no measure of contact in the nucleus. The weak mean correlation within sites suggests that differences between genomic regions account for much of the aggregate association. A bulk read also lacks a cell label. In a preprint, Fu et al. (2026) used methylation markers to infer the cell of origin of variant-bearing reads in blood and brain. Applying this approach here would require independent lineage markers on the same read and validation with sorted cells at the observed depths. The region tested for differential methylation would have to be excluded from the assignment.")
para("CTCF occupancy varies with methylation at a subset of sites (Wang et al. 2012, Maurano et al. 2015). In IDH-mutant glioma, Flavahan et al. (2016) linked loss of CTCF insulation to altered enhancer contact and PDGFRA expression using conformation and perturbation experiments. Our donors showed a consistent methylation difference between binding classes defined in K562 cells. The independent HCT116 comparison gave little evidence for differential promoter acetylation. These annotations cannot establish CTCF occupancy, looping or transcription in our donors.")
para("ZEB1 and ZEB2 participate in hematopoietic differentiation (Wang et al. 2021). In our samples, depletion of methylation was stronger at ZEB1 peaks mapped in an external cell line than around genome-wide ZEB1 sequence matches. These annotations select different loci. Each ZEB factor also comes from a different cell line, so the profiles cannot isolate a difference between proteins. A shared E-box alone cannot determine which protein bound the DNA. Allele comparisons remain sparse and concentrated in one deeply sequenced specimen.")
para("Saied et al. (2012) reported promoter hypermethylation at DPP6 and SPHKAP in AML relative to normal marrow. Our comparison used blast measurements within a mixed leukemia cohort. Methylation can vary with cell composition and lineage, and these associations do not demonstrate altered transcription or factor occupancy. The histology comparison likewise depends on staining and tissue composition. The registry links cases but cannot confirm identical sequenced and imaged tissue blocks. This Illumina series alone cannot rank sequencing platforms.")
para("For native low-pass nanopore studies of cell composition, we recommend retaining the signal and calling 5mC and 5hmC when the chemistry supports both. Pooling the two marks improved recovery in neuronal mixtures. At 0.03×, cell fractions gave higher mean macro F1 than the full feature set in both local leukemia comparisons. Only two ALL and one AML specimen came exclusively from peripheral blood. Sample source could therefore contribute to separation from controls. Coverage, calibration and the available reference cell states constrain interpretation. Modification calls depend on sequence context and basecalling model (Kulkarni et al. 2026). The diagnostic value of these measurements needs testing in independent, specimen-matched cohorts.")
para("The public studies used different base callers, specimen types and coverage distributions. Reproducible center–flank differences may reflect conserved sequence context. A useful ranking can coexist with substantial classification error when the proportions of cell populations or disease classes change. Prospective testing requires independent, similarly processed controls and measured cell fractions.")
para("Archival material presents a particular challenge. Formalin fixation fragments DNA and can reduce measured methylation. Shorter molecules also limit the number of reads spanning a promoter and a distal motif. Adapted protocols have recovered useful methylation classifications from selected formalin-fixed, paraffin-embedded tumors (Feinberg-Gorenshtein et al. 2025). All 26 archival libraries in our study were sequenced on Illumina. We therefore cannot estimate the failure rate of nanopore sequencing in archived tissue.")
para("Prospective evaluation depends on close collaboration among hospital clinicians, pathologists and sequencing laboratories. Before fixation, the team could reserve a fresh or rapidly frozen aliquot whenever diagnostic tissue requirements permit. Recording the sampled compartment, tumor content, handling times and DNA integrity would allow investigators to distinguish preanalytical failure from low tumor signal.")
para("A prospective study could test shallow nanopore sequencing as an initial profile in routine cancer care. A broad gain or loss could prompt targeted cytogenetic testing. A lineage estimate at odds with morphology could prompt a review of tumor content or matched immunophenotyping. Candidate sequence variants would require confirmation at greater depth. The relevant outcomes are how often the profile changes the choice of follow-up test, how often that choice is confirmed, and the time and cost to reach a diagnosis.")
h("Data availability")
para("Primary analyses used OncoTracer v6.3.1 (https://github.com/cfarkas/oncotracer/releases/tag/v6.3.1). The additional read-depth comparison used v7.0.0 (https://github.com/cfarkas/oncotracer/releases/tag/v7.0.0). Supplementary Tables 1–6 provide the data for Figures 1–6. Supplementary Tables 7–12 follow the six supplementary figures in order. The workbook organizes each figure by panel. The original registry and identifiable clinical records are held by the responsible institution. An institutional access route for controlled participant-level sequencing data requires author confirmation.")
h("Ethics, funding and contributions")
para("The study records cite the Comité Ético Científico del Servicio de Salud Concepción, approval 26-03-16 (5 May 2026), and Hospital LocalLocalebdd7cf16983aa5b Grant Benavente resolution 005369 (13 May 2026). One consent entry (coded LocalLocal2a9e7f04d339fba9) requires reconciliation before submission. Consent and any applicable waiver must be verified by the investigators.")
para("Funding: FIC Capital Humano Avanzado en Inteligencia Artificial para el Biobío, Gobierno Regional del Biobío, through the OncoTracerAI project. The author line and affiliations follow the research report. The authors must confirm the final contributor roles, author list and conflicts of interest for the extended manuscript.")
para("The source report acknowledges use of Claude (Anthropic) for analysis, structure and English-language editing. OpenAI Codex assisted with code review, execution, table preparation and editing of this working version. The investigators are responsible for scientific interpretation, authorship and final text. Disclosure is also required in the submission cover letter.")
h("References")
refs=[
"Feinberg-Gorenshtein G, Grunwald A, Vermeulen C et al. Brain tumor classification from FFPE samples using nanopore methylation sequencing. NAR Cancer 2025;7:zcaf038. https://doi.org/10.1093/narcan/zcaf038",
"Pachitariu M, Rariden M, Stringer C. Cellpose-SAM: superhuman generalization for cellular segmentation. bioRxiv 2025. https://doi.org/10.1101/2025.04.28.651001",
"Ahmad O et al. Integrative molecular characterization of pediatric spinal ependymoma: the UK Children’s Cancer and Leukaemia Group study. Neurooncol Adv 2021;3:vdab043. https://doi.org/10.1093/noajnl/vdab043",
"Barton VN et al. Unique molecular characteristics of pediatric myxopapillary ependymoma. Brain Pathol 2010. https://doi.org/10.1111/j.1750-3639.2009.00333.x",
"Bockmayr M et al. Comprehensive profiling of myxopapillary ependymomas identifies a distinct molecular subtype with relapsing disease. Neuro Oncol 2022;24:1689–99. https://doi.org/10.1093/neuonc/noac088",
"Dickson GJ et al. HOXA/PBX3 knockdown impairs growth and sensitizes cytogenetically normal acute myeloid leukemia cells to chemotherapy. Haematologica 2013. https://doi.org/10.3324/haematol.2012.079012",
"Umeda M et al. A new genomic framework to categorize pediatric acute myeloid leukemia. Nat Genet 2024;56:281–93. https://doi.org/10.1038/s41588-023-01640-3",
"Vriend J et al. Ubiquitin proteasome gene signatures in ependymoma molecular subtypes. Int J Mol Sci 2022;23:12330. https://doi.org/10.3390/ijms232012330",
"Saied MH, Marzec J, Khalid S et al. Genome wide analysis of acute myeloid leukemia reveal leukemia specific methylome and subtype specific hypomethylation of repeats. PLoS One 2012;7:e33213. https://doi.org/10.1371/journal.pone.0033213",
"Margalit S, Abramson Y, Sharim H et al. Long reads capture simultaneous enhancer–promoter methylation status for cell-type deconvolution. Bioinformatics 2021;37:i327–i333. https://doi.org/10.1093/bioinformatics/btab306",
"Marchi F, Shastri VM, Marrero RJ et al. Epigenomic diagnosis and prognosis of Acute Myeloid Leukemia. Nat Commun 2025;16:6961. https://doi.org/10.1038/s41467-025-62005-4",
"Steinicke TL, Benfatto S, Capilla-Guerra MR et al. Rapid epigenomic classification of acute leukemia. Nat Genet 2025;57:2456–67. https://doi.org/10.1038/s41588-025-02321-z",
"Vermeulen C, Pagès-Gallego M, Kester L et al. Ultra-fast deep-learned CNS tumour classification during surgery. Nature 2023;622:842–49. https://doi.org/10.1038/s41586-023-06615-2",
"Oxford Nanopore Technologies. 2026c. Tumour methylation profiling data. https://epi2me.nanoporetech.com/tumour_methylation_profiling_2026.11/ (12 December 2026, date last accessed).",
"Gneiting T, Raftery AE. Strictly proper scoring rules, prediction, and estimation. J Am Stat Assoc 2007;102:359–378. https://doi.org/10.1198/016214506000001437",
"Winkler AM, Ridgway GR, Webster MA et al. Permutation inference for the general linear model. NeuroImage 2014;92:381–397. https://doi.org/10.1016/j.neuroimage.2014.01.060",
"Euskirchen P, Bielle F, Labreche K et al. Same-day genomic and epigenomic diagnosis of brain tumors using real-time nanopore sequencing. Acta Neuropathol 2017. https://doi.org/10.1007/s00401-017-1743-5",
"Xu H, Chien JF, Kozlenkov A et al. Postnatal conversion of methylcytosine to hydroxymethylcytosine reconfigures the human neuronal epigenome. Preprint 2026. https://doi.org/10.64898/2026.02.18.706675. Processed data: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE339321",

"Caggiano C, Celona B, Garton F et al. Comprehensive cell type decomposition of circulating cell-free DNA with CelFiE. Nat Commun 2021;12:2717. https://doi.org/10.1038/s41467-021-22901-x",
"De Ridder K, Che H, Leroy K et al. Benchmarking of methods for DNA methylome deconvolution. Nat Commun 2024;15:4134. https://doi.org/10.1038/s41467-024-48466-z",
"Duffield AS, Mullighan CG, Borowitz MJ. International Consensus Classification of acute lymphoblastic leukemia/lymphoma. Virchows Arch 2023;482:11–26. https://doi.org/10.1007/s00428-022-03448-8",
"Gu Z, Eils R, Schlesner M. Complex heatmaps reveal patterns and correlations in multidimensional genomic data. Bioinformatics 2016;32:2847–9. https://doi.org/10.1093/bioinformatics/btw313",
"Katsman E et al. Detecting cell-of-origin and cancer-specific methylation features of cell-free DNA from Nanopore sequencing. Genome Biol 2022;23:158. https://doi.org/10.1186/s13059-022-02710-1",
"Li Z, Albrechtsen A, Davies RW. Flexible read-aware genotype imputation from sequence using biobank sized reference panels. Nat Commun 2026;17:524. https://doi.org/10.1038/s41467-025-67218-1",

"Nordlund J, Bäcklin CL, Wahlberg P et al. Genome-wide signatures of differential DNA methylation in pediatric acute lymphoblastic leukemia. Genome Biol 2013;14:R105. https://doi.org/10.1186/gb-2013-14-9-r105",
"McNemar Q. Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika 1947;12:153–7. https://doi.org/10.1007/BF02295996",
"Oxford Nanopore Technologies. 2026b. Multiplex methylation whole genome sequencing. MMWG_9241_v114_revB, 19 November 2026. https://nanoporetech.com/resources/document-repository/document/multiplex-methylation-whole-genome-sequencing",
"Oxford Nanopore Technologies. 2026a. Dorado: modified basecalling. https://software-docs.nanoporetech.com/dorado/1.1.1/basecaller/mods/ (11 December 2026, date last accessed).",
"scvi-tools. MethylVI model documentation. https://docs.scvi-tools.org/en/latest/user_guide/models/methylvi.html (10 December 2026, date last accessed).",
"Kulkarni O, Mathew RJ, Jana R et al. Comprehensive benchmarking of tools for nanopore-based detection of DNA methylation. Nat Commun 2026;17:8685. https://doi.org/10.1038/s41467-026-75183-6",
"Simpson JT, Workman RE, Zuzarte PC et al. Detecting DNA cytosine methylation using nanopore sequencing. Nat Methods 2017;14:407–10. https://doi.org/10.1038/nmeth.4184",
"Castro-Mondragon JA et al. JASPAR 2022: the 9th release of the open-access database of transcription factor binding profiles. Nucleic Acids Res 2022;50:D165–73. https://doi.org/10.1093/nar/gkab1113",
"Lee I, Razaghi R, Gilpatrick T et al. Simultaneous profiling of chromatin accessibility and methylation on human cell lines with nanopore sequencing. Nat Methods 2020;17:1191–9. https://doi.org/10.1038/s41592-020-01000-7",
"Tian Y, McDonnell SK, Wu L et al. Fine mapping regulatory variants by characterizing native CpG methylation with nanopore long-read sequencing. HGG Adv 2026;7:100532. https://doi.org/10.1016/j.xhgg.2025.100532",
"Assi SA, Imperato MR, Coleman DJL et al. Subtype-specific regulatory network rewiring in acute myeloid leukemia. Nat Genet 2019a. https://doi.org/10.1038/s41588-018-0270-1",
"Assi SA, Bonifer C, Cockerill PN. Rewiring of the transcription factor network in acute myeloid leukemia. Gene Regul Syst Bio 2019b. https://doi.org/10.1177/1176935119859863",
"Roberts KG, Mullighan CG. The biology of B-progenitor acute lymphoblastic leukemia. Cold Spring Harb Perspect Med 2020. https://doi.org/10.1101/cshperspect.a034835",
"Laug D, Glasgow SM, Deneen B. A glial blueprint for gliomagenesis. Nat Rev Neurosci 2018. https://doi.org/10.1038/s41583-018-0014-3",
"Vue TY, Kollipara RK, Borromeo MD et al. ASCL1 regulates neurodevelopmental transcription factors and cell cycle genes in brain tumors of glioma mouse models. Glia 2020. https://doi.org/10.1002/glia.23873",
"Li H, Mar BG, Zhang H et al. The EMT regulator ZEB2 is a novel dependency of human and murine acute myeloid leukemia. Blood 2017. https://doi.org/10.1182/blood-2016-05-714493",
"Fu Y et al. Cell-type-resolved somatic variant discovery from bulk long-read sequencing. medRxiv [preprint] 2026. https://doi.org/10.64898/2026.09.01.26361966",
"Flavahan WA et al. Insulator dysfunction and oncogene activation in IDH mutant gliomas. Nature 2016. https://doi.org/10.1038/nature16490",
"Kuleshov MV et al. Enrichr: a comprehensive gene set enrichment analysis web server 2016 update. Nucleic Acids Res 2016. https://doi.org/10.1093/nar/gkw377",
"Maurano MT et al. Role of DNA methylation in modulating transcription factor occupancy. Cell Rep 2015. https://doi.org/10.1016/j.celrep.2015.07.024",
"Wang H et al. Widespread plasticity in CTCF occupancy linked to DNA methylation. Genome Res 2012. https://doi.org/10.1101/gr.136101.111",
"Wang J et al. Interplay between the EMT transcription factors ZEB1 and ZEB2 regulates hematopoietic stem and progenitor cell differentiation and hematopoietic lineage fidelity. PLoS Biol 2021. https://doi.org/10.1371/journal.pbio.3001394",
"ENCODE Project. ZEB1 ChIP-seq in GM12878, Richard Myers laboratory. https://doi.org/10.17989/ENCSR000BND",
"ENCODE Project. ZEB2 ChIP-seq in K562, Michael Snyder laboratory. https://doi.org/10.17989/ENCSR004GKA",
"Tian W et al. Single-cell DNA methylation and 3D genome architecture in the human brain. Science 2023. https://doi.org/10.1126/science.adf5357",
"Zhou J et al. Human body single-cell atlas of three-dimensional genome organization and DNA methylation. Science 2026. https://doi.org/10.1126/science.adx0673"]
for ref in sorted(refs, key=str.casefold):
    p=para(ref)
    p.paragraph_format.space_after=Pt(1)
    p.paragraph_format.line_spacing=1.0
    for run in p.runs:
        run.font.size=Pt(8.4)
    p.paragraph_format.left_indent=Cm(.23);p.paragraph_format.first_line_indent=Cm(-.23)
for figure_number in range(1, 7):
    add_figure_page(figure_number)

d.core_properties.title=title
d.core_properties.author="Vinka Azócar Drápela and Carlos Farkas"
d.core_properties.subject="Bioinformatics Original Paper · working manuscript for author review"
from human_genes import format_symbols
format_symbols(d)
d.save(P/"OncoTracer_Bioinformatics.docx")
print(P/"OncoTracer_Bioinformatics.docx")

# The figure exporter identifies an interpreter with the PDF library used throughout the paper.
pdf_interpreters = [os.environ.get("PAPER_PDF_PYTHON"), sys.executable, "LocalDisk66e19dbc80814b23/anaconda3/envs/lazyslide311/bin/python"]
for executable in filter(None, pdf_interpreters):
    if Path(executable).is_file() and subprocess.run([executable, "-c", "import pymupdf"], capture_output=True).returncode == 0:
        subprocess.run([executable, str(Path(__file__).with_name("manuscript_pdf.py"))], check=True)
        break
else:
    raise RuntimeError("Set PAPER_PDF_PYTHON to an interpreter with PyMuPDF to export vector figure pages")
