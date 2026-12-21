"""Short manuscript legends for the canonical figures."""
import json


def figure_caption(folder, paper, pages):
    if folder == "Fig1":
        return ("Figure 1. Copy number and methylation in low-pass genomes. "
                "(A) Copy-number profiles, depth and accepted calls in formalin-fixed, paraffin-embedded tissue. "
                "(B) t-SNE based on overlap of accepted alterations. Tumors without calls are shown separately. "
                "(C) Fresh specimens with paired libraries aligned by sample. Thin tracks show relative nanopore gains (red) and losses (blue) against controls. "
                "CNA bars show accepted event counts. Zero indicates no accepted events. NA indicates insufficient data for assessment. MARLIN (blood) and Sturgeon (central nervous system) show the top methylation class and its score on a 0–1 scale.")
    if folder == "Fig2":
        return ("Figure 2. Variant evidence across sequencing assays. (A) Bars count filtered somatic candidates by library. Dots mark coding single-nucleotide variants supported by independent read templates. "
                "(B) Matched Illumina and Oxford Nanopore libraries are compared at the same SNPs, separately for observed and imputed genotypes. Counts give the number of evaluable loci. "
                "(C) The matrix shows gene-overlapping copy-number gains and losses and read-supported coding variants. "
                "(D) Reference and alternate template counts are shown for selected variants. Unpaired tumor sequencing leaves somatic origin unresolved. (E) Each row links a candidate rearrangement to its supporting split templates (purple, tumor and teal, control) and the corresponding alignment in Supplementary Fig. 1. Pairs indicate overlapping loci without implying transcription or fusion direction.")
    if folder == "Fig3":
        return ("Figure 3. Lymphoma histology and variants of uncertain significance. (A) Representative hematoxylin-and-eosin fields are grouped by recorded lymphoma diagnosis. Insets show higher magnification. "
                "(B) Distinct ClinVar variants of uncertain significance (VUS) per case, stratified by genotype evidence. "
                "(C) Sequence consequences for VUS in the cancer-gene set are shown by evidence class. "
                "(D) Selected protein-changing VUS are annotated with case identifiers, supporting templates and population allele frequency. Clinical significance remains uncertain. "
                "(E) Each point represents one case. Nuclear staining is the fraction of tissue pixels classified as nuclear color, summarized across fields and sections. Colors match A. Lines show least-squares fits. Correlations use Pearson r with false discovery rates (q) across 78 continuous histology comparisons.")
    if folder == "Supp1":
        atlas = json.loads((paper/"Supp1/strong_fusions/figure_manifest.json").read_text())
        return (f"Supplementary Figure 1. Junction-spanning DNA reads and six-frame translations for {atlas['candidate_count']} candidate rearrangements. "
                f"Each panel (A–{atlas['overview_panels'][-1]['panel']}) shows one specimen and gene pair. The blue and green tracks show where the bold read aligns to each partner. "
                "Coordinates give observed breakend positions or ranges (GRCh38, 1-based). The orange triangle and dashed line mark the junction center. "
                "Violet marks overlapping alignments and gray marks unaligned bases. Dots extend beyond the read ends. MAPQ gives mapping quality for each partner. "
                "The lower rows translate a 93-nucleotide window of the bold read in both orientations. Asterisks mark stop codons. Expression of a fusion transcript remains unverified.")
    if folder == "Supp2":
        return ("Supplementary Figure 2. Coding coverage and evidence for putative pathogenic variants. "
                "(A) Fraction of coding bases covered by zero, 1–4, 5–9 or at least 10 high-quality templates per library. "
                "(B) Counts of ClinVar pathogenic or likely pathogenic observations retained after caller and read-level filtering. "
                "(C) Directly supported annotated variants are shown by gene, library and evidence class. "
                "(D) Reference and alternate template counts are shown for selected examples. Establishing germline origin requires a matched normal specimen.")
    decision = json.loads((paper / "Fig4/read_attention/source_data/decision.json").read_text())
    blood = json.loads((paper / "Fig4/provenance/blood_model_display.json").read_text())["bar_label"]
    if decision["blood"] == "encoder_BRM_consensus":
        blood = "the 50:50 mean of supervised encoder–decoder and Bayesian read-mixture estimates"
    cns = {"QP_simplex": "depth-weighted least squares constrained to nonnegative fractions summing to one",
           "NNLS_depth": "depth-weighted non-negative least squares",
           "NNLS_uniform": "unweighted non-negative least squares"}.get(decision["CNS"])
    if cns is None:
        raise ValueError("Add the selected CNS model's description to the manuscript legend")
    if folder == "Fig4":
        count = json.loads((paper/"Fig4/provenance/rendering.json").read_text())["matched_clinical_points"]
        clinical = (f"Blue dots show {count} verified matched clinical estimates." if count else
                    "No clinical percentage matched the specimen, date, cell type and DNA denominator.")
        return ("Figure 4. Cell composition from native DNA methylation. "
                "(A) t-SNE of 5mC and 5hmC at jointly covered CpGs in 26 of 27 libraries, colored by diagnosis. "
                f"(B, C) Blood and marrow from nine patients with leukemia and seven controls. EB50 is {blood}. Gray bars in C and E indicate lineage totals and colored bars indicate cell types. Black dots in C show nonnegative least squares (NNLS). {clinical} "
                f"(D–F) Central nervous system (CNS) DNA fractions were estimated by {cns} for 11 libraries from ten patient codes. "
                "The Tian atlas provides four lineages (D) and seven cell types (E). The Zhou atlas provides 38 states (F). "
                "Gray rows indicate insufficient coverage. Dots in F flag a 90% read-bootstrap interval wider than 30 percentage points or a 90th-percentile simulation error above 20 points. "
                "(G) Six patients with acute lymphoblastic leukemia (ALL) and seven peripheral-blood controls. Shapes identify specimen types. Bars show means ± SD. "
                "Of 17 types, we show the five with raw P < 0.05, monocytes and the next lowest P, ordered by two-sided unpaired Student’s t-test. HSC/MPP denotes hematopoietic stem cells and multipotent progenitors. "
                "The B-lineage analysis ranks cases and controls separately from the composition estimates.")
    if folder == "Supp3":
        return (paper/"Supp3/legends/Supplementary_Figure_3_caption.txt").read_text().strip()
    if folder == "Supp4":
        return ("Supplementary Figure 4. Detection of cell types in mixtures of known composition. Blood mixtures use held-out donors. CNS mixtures use the Tian and Zhou atlases under observed sequencing coverage. "
                "(A) Pooled recall as the calling threshold varies, with known presence fixed at 5%. "
                "(B) Precision and specificity across cell types at the 5% calling threshold. "
                "(C) Confusion matrices compare EB50 and the encoder–decoder (ED) on the same 576 blood mixtures and show the selected CNS fits. Each cell gives its count and percentage within the known class. For example, B, T and NK fractions of 50%, 30% and 20% estimated as 40%, 45% and 15% have absolute errors of 10, 15 and 5 percentage points (pp). Halving their sum counts each transfer once and gives a 15 pp mixture error. "
                "(D) The blood benchmark also includes stable-marker NNLS and the original NNLS from Figure 4C. All methods within a dataset use identical mixtures. Type-balanced recall and macro F1 give equal weight to each evaluable cell type.")
    if folder in ("Fig5","Fig6","Supp6"):
        stem="Figure_"+folder[-1] if folder.startswith("Fig") else "Supplementary_Figure_"+folder[-1]
        return (paper/folder/"legends"/(stem+"_caption.txt")).read_text().strip()
    if folder == "Supp5":
        return (paper/"Supp5/legends/Supplementary_Figure_5_caption.txt").read_text().strip()
    raise ValueError(folder)



def manuscript_legend(folder, paper, pages):
    number = int(folder[-1]) + (6 if folder.startswith("Supp") else 0)
    note = "Supplementary Tables 2 and 7." if folder == "Fig2" else f"Supplementary Table {number}."
    return figure_caption(folder, paper, pages) + " " + note
