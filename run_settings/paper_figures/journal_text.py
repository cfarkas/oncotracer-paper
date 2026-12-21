"""Journal-specific editorial material. The detailed results come from the same study text."""

ADMIN = (
    "PhD Program in Artificial Intelligence, Universidad de Concepción, Universidad Católica de la "
    "Santísima Concepción, Universidad del Bío-Bío and Universidad Técnica Federico Santa María, "
    "Concepción, Chile"
)
LAB = (
    "Laboratorio de Investigación en Ciencias Biomédicas, Facultad de Medicina, Universidad Católica "
    "de la Santísima Concepción, Alonso de Ribera 2850, Casilla 297, Concepción 4090541, Chile"
)
NAR_TITLE = "Low-pass nanopore sequencing reveals cell composition and methylation at regulatory motifs"
GB_TITLE = (
    "Low-pass nanopore sequencing captures copy number, cell composition and reproducible methylation at transcription factor motifs in cancer"
)

NAR_ABSTRACT = (
    "Low-pass whole-genome sequencing often leaves too few reads at individual sites to estimate DNA "
    "methylation. We asked which signals can be recovered by grouping observations across cell-type markers "
    "and transcription factor motifs. We analyzed 27 native nanopore libraries from blood, bone marrow and "
    "solid tissue at a median depth of 0.17×. Across 576 mixtures generated from six held-out donors, blood "
    "cell detection at a 5% threshold reached 79.0% precision and 87.0% recall. Five of 17 reference types "
    "were present in these mixtures. In neuronal mixtures, pooling 5-methylcytosine and 5-hydroxymethylcytosine "
    "reduced mean fraction error from 29.3 to 18.2 percentage points. Methylation differed between motif "
    "centers and flanking DNA for 648 of 754 profiles in blood and marrow. Of these, 630 showed the same "
    "direction and passed the significance threshold in 38 independent leukemia samples. No individual "
    "motif center distinguished disease groups after correction across 6,032 tests. These results support "
    "retaining native methylation calls from shallow genomes for estimating cellular composition and "
    "characterizing sequence-associated modification. Disease specificity requires validation in larger, "
    "tissue-matched cohorts."
)
GB_ABSTRACT = {
    "Background": (
        "Low-pass whole-genome sequencing can identify broad copy-number changes in tumors. "
        "We asked how much additional information about cell composition and regulatory sequences "
        "can be recovered from native DNA methylation in the same reads."
    ),
    "Results": (
        "We analyzed 27 nanopore libraries at a median depth of 0.17× and 37 Illumina libraries. "
        "Among 78 continuous histology comparisons in 17 Illumina-sequenced lymphomas, only nuclear "
        "staining area and copy-number event count correlated after correction (r = 0.77, q = 0.023). "
        "In 576 mixtures from six held-out donors, blood cell detection reached 79.0% precision and "
        "87.0% recall at a 5% threshold. Five of 17 reference types had positive examples. "
        "Methylation differed between motif centers and flanking DNA for 648 of 754 profiles in blood "
        "and marrow. Of these, 630 replicated in 38 independent leukemias. No individual motif center "
        "passed correction across 6,032 disease comparisons. Adjacent CpGs changed state less often at reference binding sites than in flanks for 123 of 149 factors. A methylation score correlated with blast percentage by flow cytometry in B-cell acute lymphoblastic leukemia (n = 10, ρ = 0.84, q = 0.012). Each sample’s estimated cell mixture predicted regional methylation more accurately than reassigned mixtures in 15 of 16 study profiles and 29 of 36 public profiles."
    ),
    "Conclusions": (
        "Retaining native methylation calls extends shallow cancer genome profiling to cellular composition "
        "and reproducible sequence-associated patterns. Prospective studies should test whether these "
        "measurements help select confirmatory assays in routine oncology."
    ),
}
KEYWORDS = (
    "Low-pass whole-genome sequencing, nanopore sequencing, DNA methylation, hydroxymethylation, "
    "cell-type deconvolution, transcription factor motifs, leukemia, central nervous system tumors"
)
CONCLUSIONS = (
    "Low-pass nanopore sequencing can place broad copy-number changes in the context of the "
    "cells contributing DNA to a tumor specimen. The same reads preserve the spacing of modified "
    "CpGs and allow comparison of methylation at regulatory sequences with that expected from "
    "the cell mixture. Retaining these calls makes it possible to revisit a shallow genome as "
    "cell references improve. A prospective test of clinical value is whether this information "
    "helps select confirmatory assays while conserving diagnostic tissue."
)
ETHICS = (
    "The study records cite approval 26-03-16 from the Comité Ético Científico del Servicio de Salud "
    "Concepción (5 May 2026) and Hospital LocalLocalebdd7cf16983aa5b Grant Benavente resolution 005369 (13 May 2026). "
    "The investigators must verify consent or an applicable waiver for each participant. One record remains unresolved."
)
PUBLICATION = (
    "The investigators must confirm permission to publish the coded case descriptions and images."
)
FUNDING = (
    "This work was supported by the Gobierno Regional del Biobío through FIC Capital Humano Avanzado en "
    "Inteligencia Artificial para el Biobío, OncoTracerAI project."
)
ROLES = (
    "The byline follows the investigators’ source report. The author list, order and individual "
    "contributions to the expanded study await confirmation."
)
INTERESTS = "The authors’ competing interest declarations are pending."
AI = (
    "The original study report disclosed use of Claude (Anthropic) for analysis, organization and "
    "English editing. OpenAI Codex assisted with programming, code review, analysis, data visualization, "
    "table preparation and manuscript drafting and editing. The investigators retain responsibility for "
    "the analyses, interpretation and final text."
)
STUDY = (
    "This observational study used previously collected clinical specimens and public methylomes. "
    "We evaluated cell-type estimates in mixtures with known composition, tested associations with "
    "recorded diagnoses and assessed reproducibility in independent datasets. The available libraries "
    "determined the sample sizes."
)
REAGENTS = (
    "We used native nanopore sequencing for modification calls and Illumina sequencing for short-read "
    "comparisons. Primary leukemia cultures used methylcellulose followed by StemSpan medium. Fluorescence "
    "imaging used a Leica microscope with antibodies against ZEB1, ZEB2, CD20, CD3, Ki-67, MYC, actin, "
    "IBA-1 or glial fibrillary acidic "
    "protein (GFAP) and the nuclear stain 4′,6-diamidino-2-phenylindole (DAPI)."
)
RESOURCES = (
    "The biological materials comprised peripheral blood, bone marrow, tumor tissue and primary "
    "cultures. The sorted blood and brain reference profiles and leukemia replication samples "
    "came from publicly archived studies identified below. The cell-line binding profiles were "
    "external annotations. Binding was not measured in the clinical specimens."
)
STATISTICS = (
    "Clinical comparisons used the participant identified by study code as the unit of analysis. Repeated read draws "
    "and synthetic mixtures assessed sampling variability conditional on the available profiles. For each "
    "cell type, precision equals true positives divided by all positive calls, recall equals true positives "
    "divided by known positives, and F1 is their harmonic mean. Specificity is the proportion of known "
    "negatives correctly classified. Total variation error is half the sum of absolute differences between "
    "estimated and known percentages. Individual analyses below specify the comparisons, resampling units "
    "and adjustments for multiple testing."
)
GB_COHORT = (
    "The study comprised 26 formalin-fixed, paraffin-embedded (FFPE) and 11 fresh Illumina libraries, "
    "plus 27 native nanopore libraries from blood, bone marrow and solid tissue. Seven specimen pairs "
    "were profiled on both platforms. The nanopore comparisons included acute lymphoblastic leukemia "
    "(ALL), acute myeloid leukemia (AML), central nervous system (CNS) tumors and blood controls. "
    "We measured 5-methylcytosine (5mC) and 5-hydroxymethylcytosine (5hmC) at covered cytosine–guanine "
    "dinucleotides (CpGs)."
)
GB_MODELS = (
    "We combined 247 purified blood profiles from nine studies into 17 reference types. Each EB50 estimate "
    "is the mean of a supervised encoder–decoder (ED) estimate and a Bayesian read mixture (BRM) estimate. "
    "We compared this fixed average with a bulk variational autoencoder (bVAE), stable-marker nonnegative "
    "least squares (SM-NNLS) and the individual components. The reporting set comprised 576 mixtures made "
    "from six donors excluded from fitting and selection. Each mixture had a known composition and "
    "one of 12 coverage patterns measured in clinical libraries."
)
ABBREVIATIONS = [
    ("5hmC", "5-hydroxymethylcytosine"),
    ("5mC", "5-methylcytosine"),
    ("ALL", "acute lymphoblastic leukemia"),
    ("AML", "acute myeloid leukemia"),
    ("AUC", "area under the receiver operating characteristic curve"),
    ("B-ALL", "B-lineage acute lymphoblastic leukemia"),
    ("BRM", "Bayesian read mixture"),
    ("bVAE", "bulk variational autoencoder"),
    ("CNS", "central nervous system"),
    ("CpG", "cytosine followed by guanine on the same DNA strand"),
    ("CTCF", "CCCTC-binding factor"),
    ("DW-NNLS", "depth-weighted nonnegative least squares"),
    ("EB50", "equal-weight average of encoder–decoder and Bayesian read mixture estimates"),
    ("ED", "encoder–decoder"),
    ("ENCODE", "Encyclopedia of DNA Elements"),
    ("FFPE", "formalin-fixed, paraffin-embedded"),
    ("GEO", "Gene Expression Omnibus"),
    ("H&E", "hematoxylin and eosin"),
    ("MPE", "myxopapillary ependymoma"),
    ("NK", "natural killer"),
    ("pp", "percentage points"),
    ("QP", "quadratic programming"),
    ("SM-NNLS", "stable-marker nonnegative least squares"),
    ("SNP", "single-nucleotide polymorphism"),
    ("SNV", "single-nucleotide variant"),
    ("VUS", "variant of uncertain significance"),
]
ALT = {
    1: (
        "Copy-number profiles align by chromosome across tumor samples. A map groups archival samples "
        "by shared altered intervals. Adjacent depth and classifier columns distinguish assay availability from calls."
    ),
    2: (
        "Library bars count variant candidates. Dots and locus-level read evidence identify the smaller "
        "subset of coding variants with independent template support. A strip summarizes 14 breakpoint candidates."
    ),
    3: (
        "Paired tissue views show lymphoma morphology. Variant counts are grouped by evidence level. "
        "Nuclear staining area increases with the number of called copy-number changes across linked cases."
    ),
    4: (
        "Blood and brain methylation profiles separate on a two-dimensional map. Bars show estimated DNA "
        "fractions by cell type. The heatmap compares 38 reference states across 11 brain tumor libraries. "
        "The final row compares seven blood cell types in acute lymphoblastic leukemia and controls."
    ),
    5: (
        "Methylation at predicted regulatory sites differed from nearby DNA in blood and marrow "
        "from nine patients with leukemia and seven controls. None of the individual disease contrasts at motif centers passes the full correction."
    ),
    8: (
        "EB50 predicts the difference in CpG modification between reference factor sites and nearby DNA. "
        "The EBF1 B-ALL minus AML difference is −3.78 percentage points. The mixture predicts −2.05, leaving a residual of −1.73. "
        "Both heatmaps order participants by AML, ALL and control status, with tracks for diagnosis and source. "
        "Violins compare eight factors. A dot plot groups 140,278 marker CpGs by 17 reference cell types in 16 study profiles. "
        "Rings mark each sample’s three largest EB50 fractions. Modification at naïve and memory B-cell markers is lower in ALL. "
        "E shows the network, validation curves and nine study predictions. In F, blue increases the ALL score and red decreases it. Bars rank the mean absolute SHAP contributions. G compares balanced accuracy and macro F1 for each marker set alone. H compares five classifiers in both cohorts."
    ),
    7: (
        "Five-CpG patterns on single reads illustrate two of six candidate regions. A scatterplot compares "
        "changes between adjacent CpGs near reference binding sites in study specimens and four public "
        "tumors. Heatmaps show cell groups and reference states."
    ),
    6: (
        "The upper row shows marrow with a chromosome 21 gain and lower relative depth on 3q. The lower "
        "row shows a central nervous system tumor with higher relative depth on chromosomes 9 and 18. "
        "Each marrow image row shows the DAPI, green and red channels alongside the merged image. The bars show the percentages with high and low fluorescence for each marker and scan. The CNS read heatmaps link promoter and CTCF modification. "
        "The CNS culture images include magnified insets. Boxplots show background-corrected fluorescence. "
        "Dots represent nuclei or surrounding rings with no saturated pixels in the measured antibody channel."
    ),
}

PAPER_URL = "https://github.com/cfarkas/oncotracer-paper"
COHORT_LINK = "(https://doi.org/10.5281/zenodo.25469261)"
COHORT_REFERENCE = (
    "We repeated the cell fraction estimates and binding-region comparisons with the cohort command "
    "in OncoTracer v8.0.0 (commit 45f17d9) using cohort reference v1 "
    f"{COHORT_LINK}. "
    "Across 27 study libraries and 36 public profiles, the largest absolute change in an estimated "
    "blood fraction was below 0.005 percentage points. All 882 measured and residual contrasts "
    "retained their significance status at a false discovery rate of 5%. "
    "The reference stores the genomic windows assigned to each factor and its flanks. "
    "It contains neither the individual ChIP-seq tracks nor the SCRIPro software. "
    f"The study scripts at {PAPER_URL} include an example "
    "that reproduces the 294 public comparisons using GSE280090."
)
