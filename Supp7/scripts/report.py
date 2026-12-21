"""Write the Supplementary Figure 7 workbook from the plotted tables."""

import json
import sys
import pandas as pd


from study_paths import FIG, OUT8, LOCI


def read(name):
    return pd.read_table(OUT8 / (name + ".tsv"))


def sheets(brain):
    cohort = "CNS" if brain else "Blood / marrow"
    locus = "PDGFRA" if brain else "RUNX1"

    def in_cohort(name):
        d = read(name)
        if "cohort" in d:
            return d[d.cohort == cohort]
        return d[d.locus == locus]

    if not brain:

        def screen(name):
            return pd.read_table(FIG / "factor_screen" / (name + ".tsv"))

        results = screen("contrasts")
        positions = screen("positions")
        dots = positions[positions.volcano].sort_values(["p", "symbol"])
        yield "A Volcano", "Each row is a point. highlight_A marks q < 0.05 across 4,796 position tests. Blue indicates higher 5mC in ALL and red higher 5mC in AML. Gray indicates q ≥ 0.05. The ±5 percentage-point guides are descriptive.", dots
        models = dots[["matrix", "symbol"]].drop_duplicates()
        labels = models.assign(factor=models.symbol.str.split("::")).explode("factor")
        assert labels.factor.nunique() == 596 and models.matrix.nunique() == 697
        yield "A Factor names", "596 distinct factor names across 697 tested matrices. A paired motif contributes both names. Counts are case-insensitive JASPAR labels.", labels.sort_values(
            ["factor", "matrix"]
        )
        yield "B Site estimates", "Adjusted means (%) and contrasts (pp). Pointwise 95% intervals resample profiles within diagnosis, study and tissue. Blank sensitivities reflect insufficient coverage.", screen(
            "display_effects"
        )
        yield "A-B All positions", "Two marks and two positions per matched set. q_BY uses Benjamini–Yekutieli. q_joint pools these tests with 2,398 interactions. q uses BH on the 4,796 positions.", positions
        yield "A-B Interactions", "Adjusted near minus distant difference between ALL and AML. Reported if q < 0.05 across 2,398 interactions. Multiple rows can refer to one factor.", results.query(
            "q < .05"
        )
        yield "A-B All tests", "Two-sided tests within study and material. CTCF uses MA0139.1 in the same design and mark. Original Holm columns retained for comparison.", results
        yield "D-E Adjustments", "BH corrections within each family. Display flags identify selected contrasts. The tests cover primary reference comparisons, public cohorts and the six candidate AML domains.", screen(
            "panel_tests"
        )
        yield "A Motif models", "JASPAR matrix names can recur. Zero-hit models could not enter matching. A motif hit does not demonstrate binding.", screen(
            "models"
        )
        yield "A Eligibility", "More than 100 pairs, maximum absolute standardized mean difference ≤0.10 and ≥50 calls per position class in every leukemia profile.", screen(
            "eligibility"
        )
        yield "B Sensitivity", "Effects in percentage points. LOO drops one profile at a time. Excluding CTCF removes overlapping supported CTCF windows before matching. Local P is unadjusted.", screen(
            "sensitivity"
        )
        yield "B B-ALL vs AML", "GSE280090 subset, 11 B-ALL and 25 AML. BH across 2,398 interactions and separately across 4,796 components. Reuses profiles from the pooled screen.", screen(
            "public_B_ALL"
        )
        yield "C Hi-C maps", "Median across donors of log2 mean observed over expected. Positions in kb relative to the nearest 50 kb cut. GSE222679 supplies the displayed B-ALL maps.", screen(
            "maps"
        )
        yield "C Paired bins", "Reciprocally mapped motif pairs. Both positions require complete coverage within 500 kb on each side in all 52 public maps.", screen(
            "contact_qc"
        )
        yield "C Insulation", "One value per donor. GSE243299 refers to the Hi-C subset GSE243298. Reduction (%) = 100 × [1 − 2^(near − distant)]. Tests use log ratios.", screen(
            "insulation"
        )
        yield "C Contact tests", "First group minus second in near minus distant log2 contact ratio. Exact two-sided donor permutations within study. BH across 16 contrasts including all previously inspected motif sets.", screen(
            "contact_tests"
        )
        yield "E EBF1 and other loci", "Uncentered methylation in six AML-map domains. EBF1 is the post hoc illustration. Coordinates are GRCh38 except where marked.", read(
            "example_AML_methylation"
        )

        def position_table(name):
            return pd.read_table(FIG / "position_results" / (name + ".tsv"))

        yield "E Joint domain tests", "ALL minus AML within study and specimen strata. All assignments, two-sided. BH across six candidate AML intervals and two marks. Original Holm values retained.", position_table(
            "joint_loci"
        )
        yield "E By-cohort tests", "ALL minus AML in percentage points controlling for specimen type. Two-sided permutations within specimen, Holm across six loci, two marks and two cohorts.", read(
            "example_AML_tests"
        )
        yield "E EBF1 contact map", "Median log2 observed over expected in five E-MTAB-13122 AML references. Native hg19 chromosome 5 bin starts.", read(
            "example_AML_contacts"
        )
        yield "Hi-C map records", "Every input map. Sorted cell populations from three healthy donors are averaged by donor before analysis.", read(
            "remap_cohorts"
        )
        yield "D Replication", "Boundary minus interior difference in percentage points. Omit columns show the range after dropping one participant or accession at a time.", read(
            "boundary_checks"
        )
        yield "D Individuals", "One paired comparison per participant or public profile. A missing value indicates insufficient paired coverage.", read(
            "boundary_replication"
        )
    else:
        motifs = pd.read_table(OUT8 / "motifs.tsv.gz")
        selected = motifs[motifs.ChIP & ~motifs.dup & motifs.valid]
        yield "F Hi-C", "Reference contact counts at 50 kb resolution. Expected is the mean at equal separation.", in_cohort(
            "HiC"
        )
        yield "F Domains", "Cortex TADs in the PDGFRA region.", in_cohort("domains")
        yield "F Genes", "Selected RefSeq transcription starts, GRCh38.", in_cohort("genes")
        _, _, c, lo, hi = LOCI[locus]
        yield "F Motifs", "Supported CTCF motifs. Strand 1 is forward and -1 reverse.", selected[
            (selected.chr == c) & selected.mid.between(lo, hi)
        ]
        yield "F Nanopore", "Participant means in percent at 50 kb resolution. Empty values represent insufficient coverage.", in_cohort(
            "locus_means"
        )
        yield "F Bin counts", "Call numerators and denominators by specimen. m and h denote 5mC and 5hmC.", in_cohort(
            "locus_libraries"
        )
        d = read("distance").query("strength=='All' and reference in ['GM12878','Cortex']").copy()
        d["center_kb"] = (d.mid_kb // 20) * 20 + 10
        d = d.groupby(["reference", "center_kb"], as_index=False)[["motifs", "supported"]].sum()
        d["percent"] = 100 * d.supported / d.motifs
        yield "ChIP support", "Fraction of sequence motifs overlapping an ENCODE peak at each distance from the nearest boundary.", d
    if brain:
        yield "Primary results", "Four original signed-rank tests with Holm values. Panel D reports BH on the same four P values. Means are participant-level percentages.", read(
            "comparisons"
        ).query(
            "primary==True"
        )
    yield "Participants", "Matched boundary and interior measurements. Empty values did not meet the coverage requirement.", in_cohort(
        "by_person"
    ).query(
        "method=='Pooled' and design in ['GM12878 20 kb','Cortex 20 kb']"
    )
    yield "Profiles", "Study means and standard errors by position relative to the motif center.", in_cohort(
        "profiles"
    )
    if brain:
        yield "Sensitivity", "Low and high are 95% bootstrap limits. Holm correction is within the indicated family.", in_cohort(
            "sensitivity_tests"
        )
        yield "Cohorts", "Exact sign tests. Modified denotes the total signal. Counts are evaluable units. Locus and Genome tests have distinct Holm corrections.", in_cohort(
            "extension_tests"
        )
        yield "Local contact ratios", "One row per reference Hi-C map. Ratios compare contacts across and within the boundary.", in_cohort(
            "public_contacts"
        )
        yield "By distance", "Crossing and flanking counts by distance from the nearest 50 kb boundary cut.", in_cohort(
            "contact_distances"
        )
        yield "External profiles", "Candidate public profiles before coverage filters. Single mark assays cannot resolve 5hmC.", in_cohort(
            "public_inputs"
        )
        yield "Units", "Within-profile comparisons. Repeat local specimens were averaged within participant.", in_cohort(
            "combined_units"
        )
        yield "Counts", "Numerators, denominators and inclusion flags before averaging replicates.", in_cohort(
            "combined_counts"
        )
        yield "Libraries", "Study codes. Library counts refer to autosomal calls. The donor field groups repeat specimens.", in_cohort(
            "libraries"
        )
        yield "Reference maps", "Unique endpoints after chromosome end filters. Motif counts precede matching.", read(
            "reference_maps"
        )
        yield "Designs", "Matched sets, number of pairs and represented endpoints.", read("designs")
        yield "Balance", "Standardized covariate differences. Chromosome, promoter and island status match exactly.", read(
            "balance"
        )
        pairs = read("pairs")
        yield "Primary pairs", "Original zero-based indices of eligible motifs in the atlas, for both reference maps.", pairs[
            pairs.design.isin(["GM12878 20 kb", "Cortex 20 kb"])
        ]
        yield "Library counts", "Call and site counts per library. The primary pooled comparisons require 50 calls in each set.", in_cohort(
            "by_library"
        )
        yield "Chromosome check", "Mean contrast after excluding each autosome in turn.", in_cohort(
            "leave_chr_out"
        )
    raw = json.loads((FIG / "provenance/public_sources.json").read_text())
    if not brain:
        raw.update(json.loads((FIG / "provenance/gse115896.json").read_text()))
        raw.update(json.loads((FIG / "provenance/blood_sources.json").read_text()))
    items = [dict(file=k, **v) for k, v in raw.items()]
    for key in (
        ("GSE280038", "GSE289246")
        if brain
        else ("GSE280090", "GSE304784", "GSE222679", "GSE243299", "GSE243298")
    ):
        items.append(dict(file=key, url="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=" + key))
    if brain:
        items.append(
            dict(
                file="EPI2ME", url="https://epi2me.nanoporetech.com/tumour_methylation_profiling_2026.11/"
            )
        )
    else:
        items.append(
            dict(file="Ghebrechristos et al. (2026)", url="https://doi.org/10.1158/2643-3230.BCD-25-0315")
        )
        items.append(
            dict(file="Mulet-Lazaro et al. (2024)", url="https://doi.org/10.1038/s41467-024-49811-y")
        )
    yield "Sources", "Public inputs, URLs and digests. Study measurements remain private.", pd.DataFrame(
        items
    )


def supplementary():
    """D and G use the same cohort-level measurement schema."""
    brain = {name: (note, df) for name, note, df in sheets(True)}
    for name, note, df in sheets(False):
        if name in brain:
            assert name in {"Participants", "Profiles", "Sources"}
            _, other = brain.pop(name)
            df = pd.concat([df, other], ignore_index=True).drop_duplicates()
        yield name, note, df
    for name, (note, df) in brain.items():
        yield name, note, df


if __name__ == "__main__":
    sys.path.insert(0, str(FIG.parent / "run_settings/paper_figures"))
    from write_source_book import write_book

    frames = list(supplementary())
    assert next(len(df) for k, _, df in frames if k == "Primary pairs") == 10079
    write_book(
        FIG / "Supplementary_Figure_7_source_data.xlsx", "Supplementary Figure 7", frames, supp=True
    )
