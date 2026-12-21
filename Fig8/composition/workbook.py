"""Data dictionary and tables for the composition figure. No clinical identifiers."""

from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent / "results"
NOTES = {
    "marker_samples": (
        "D Samples",
        "This Study. Each column corresponds to one person in the order of panel B. GRCh38 positions count once. Only confident calls contribute. The denominator includes only covered sites.",
    ),
    "marker_signal": (
        "D CpG signal",
        "Dot color gives the mean of per-CpG modification percentages. Diameter grows with log10(covered sites). A ring marks a top-three EB50 DNA share in that sample. The state describes the reference, not the cellular source of a read.",
    ),
    "marker_bands": (
        "D Heatmap",
        "Each state has 12 bands of similar CpG count. Band 1 at the bottom has the lowest signed reference contrast. Gray indicates no confident calls. The mean over measured CpGs weights each site once.",
    ),
    "marker_regions": (
        "D Marker regions",
        "GRCh38, 0-based, end exclusive. Reference contrast is the state percentage minus the mean for the other 16 states. The greatest absolute contrast assigns the state. A vertical bar joins tied states. Totals count shared positions once.",
    ),
    "state_means": (
        "Predicted contributions",
        "This Study. Group means of each EB50 share and its signed term in the prediction. Rank 1 is the largest absolute mean. People leading counts participants whose largest term came from that state.",
    ),
    "state_associations": (
        "Measured associations",
        "This Study. Rank correlation of the cell fraction with the measured site–flank difference within diagnosis and material. Exact two-sided tests. Benjamini–Hochberg over 136 pairs per analysis. Singletons carry no information.",
    ),
    "state_contributions": (
        "Individual predictions",
        "This Study. Each state contributes its EB50 fraction × reference site–flank difference. Sum contribution_pp over 17 states to recover the expected difference for each profile and factor. A residual cannot be partitioned by state.",
    ),
    "design": (
        "Design",
        "Autosomal 1 kb bins. Both estimators use the same markers. Site and flank unions can overlap between factors.",
    ),
    "states": (
        "States",
        "Fitting profiles and accessions for each EB50 state. HSC/MPP denotes hematopoietic stem and multipotent progenitor cells.",
    ),
    "cell_groups": (
        "Single-cell atlas",
        "Mean centered modification in each class of GSE303678 cell groups. Rank by SD across classes. ",
    ),
    "reference_contrasts": (
        "Sorted atlas",
        "Site minus flank in percentage points (pp) by reference state. ",
    ),
    "mixtures": (
        "Mixtures",
        "Same target under three fraction estimates. Mean root mean squared error in pp by mask. The 576 examples per set reuse sorted donors.",
    ),
    "coverage": (
        "Coverage",
        "One coded unit per profile. PB, peripheral blood. BM, marrow. Mixed, both listed. Calls count all confident states. Precursor percentage sums four fitted states.",
    ),
    "prediction": (
        "Prediction",
        "Mean squared error (MSE) in fraction units. Gain equals reassigned minus observed MSE. Permute whole mixtures. BH within primary or sensitivity family. Bootstrap limits resample people.",
    ),
    "participants": (
        "Person-level error",
        "Own, expected under reassignment including identity, and cohort-mean mixture MSE on the same observed bins. Multiply gain by 1,000 for plot.",
    ),
    "loss_matrix": (
        "All assignments",
        "Apply the source composition to the recipient methylome. Same source and recipient is the observed pairing.",
    ),
    "zhou_regions": (
        "Variation",
        "GSE326618. Fifth of between-state SD after matching mean methylation band and probe count. Q increases with variation.",
    ),
    "specificity": (
        "Model comparisons",
        "Q = 0 uses all covered site bins. Q = 1–5 uses bins shared with the Zhou reference. Gains = 100 × (1 − own MSE / comparator MSE).",
    ),
    "model_tests": (
        "Paired tests",
        "Mean relative MSE gain (%) or difference in gain (pp). Two-sided paired sign flips and BH across eight. 95% intervals use 20,000 whole-profile draws.",
    ),
    "factor_coverage": (
        "Factor coverage",
        "Minimum covered 1 kb bins across all 52 profiles for a factor and its flanks. Require both counts ≥50.",
    ),
    "factor_values": (
        "B-C Modification",
        "Site and flank columns are percentages. Observed = measured site minus flank. Expected = difference predicted by the mixture on the same covered bins. Residual = observed minus expected. All differences are in pp.",
    ),
    "contrasts": (
        "B-C Subtype tests",
        "Within-material ALL minus AML (pp). BH over 294 per comparison. q_all_primary covers 882. No tests for descriptive checks. Leave-one-out range and public bootstrap limits.",
    ),
    "transfer": (
        "Direction check",
        "Fix the public discovery directions. Relabel local diagnoses within specimen, keeping the factor vector intact. Count test is one-sided. Signed mean is two-sided in pp.",
    ),
    "spatial_checks": (
        "EBF1 spatial checks",
        "All = no deletion. Numeric rows exclude one autosome. Mask CNA excludes local bins overlapping accepted Figure 1 copy-number events.",
    ),
    "fraction_sensitivity": (
        "Estimator checks",
        "Change only the fractions. Full-depth regional observations are fixed, including for the 0.03× fraction draws. Residual ALL minus AML in pp.",
    ),
    "AML_pairs": (
        "Paired AML populations",
        "GSE63409 removed from the reference. Projection onto a myeloid axis for paired blast and stem fractions. Coordinates are unbounded and are not proportions.",
    ),
    "AML_paired_test": (
        "Paired AML test",
        "Exploratory paired difference. Low and high are 95% bootstrap limits. The two-sided P value is from all paired sign flips.",
    ),
}


def frames():
    assert set(NOTES) == {p.stem for p in BASE.glob("*.tsv")}
    for stem, (name, note) in NOTES.items():
        df = pd.read_table(BASE / (stem + ".tsv"))
        yield name, note, df
        if stem == "contrasts":
            h = df.query("scenario=='Binding regions' and factor=='EBF1'").pivot(
                index="study", columns="contrast", values="estimate"
            )
            h["Expected"] = h.Observed - h.Residual
            yield "EBF1 components", "ALL minus AML within specimen types (B-ALL in GSE280090). Percentage points. Subtract the prediction from the measured difference to obtain the residual.", h[["Observed", "Expected", "Residual"]].reset_index()
