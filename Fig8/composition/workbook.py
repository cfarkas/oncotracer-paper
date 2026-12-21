"""Data dictionary and tables for the composition figure. No clinical identifiers."""

from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent / "results"
NOTES = {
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
        "Values in pp. Observed = site minus flank. Expected uses the matching covered bins. Residual = observed minus expected. Control profiles do not enter subtype tests.",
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
            h["predicted"] = h.Observed - h.Residual
            yield "EBF1 components", "Within specimen types, B-ALL versus AML for GSE280090. Signed differences are in percentage points. Expected contrast equals measured minus residual.", h.reset_index()
