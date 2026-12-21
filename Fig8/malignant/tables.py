"""Source data for the leukemia score and factor methylation panels."""

from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent / "results"
NOTES = {
    "comparisons": (
        "Score comparisons",
        "Tests for all eligible factors. Summary marks the subset used in secondary checks. BH within each family. Marrow uses an exact rank sum. See B-C Figure tests for the display selection.",
    ),
    "inventory": (
        "Libraries",
        "All 64 study libraries. Both indices are unbounded scores. The 11 CNS tissue libraries lack a suitable leukemia reference and 37 conventional libraries have no CpG calls. No library received a malignant DNA percentage.",
    ),
    "profiles": (
        "Reference scores",
        "One unit of slope equals 100 score units. The interval is the middle 95% of 2,500 chromosome resamples. PB, peripheral blood. BM, marrow. Flow and aspirate values are percentages of cells, where reported.",
    ),
    "clinical": (
        "Blast associations",
        "Rank correlations conditional on material. q_all uses 24 exploratory tests across axes, reference gaps, backgrounds and assays. q_pair covers only the two flow tests at gap 0.20. Intervals use 5,000 stratified resamples.",
    ),
    "ranked_sites": (
        "Ranked site data",
        "Measured 5mC plus 5hmC as a percentage of called CpGs, averaged over covered regions. Order 1–5 and 6–10 show the upper and lower ranks. For the grouped tests see Score comparisons. Blank cells indicate unavailable observations.",
    ),
    "factor_tests": (
        "Site tests",
        "Subtypes compare B-ALL minus AML within material. Flow and score use continuous ranks within diagnosis and material strata. Effects in pp per 50 units or subtype difference. q_all covers 912 tests, q_family covers 152.",
    ),
    "methylation": (
        "Site measurements",
        "One observation per profile and factor. The expected value uses EB50 on the same covered windows. The matching score is shown for cases only. Measurements are percentages and residuals are percentage points.",
    ),
    "support": (
        "Site coverage",
        "Minimum covered reference regions across all 52 profiles. Retain factors with ≥50. The numbers of unique and excluded windows refer to the union across the entire factor atlas.",
    ),
    "example": (
        "EBF1",
        "B-ALL minus AML in GSE280090. Each material is weighted by the product of group sizes divided by their sum. Percentile limits use 20,000 resamples within subtype and material, without adjustment for selection.",
    ),
    "markers": (
        "Marker positions",
        "GRCh38 autosomes. The zero-based start defines a 1 kb window. Each reference value is a fraction. A region may enter both axes.",
    ),
    "recovery": (
        "Recovery curves",
        "One median by withheld source and known percentage of source DNA. The six normal donors and 16 coverage maps repeat. MAE is mean absolute error in score units.",
    ),
    "dilutions": (
        "Simulated mixtures",
        "Each source is held out before marker selection. B-ALL leaves out three methylomes by collection. AML leaves out one person. The simulated percentage is defined by input DNA from the leukemia specimen.",
    ),
    "marrow": (
        "Marrow challenge",
        "Independent GSE58477 arrays. CD34 labels normal marrow progenitors. Blast labels cytogenetically normal AML. Only the AML score is plotted. These samples did not enter marker selection.",
    ),
}


def frames():
    assert set(NOTES) == {p.stem for p in BASE.glob("*.tsv")}
    for stem, (title, note) in NOTES.items():
        table = pd.read_table(BASE / (stem + ".tsv"))
        if stem == "comparisons":
            first = [
                "analysis",
                "outcome",
                "first",
                "second",
                "p",
                "q",
                "symbol",
                "summary",
            ]
            table = table[first + [k for k in table if k not in first]]
        yield title, note, table
