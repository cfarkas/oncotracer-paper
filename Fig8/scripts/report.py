"""Keep all comparison families, with a separate index of the annotations on the page."""

import sys
import pandas as pd
from results import FIG, DEST, figure_tests

sys.path[:0] = [
    str(FIG.parent / "run_settings/paper_figures"),
    str(FIG / "malignant"),
    str(FIG / "composition"),
]
from write_source_book import write_book
from tables import frames as score_sheets
from workbook import frames as composition_sheets


def main():
    tests, values = figure_tests()
    pd.testing.assert_frame_equal(
        pd.read_table(DEST / "panel_tests.tsv"), tests.reset_index(drop=True)
    )
    example = tests.query("panel == 'B'").set_index("endpoint").estimate
    measured, residual = example[["EBF1 Observed", "EBF1 Residual"]]
    worked = pd.DataFrame(
        [
            ("Measured", "Reads at factor sites minus nearby DNA", measured),
            (
                "Expected",
                "Prediction using EB50 and normal references",
                measured - residual,
            ),
            ("Residual", "Measured minus expected", residual),
        ],
        columns=["Quantity", "How it is calculated", "B-ALL minus AML (pp)"],
    )
    sheets = [
        (
            "A Worked example",
            "EBF1 in GSE280090. Subtract the predicted group difference from the measured group difference. Negative residuals indicate a lower measurement than predicted. All differences use the same specimen weights.",
            worked,
        ),
        (
            "B-D Figure tests",
            "One row per significant annotation. C repeats eight residual contrasts from B (294 tests). D uses a separate correction over 102 comparisons. See D-E Feature tests for all estimates.",
            tests,
        ),
        (
            "B-C Display order",
            "B columns run from AML to ALL to controls, then by rising EB50 precursor share within each group. Colors subtract the study mean for each factor. C uses uncentered residuals. Differences are percentage points (pp).",
            values,
        ),
        *score_sheets(),
        *composition_sheets(),
    ]
    write_book(FIG / "Figure_8_source_data.xlsx", "Figure 8", sheets)


if __name__ == "__main__":
    main()
