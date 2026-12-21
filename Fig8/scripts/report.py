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
    sheets = [
        (
            "B-C Figure tests",
            "One row per annotation. Panel C repeats eight residual contrasts from B. The correction includes both endpoints for all 147 eligible factors.",
            tests,
        ),
        (
            "B-C Display order",
            "Both cohorts in plotting order. Centering subtracts each factor mean within cohort. C uses uncentered values and omits controls. Units are percentage points.",
            values,
        ),
        *score_sheets(),
        *composition_sheets(),
    ]
    write_book(FIG / "Figure_8_source_data.xlsx", "Figure 8", sheets)


if __name__ == "__main__":
    main()
