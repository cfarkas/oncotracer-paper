"""Read only independently verified, comparable cell fractions for Figure 4C."""

from pathlib import Path
import sqlite3

DATABASE = (
    Path(__file__).resolve().parents[1] / "clinical_validation/private/Figure4_clinical_validation.sqlite"
)


def verified_points(keys, database=DATABASE):
    """Return percentages keyed by displayed specimen and cell, never identifiers from the hospital."""
    if not database.is_file():
        return {}
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as conn:
        # A comparable clinical target needs the same denominator as a DNA fraction.
        # Ordinary differentials and blasts are not interchangeable with these targets.
        rows = conn.execute(
            """
            SELECT specimen, comparable_cell, value FROM target_alignment
            WHERE figure4_composition=1 AND same_day=1 AND same_compartment=1
              AND aliquot_confirmed=1 AND comparable_cell IS NOT NULL
              AND source_status='verified' AND unit='%'
              AND comparison_status='Verified matched reference DNA denominator'
        """
        ).fetchall()
    points = {}
    for sample, cell, value in rows:
        key = sample, cell
        if key not in keys or key in points or value is None or not 0 <= float(value) <= 100:
            raise ValueError("Unmatched, duplicate or invalid clinical percentage")
        points[key] = float(value)
    return points
