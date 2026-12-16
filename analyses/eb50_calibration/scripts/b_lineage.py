"""Summarize the two B-cell reference states without altering any composition."""

from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = Path(__file__).resolve().parents[3] / "Fig4/source_data/blood_model_update/patient_projections.tsv"
FIELDS = {"encoder_fraction": "ED", "consensus_fraction": "EB50", "comparison_fraction": "NNLS"}


def donor_scores(donors):
    groups = donors[["sample", "group", "specimen_compartment"]].drop_duplicates()
    if not groups["sample"].is_unique or groups.group.value_counts().to_dict() != {"ALL": 6, "control": 7}:
        raise ValueError("The original ALL and control donors must each appear once")
    x = pd.read_csv(SOURCE, sep="\t")
    b = x[x.cell_type.isin(["Naive B cell", "Memory B cell"])]
    if b.duplicated(["sample", "cell_type"]).any():
        raise ValueError("Duplicate B reference")
    scores = b.groupby("sample")[list(FIELDS)].sum(min_count=2).rename(columns=FIELDS)
    frame = groups.join(scores, on="sample")
    if not np.isfinite(frame[list(FIELDS.values())]).all().all():
        raise ValueError("Incomplete score, retain missing values and review the comparison")
    return frame.sort_values(["group", "specimen_compartment", "sample"], ascending=[False, False, True])


