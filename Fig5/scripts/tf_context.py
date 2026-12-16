"""Screen candidate regions for ambiguous short-range mapping context."""

import numpy as np
import pandas as pd
from tf_common import RAW

BANDS = pd.read_table(RAW / "cytoBandIdeo.txt.gz", header=None)
DUPS = pd.read_table(RAW / "genomicSuperDups.txt.gz", header=None, usecols=[1, 2, 3])


def contexts(chrom, points):
    """Flag even partial overlap with the central 1 kb used in the allele test."""
    masks = []
    for a in [
        BANDS.loc[(BANDS[0] == f"chr{chrom}") & (BANDS[4] == "acen"), [1, 2]],
        DUPS.loc[DUPS[1] == f"chr{chrom}", [2, 3]],
    ]:
        starts, ends = [np.sort(x) for x in a.to_numpy().T]
        masks.append(starts.searchsorted(points + 500) > ends.searchsorted(points - 500, "right"))
    return np.select(
        [masks[0] & masks[1], masks[0], masks[1]], ["Both", "Centromere", "Duplication"], "Unflagged"
    )
