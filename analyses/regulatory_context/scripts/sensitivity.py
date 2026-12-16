"""Recheck CTCF contrasts with balanced CpG content, location and CpG island context."""

import numpy as np
import pandas as pd
from ctcf import HOME, table, grid, quantify
from tf_features import ISLAND


def match(ref):
    from scipy.optimize import linear_sum_assignment

    coord = grid()
    for c, g in ref.groupby("chrom"):
        lo, hi = coord[:, 0].searchsorted([c, c + 1])
        at = coord[lo:hi, 1]
        pos = g.pos.values
        ref.loc[g.index, "possible"] = at.searchsorted(pos + 74) - at.searchsorted(pos - 75)
        a = ISLAND.loc[ISLAND[1] == f"chr{c}"]
        ref.loc[g.index, "island"] = (
            np.sort(a[2]).searchsorted(pos, "right") > np.sort(a[3]).searchsorted(pos, "right")
        ).astype(int)
    pairs = []
    # Exact matching on the reference CpG count and island status. Among
    # eligible controls minimize total absolute log distance to the TSS.
    for _, g in ref[ref.possible > 0].groupby(["context", "island", "possible"]):
        a, b = (g[g.binding == tag] for tag in ("Gained", "Retained"))
        if len(a) and len(b):
            d = abs(np.subtract.outer(np.log1p(a.distance.values), np.log1p(b.distance.values)))
            i, j = linear_sum_assignment(d)
            pairs.extend(zip(a.index[i], b.index[j]))
    out = ref.loc[np.ravel(pairs)].copy()
    out["pair"] = np.repeat(np.arange(len(pairs)), 2)
    print(out.groupby(["context", "binding"]).size())
    return out


if __name__ == "__main__":
    ref = pd.read_table(HOME / "results/ctcf_peaks.tsv").query("line=='K562'").copy()
    pairs = match(ref)
    table(
        pairs[["chrom", "pos", "binding", "context", "island", "possible", "distance", "pair"]],
        "ctcf_matching",
    )
    quantify(pairs, "_matched")
