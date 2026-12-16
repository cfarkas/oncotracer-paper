"""Strand-oriented, read-linked TSS and CTCF profiles for the two case panels."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Fig5/scripts"))
from tf_common import META, CACHE
from case_models import CODES, OUT, save

TAGS = ["TSS", "CTCF"]
CENTERS = np.arange(-975, 1000, 50)
GROUPS = ["Low", "Middle", "High"]


def load(c, tag):
    with np.load(CACHE / "molecules" / f"{tag}_{c}.npz") as data:
        heads = data["heads"]
        # Each row indexes a continuous stretch in the oriented call array.
        sizes = heads[:, 7].astype("i8")
        off = sizes.cumsum() - sizes
        keep = np.isin(heads[:, 0], np.flatnonzero(META["sample"].isin(CODES.values())))
        selected = heads[keep]
        z = pd.DataFrame(
            selected[:, :7],
            columns=["sample", "read", tag, tag + "_island", tag + "_n", tag + "_m", tag + "_h"],
        )
        z[tag + "_offset"] = off[keep]
        z[tag + "_size"] = sizes[keep]
        assert sizes.sum() == len(data["detail"])
        return z, data["detail"]


def collect():
    pairs = []
    measurements = []
    for c in range(1, 23):
        left, a = load(c, "TSS")
        right, b = load(c, "CTCF")
        z = left.merge(right, on=["sample", "read"])
        z["distance"] = (z.TSS - z.CTCF).abs()
        # Use precisely the pair definitions of loci.py. Apply the island
        # exclusion only after selecting one nearest pair per molecule.
        z = z[z.distance.between(1000, 10000)].sort_values(["distance", "TSS", "CTCF"])
        z = z.drop_duplicates(["sample", "read"])
        z = z[(z.TSS_island == 0) & (z.CTCF_island == 0)].copy()
        z["sample"] = META["sample"].values[z["sample"]]
        z["chrom"] = c
        z["key"] = [f"{c}_{i}" for i in range(len(z))]
        for tag, data in zip(TAGS, [a, b]):
            bins = []
            for p in z.to_dict("records"):
                i = p[tag + "_offset"]
                pos, codes = data[i : i + p[tag + "_size"]].T
                assert (pos >= -1000).all() and (pos < 1000).all()
                index = (pos + 1000) // 50
                counts = np.stack([np.bincount(index[codes == k], minlength=40) for k in [1, 2, 3]])
                n = counts.sum(axis=0)
                assert n[10:30].sum() == p[tag + "_n"]
                assert counts[1, 10:30].sum() == p[tag + "_m"]
                assert counts[2, 10:30].sum() == p[tag + "_h"]
                good = n > 0
                bins.append(
                    pd.DataFrame(
                        dict(
                            key=p["key"],
                            anchor=tag,
                            bp=CENTERS[good],
                            calls=n[good],
                            m=counts[1, good],
                            h=counts[2, good],
                        )
                    )
                )
            if bins:
                measurements.append(pd.concat(bins, ignore_index=True))
            z[tag + "_pct"] = 100 * (z[tag + "_m"] + z[tag + "_h"]) / z[tag + "_n"]
        pairs.append(z)
    z = pd.concat(pairs, ignore_index=True)
    z["stratum"] = np.select([z.TSS_pct <= 20, z.TSS_pct >= 80], ["Low", "High"], "Middle")
    z = z.sort_values(["sample", "TSS_pct", "chrom", "TSS", "CTCF", "read"])
    z["molecule"] = 1 + z.groupby("sample").cumcount()
    # Neighboring ranks form display rows. Never mix strata or assign a
    # zero to an unmeasured bin. Preserve all per-read counts in the table.
    z["row"] = 0
    for sid, v in z.groupby("sample"):
        base = 0
        for g in GROUPS:
            idx = v[v.stratum == g].index
            nrows = int(np.ceil(len(idx) / (15 if sid == CODES["MARLIN"] else 2)))
            z.loc[idx, "row"] = base + np.arange(len(idx)) * nrows // len(idx)
            base += nrows
    prior = pd.read_table(OUT / "paired_donors.tsv").set_index("sample")
    for sid, v in z.groupby("sample"):
        assert len(v) == prior.loc[sid, "outside"]
        for g in ["Low", "High"]:
            np.testing.assert_allclose(v[v.stratum == g].CTCF_pct.mean(), prior.loc[sid, g + "_pct"])
    cols = ["sample", "molecule", "row", "stratum"]
    detail = pd.concat(measurements, ignore_index=True).merge(z[["key"] + cols], on="key", validate="m:1")
    detail = detail[cols + ["anchor", "bp", "calls", "m", "h"]].sort_values(
        ["sample", "molecule", "anchor", "bp"]
    )
    save(z[cols + ["chrom", "TSS", "CTCF", "distance", "TSS_pct", "CTCF_pct"]], "centered_pairs")
    save(detail, "centered_calls")
    g = detail.groupby(["sample", "anchor", "stratum", "bp"])
    prof = g[["calls", "m", "h"]].sum()
    prof["reads"] = g.size()
    prof["modified_pct"] = 100 * (prof.m + prof.h) / prof.calls
    save(prof.reset_index(), "centered_profiles")
    print(
        z.groupby(["sample", "stratum"]).agg(
            molecules=("molecule", "size"), rows=("row", "nunique"), mean=("CTCF_pct", "mean")
        )
    )


if __name__ == "__main__":
    collect()
