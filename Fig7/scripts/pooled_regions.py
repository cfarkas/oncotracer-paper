"""Map SuperCell differences at published methylation regions to human ChIP-seq intervals."""

import numpy as np
import pandas as pd
from scipy import sparse
from atlas import WORK, OUT, windows, save


def main():
    obj = np.load(WORK / "supercells.npz")
    values = obj["methylation"]
    parts = pd.Series(obj["regions"]).str.split("_", expand=True)
    positions = pd.DataFrame(
        dict(chrom=parts[0], start=(parts[1].astype(int) + parts[2].astype(int) - 1) // 2)
    )
    factors = pd.read_table(OUT / "scri_pro_regions.tsv").factor
    reg = sparse.load_npz(WORK / "reference.npz")[: len(factors), windows(positions)]
    # The regional value is used once. No region is expanded to multiple CpG measurements.
    # Remove regional baselines and the global offset of each SuperCell.
    centered = values - np.nanmean(values, axis=0)
    centered -= np.nanmean(centered, axis=1)[:, None]
    counts = reg @ np.isfinite(centered).astype(int).T
    effect = 100 * (reg @ np.nan_to_num(centered).T) / np.maximum(1, counts)
    cells = pd.read_table(OUT / "supercells.tsv")
    rows = []
    for i, c in cells.iterrows():
        rows.append(
            pd.DataFrame(
                dict(
                    group=c.group,
                    cell=c.majority,
                    size=c["size"],
                    purity=c.purity,
                    factor=factors,
                    regions=counts[:, i],
                    eligible=counts[:, i] >= 25,
                    regional_shift_pp=effect[:, i],
                )
            )
        )
    detail = pd.concat(rows)
    save(detail, "supercell_factors")
    clean = detail.groupby("factor").regions.min().loc[lambda x: x >= 25].index
    valid = detail[detail.factor.isin(clean)]
    avg = valid.groupby(["cell", "factor"]).regional_shift_pp.mean().unstack()
    print("All groups with at least 25 regions", len(clean))
    print(avg.T.std(axis=1).nlargest(16).round(2))


if __name__ == "__main__":
    main()
