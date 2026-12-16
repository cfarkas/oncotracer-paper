"""Profiles of illustrative low- and high-modification motifs, ranked on the local cohort."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import tf_panel as scan
from tf_common import META, load

HOME = Path(__file__).resolve().parents[1]
# The extremes are descriptive. Keep SPI1 and ETV6 for hematopoietic context.
NAMES = {
    "MA0506.2": "NRF1",
    "MA1513.1": "KLF15",
    "MA0645.1": "ETV6",
    "MA0080.6": "SPI1",
    "MA0496.3": "MAFK",
    "MA0052.4": "MEF2A",
    "MA0728.1": "NR2F6",
    "MA1587.1": "ZNF135",
}
for gene in ["SPI1", "ETV6"]:
    old = next(k for k, v in NAMES.items() if v == gene)
    assert scan.PANEL.loc[scan.PANEL.factor == gene, "matrix"].item() == old
scan.KEYS = list(NAMES)


def main():
    with ProcessPoolExecutor(8) as pool:
        total = sum(pool.map(scan.chromosome, range(1, 23)))
    i, j, k = np.indices((len(NAMES), len(META), 150))
    frame = pd.DataFrame(
        dict(
            matrix=np.array(scan.KEYS)[i.ravel()],
            sample=META["sample"].values[j.ravel()],
            bp=20 * k.ravel() - 1490,
        )
    )
    for a, key in enumerate(["possible", "n", "m", "h", "covered"]):
        frame[key] = total[:, :, a, :].ravel()
    baseline = load("tf_profiles").query("matrix=='MA0506.2'").rename(columns={"offset_bp": "bp"})
    pd.testing.assert_frame_equal(frame[frame.matrix == "MA0506.2"], baseline)
    x = frame.merge(META[["sample", "donor", "group"]], on="sample")
    x["cohort"] = x.group.replace({"CNS": "CNS tissue", "AML": "Leukemia", "ALL": "Leukemia"})
    x["bp"] = x.bp // 100 * 100 + 50
    a = x.groupby(["cohort", "matrix", "bp", "donor"])[["n", "m", "h"]].sum()
    for key, k in [("5mC", "m"), ("5hmC", "h")]:
        a[key] = 100 * a[k] / a.n.where(a.n >= 20)
    b = a.groupby(level=[0, 1, 2])
    result = b[["5mC", "5hmC"]].median()
    result["donors"] = b["5mC"].count()
    result = result.reset_index()
    result["factor"] = result.matrix.map(NAMES)
    result.to_csv(HOME / "results/profiles.tsv", sep="\t", index=False, float_format="%.11g")
    print(result.query("cohort!='Control'").groupby("factor")[["5mC", "5hmC"]].agg(["min", "max"]))


if __name__ == "__main__":
    main()
