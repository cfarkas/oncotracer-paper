"""Measure methylation in SCRIPro windows and same-factor flanks on independent CpGs."""

import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy import sparse
from atlas import ROOT, WORK, OUT, N, OFFSET, save

sys.path.insert(0, str(ROOT / "Fig5/scripts"))
from tf_common import positions, states, META

PUBLIC = ROOT / "analyses/external_methylomes/results"
EXTRACT = WORK / "public/work"
TABLE = sparse.load_npz(WORK / "reference.npz")
TF = pd.read_table(OUT / "scri_pro_regions.tsv").factor
OFFSETS = np.array([0] + [OFFSET[f"chr{j}"] for j in range(1, 23)], dtype="i4")


def stats(sample, study, values):
    a, b = np.split(TABLE @ values, 2)
    df = pd.DataFrame(
        dict(study=study, sample=sample, factor=TF, site_calls=a[:, 0], flank_calls=b[:, 0])
    )
    for name, ix in [("m", 1), ("h", 2), ("total", 3)]:
        s = a[:, ix] if ix < 3 else a[:, 1] + a[:, 2]
        t = b[:, ix] if ix < 3 else b[:, 1] + b[:, 2]
        for col, num, den in [("site", s, a[:, 0]), ("flank", t, b[:, 0])]:
            df[name + "_" + col] = 100 * num / np.where(den > 0, den, np.nan)
        df[name + "_diff"] = df[name + "_site"] - df[name + "_flank"]
    df["eligible"] = (df.site_calls >= 100) & (df.flank_calls >= 100)
    return df


def local(sample):
    x = positions(sample)
    hist = np.zeros((N, 3), "i8")
    for j in range(0, len(x), 3000000):
        block = x[j : j + 3000000]
        status = states(block)
        ok = status > 0
        bins = OFFSETS[block["chr"][ok]] + (block["pos"][ok] // 1000)
        for i, mask in enumerate([ok, status == 2, status == 3]):
            src = bins if i == 0 else bins[status[ok] == i + 1]
            hist[:, i] += np.bincount(src.astype(int), minlength=N)
    return stats(sample, "This Study", hist)


def external(meta):
    grid = np.load(EXTRACT / "coordinate_grid.npy", mmap_mode="r")
    match = OFFSETS[grid[:, 0]] + grid[:, 1] // 1000
    order = np.argsort(match, kind="stable")
    # A vectorized sum in genomic order works even when CpGs have zero coverage.
    start = np.r_[0, np.flatnonzero(np.diff(match[order])) + 1]
    idx = match[order[start]]

    def project(r):
        x = np.memmap(EXTRACT / (r.sample + ".counts"), mode="r", dtype="<u2").reshape(-1, 3)
        hist = np.zeros((N, 3), "i8")
        hist[idx] = np.add.reduceat(x[order], start, axis=0, dtype="i8")
        assert hist[:, 0].sum() == r.mapped_calls
        return stats(r.sample, "GSE280090", hist)

    with ThreadPoolExecutor(3) as pool:
        return pd.concat(pool.map(project, meta.itertuples()))


if __name__ == "__main__":
    # Retain both libraries of one CNS donor. Average paired library profiles by donor in associations.py.
    if "--external" in sys.argv:
        meta = pd.read_table(PUBLIC / "cohort.tsv").query("binary_transfer")
        meta = meta.merge(
            pd.read_table(EXTRACT.parent / "results/mapping.tsv")[["sample", "mapped_calls"]],
            on="sample",
            validate="one_to_one",
        )
        assert len(meta) == 36
        df = external(meta)
        save(df, "public_factor_profiles")
    else:
        with ThreadPoolExecutor(3) as pool:
            df = pd.concat(pool.map(local, META["sample"]))
        assert len(df) == 27 * len(TF)
        save(df, "local_factor_profiles")
    print(df.groupby("sample").eligible.sum().describe())
