"""Restrict the original substitution candidates to motif windows in matched reads.

The full-depth genotype calls are deliberately kept out of these features.
"""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from native_depth import candidate_calls, SBS
from tf_common import CACHE, FIG, save
from tf_intervals import genome, WIDTH
from tf_features import FOLDER, DOSE


def overlap(c):
    # All candidates are ordered exactly as in the original site catalogue.
    p = np.load(FOLDER / f"pos{c}.npy")
    _, hit = genome(c)
    s = hit["start"]
    w = WIDTH[hit["motif"]]
    core = np.sort(s).searchsorted(p, "right") > np.sort(s + w).searchsorted(p, "right")
    center = np.sort(s + w // 2)
    near = center.searchsorted(p + 100, "right") > center.searchsorted(p - 100, "right")
    assert (near | ~core).all()
    np.save(FOLDER / f"flag{c}.npy", np.where(core, 2, near.astype("u1")))


def matched(sid):
    folder = FIG / "work/depth" / sid
    kinds, offset, read, code = candidate_calls(folder / "sites.tsv")
    region = np.load(FOLDER / f"{sid}_context.npy")
    assert len(kinds) == len(region)
    sample = np.load(FOLDER / f"{sid}.npy", mmap_mode="r")

    def counts(mask):
        return np.add.reduceat(mask, offset, dtype=np.int32)

    rows = []
    for r, group in DOSE[DOSE["sample"] == sid].groupby("replicate"):
        take = sample[:, r][read]
        for rec in group.itertuples():
            kept = take <= round(rec.depth * 100)
            ok = (counts(kept) >= 3) & (counts(kept & (code == 1)) >= 2) & (counts(kept & (code == 2)) == 0)
            a = np.bincount(6 * region[ok] + kinds[ok], minlength=18).reshape(3, 6)
            np.testing.assert_array_equal(a.sum(0), [getattr(rec, k) for k in SBS])
            row = dict(draw=rec.Index, sample=sid, depth=rec.depth, replicate=r, candidates=rec.candidates)
            for key, vals in [("core", a[2]), ("near", a[1]), ("away", a[0])]:
                row[key] = int(vals.sum())
                row.update({key + "_" + k: v for k, v in zip(SBS, vals)})
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    names = DOSE["sample"].unique()
    coords = []
    for i, sid in enumerate(names):
        a = pd.read_table(
            FIG / "work/depth" / sid / "coordinates.tsv", header=None, dtype="i4", names=["chrom", "pos"]
        )
        coords.append(a.assign(i=i))
    coords = pd.concat(coords, ignore_index=True)
    for c, part in coords.groupby("chrom"):
        np.save(FOLDER / f"pos{c}.npy", part.pos.to_numpy())
    with ProcessPoolExecutor(9) as pool:
        list(pool.map(overlap, range(1, 23)))
    region = np.zeros(len(coords), "u1")
    for c, part in coords.groupby("chrom"):
        region[part.index] = np.load(FOLDER / f"flag{c}.npy")
    for i, part in coords.groupby("i"):
        np.save(FOLDER / f"{names[i]}_context.npy", region[part.index])
    with ProcessPoolExecutor(4) as pool:
        df = pd.concat(pool.map(matched, names)).sort_values("draw")
    save(df, "tf_matched_substitutions")
    print(df.groupby("depth")[["candidates", "core", "near", "away"]].agg(["min", "median", "max"]))
