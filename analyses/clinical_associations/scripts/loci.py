"""Use the Figure 5 anchors, independent of clinical labels or effect sizes."""

from concurrent.futures import ProcessPoolExecutor
from common import WORK, np, pd, write
from shared import grid, data
from cohorts import blood
from tf_zeb import GENES, SITES
from tf_intervals import genome, META_PWM, WIDTH


def one(chrom):
    coord = grid()
    left, right = coord[:, 0].searchsorted([chrom, chrom + 1])
    cg = coord[left:right, 1]
    genes = GENES[GENES.chrom == chrom].sort_values("pos")
    _, hits = genome(chrom)
    ctcf = META_PWM.index[META_PWM.matrix == "MA0139.1"].item()
    pos = hits["start"][hits["motif"] == ctcf] + WIDTH[ctcf] // 2
    a = pd.concat(
        [
            genes[["pos"]].assign(anchor="TSS"),
            pd.DataFrame(dict(pos=np.unique(pos), anchor="CTCF")),
            SITES[SITES.chrom == chrom][["summit", "factor"]].rename(
                columns={"summit": "pos", "factor": "anchor"}
            ),
        ],
        ignore_index=True,
    )
    starts = genes.pos.values
    i = np.clip(starts.searchsorted(a.pos), 0, len(starts) - 1)
    j = np.maximum(i - 1, 0)
    k = np.where(abs(starts[i] - a.pos) < abs(starts[j] - a.pos), i, j)
    a["gene"] = genes.gene.to_numpy()[k]
    a["distance_bp"] = abs(a.pos - starts[k])
    a["chrom"] = chrom
    a["locus"] = "chr" + str(chrom) + ":" + (a.pos + 1).astype(str)
    # 200 bp per window. Both bases of the CpG must lie in it.
    lo, hi = cg.searchsorted(a.pos - 100), cg.searchsorted(a.pos + 99)
    a["possible"] = hi - lo
    samples = blood().query("blood_or_marrow")["sample"].tolist()
    counts = np.zeros((len(a), len(samples), 3), dtype=np.int32)
    for idx, sample in enumerate(samples):
        n, m, h = data(sample)[left:right].astype("i4").T
        for key, values in enumerate([n, m + h, n > 0]):
            cum = np.r_[0, np.cumsum(values, dtype="i4")]
            counts[:, idx, key] = cum[hi] - cum[lo]
    valid = (counts[:, :, 0] >= 5) & (counts[:, :, 2] >= 3)
    a["profiles"] = valid.sum(1)
    # Require 80% of the whole cohort before considering which outcomes are recorded.
    keep = a.profiles >= int(np.ceil(0.8 * len(samples)))
    out = a.loc[keep, ["chrom", "anchor", "locus", "gene", "distance_bp", "possible", "profiles"]].copy()
    rate = 100 * counts[:, :, 1] / np.maximum(counts[:, :, 0], 1)
    out[samples] = np.where(valid, rate, np.nan)[keep]
    print(chrom, len(a), len(out), flush=True)
    return out, a.groupby("anchor").size()


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        records = list(pool.map(one, range(1, 23)))
    a = pd.concat([r[0] for r in records], ignore_index=True)
    a.to_pickle(WORK / "loci.pkl")
    tested = a.groupby("anchor").size()
    audit = pd.concat([r[1] for r in records], axis=1).sum(axis=1).to_frame("considered")
    audit["passed"] = tested
    print(write(audit.reset_index(), "locus_coverage"))
