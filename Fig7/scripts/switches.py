"""Test the ordering of modified CpGs conditional on their number, span and island context."""

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import binomtest, false_discovery_control
from haplotypes import META, COORD, CHROM, CACHE, EXTERNAL, WORK, OUT, save
from atlas import OFFSET
from block_features import intervals


def design():
    islands = intervals("cpgIslandExt", 1)
    q = []
    bin_id = []
    strata = []
    for c in range(1, 23):
        first, last = CHROM.searchsorted([c, c + 1])
        v = np.arange(first, last - 4, 5)
        start = COORD[v]
        end = COORD[v + 4] + 1
        eligible = (end - start < 500) & (start // 1000 == end // 1000)
        v = v[eligible]
        start = start[eligible]
        end = end[eligible]
        midpoint = (start + end) // 2
        reg = islands[islands.chrom == f"chr{c}"]
        island = np.searchsorted(np.sort(reg.a), midpoint, side="right") > np.searchsorted(
            np.sort(reg.b), midpoint, side="right"
        )
        span = np.digitize(end - start + 1, [26, 51, 101, 201, 301])
        strata.append(span + 6 * island)
        bin_id.append(OFFSET[f"chr{c}"] + start // 1000)
        q.append(v)
    index = np.concatenate(q)
    membership = sparse.load_npz(WORK / "reference.npz")[:, np.concatenate(bin_id)]
    return index, np.concatenate(strata), membership


def main(external=EXTERNAL, public_cache=CACHE, publish=save):
    factors = pd.read_table(OUT / "scri_pro_regions.tsv").factor
    idx, context, reg = design()
    bits = (np.arange(32)[:, None] >> np.arange(5)) & 1
    switches = np.count_nonzero(np.diff(bits), axis=1)
    modified = bits.sum(axis=1)
    stats = []
    for sample in [*META["sample"], *external]:
        code = (
            np.load((public_cache if sample in external else CACHE) / (sample + ".npy"), mmap_mode="r")[
                idx
            ].astype("i4")
            - 1
        )
        tag = code & 31
        keep = (code >= 0) & (tag > 0) & (tag < 31)
        # In mixed molecules, comparison holds 1, 2, 3 or 4 modified CpGs fixed.
        col = context[keep] * 4 + modified[tag[keep]] - 1
        x = sparse.csr_matrix((np.ones(len(col)), (np.flatnonzero(keep), col)), shape=(len(idx), 48))
        y = x.copy()
        y.data = switches[tag[keep]].astype(float)
        n = (reg @ x).toarray()
        mean = (reg @ y).toarray() / np.maximum(1, n)
        a, b = np.split(n, 2)
        eff = np.minimum(a, b)
        size = eff.sum(1)
        first, second = np.split(mean, 2)
        u = (first * eff).sum(1) / np.where(size > 0, size, np.nan)
        v = (second * eff).sum(1) / np.where(size > 0, size, np.nan)
        stats.append(
            pd.DataFrame(
                dict(
                    sample=sample,
                    factor=factors,
                    pairs=size,
                    site_switches=u,
                    flank_switches=v,
                    difference=u - v,
                    eligible=size >= 30,
                )
            )
        )
    all_rows = pd.concat(stats)
    publish(all_rows, "matched_switches")
    used = all_rows.loc[all_rows.eligible].copy()
    used["donor"] = used["sample"].map(META.set_index("sample").donor)
    donors = used.groupby(["donor", "factor"]).difference.mean().reset_index()
    tests = []
    for factor, g in donors.groupby("factor"):
        x = g.difference
        if len(x) < 15:
            continue
        ext = used[used["sample"].isin(external) & (used.factor == factor)].difference
        p = binomtest((x > 1.0e-12).sum(), (x.abs() > 1.0e-12).sum()).pvalue
        tests.append(
            dict(
                factor=factor,
                donors=len(x),
                median=x.median(),
                lower=x.quantile(0.25),
                upper=x.quantile(0.75),
                p=p,
                external=len(ext),
                external_median=ext.median(),
            )
        )
    test = pd.DataFrame(tests)
    test["q"] = false_discovery_control(test.p)
    publish(test, "switch_tests")
    print("Tested", len(test), "q < .05", sum(test.q < 0.05))
    print(test.nsmallest(8, "p").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
