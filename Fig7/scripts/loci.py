"""Recover the exact donor haplotypes behind each core and show adjacent CpGs on that read."""

from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from haplotypes import (
    META,
    CHROM,
    COORD,
    WORK,
    OUT,
    profiles,
    molecules,
    states,
    save,
    distribution,
    exact,
)


def screen():
    d = dict(profiles("local"))
    z = np.load(WORK / "screen.npz")
    start = z["tested"]
    matrix = np.stack([x[start] for x in d.values()])
    score, cells = distribution(matrix)
    valid = np.isfinite(score).all(axis=0)
    p = np.ones(len(start))
    for j in np.flatnonzero(valid):
        p[j] = max(exact(tuple(a)) for a in cells[:, :, j].T)
    minimum = score.min(axis=0)
    q = false_discovery_control(p)
    t = pd.DataFrame(
        dict(
            index=start,
            chrom=CHROM[start],
            start=COORD[start],
            end=COORD[start + 4] + 2,
            donors=z["coverage"],
            min_signed_r2=minimum,
            max_pair_p=p,
            q=q,
            selected=(minimum >= 0.5) & (p < 0.05),
        )
    )
    assert np.array_equal(t.loc[t.selected, "index"], z["hits"])
    save(t, "window_tests")
    print("Minimum q", q.min())
    return d


def extract(anchor, c, code, donor):
    # If two molecules have the same haplotype, break ties by sample and read order.
    # No donor contributes twice. The core has the exact states from the discovery test.
    n = COORD[anchor - 6 : anchor + 11]
    for s in sorted(META.loc[META.donor == donor, "sample"]):
        x = molecules(s)
        a, b = x["chr"].searchsorted([c, c + 1])
        v = x[a:b]
        # Alignments are ordered by start rather than query position.
        subset = v[(v["pos"] >= n[0]) & (v["pos"] <= n[-1])]
        for read in np.unique(subset["read"]):
            sub = subset[subset["read"] == read]
            if len(sub) < 5:
                continue
            ids = np.searchsorted(n, sub["pos"])
            state = np.full(len(n), -1)
            state[ids] = states(sub).astype(int) - 1
            target = state[6:11]
            if np.any(target < 0):
                continue
            packed = 1 + np.dot((target > 0) + 32 * (target == 2), 1 << np.arange(5))
            if code == packed:
                return s, state
    raise ValueError((c, anchor, donor, code))


def main():
    d = screen()
    ann = pd.read_table(OUT / "annotated_blocks.tsv")
    rows = []
    pairs = []
    for r in ann[~ann.segmental_duplication].itertuples():
        j = r.index
        pos = COORD[j - 6 : j + 11]
        matrix = []
        for donor, vec in d.items():
            if not vec[j]:
                continue
            sample, state = extract(j, r.chrom, vec[j], donor)
            matrix.append(state)
            rows.append(
                pd.DataFrame(
                    dict(
                        block=r.block,
                        chrom=r.chrom,
                        donor=donor,
                        sample=sample,
                        pos=pos,
                        col=np.arange(17),
                        state=state,
                        core=np.isin(np.arange(17), np.arange(6, 11)),
                    )
                )
            )
        m = np.array(matrix)
        assert len(m) == r.donors
        for a, b in combinations(range(17), 2):
            ok = (m[:, a] >= 0) & (m[:, b] >= 0)
            x = m[ok, a] > 0
            y = m[ok, b] > 0
            corr = np.corrcoef(x, y)[0, 1] if ok.sum() >= 4 and x.std() > 0 and y.std() > 0 else np.nan
            pairs.append(dict(block=r.block, i=a, j=b, donors=len(x), signed_r2=corr * abs(corr)))
    table = pd.DataFrame(pairs)
    save(pd.concat(rows), "block_reads")
    save(table, "read_linkage")
    actual = table.query("i>=6 and j<11").groupby("block").signed_r2.min()
    np.testing.assert_allclose(
        actual, ann.set_index("block").loc[actual.index, "min_signed_r2"], atol=1e-8
    )


if __name__ == "__main__":
    main()
