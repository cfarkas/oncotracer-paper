"""Collect five consecutive GRCh38 CpGs called on a single native DNA molecule."""

from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from functools import lru_cache
import sys
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from atlas import WORK, ROOT, OUT, save

sys.path.insert(0, str(ROOT / "Fig5/scripts"))
from tf_common import positions, states, META, CALL

GRID = np.load(WORK / "public/work/coordinate_grid.npy", mmap_mode="r")
PUB = WORK / "public/work/ont"
CACHE = WORK / "haplotypes"
CACHE.mkdir(exist_ok=True)
EXTERNAL = [f"REP1_barcode0{i}" for i in range(1, 5)]
PAIRS = list(combinations(range(5), 2))
COORD = GRID[:, 1]
CHROM = GRID[:, 0]
BLOCK = ROOT / "Fig5/raw_data/regulatory"


def molecules(sid):
    if sid in EXTERNAL:
        return np.memmap(PUB / (sid + ".bin"), mode="r", dtype=CALL)
    return positions(sid)


def pack(z):
    # Lowest five bits denote any modification. The next five distinguish 5hmC.
    # A zero in the saved array is a missing window, never an unmethylated one.
    t = np.zeros(len(z) - 4, "u2")
    for j in range(5):
        v = z[j : j + len(t)]
        t += ((v > 1).astype("u2") << j) + ((v == 3).astype("u2") << (5 + j))
    return t + 1


def chromosome_patterns(a):
    """Yield every complete five-site observation before sampling one per start."""
    for c in range(1, 23):
        start, end = a["chr"].searchsorted([c, c + 1])
        v = a[start:end]
        if len(v) < 5:
            continue
        idx = CHROM.searchsorted([c, c + 1])
        k = COORD[slice(*idx)].searchsorted(v["pos"]) + idx[0]
        assert np.array_equal(COORD[k], v["pos"])
        # Sort by molecule before testing adjacency. A read cannot contribute across
        # a skipped reference CpG, a low-confidence call or a chromosome boundary.
        order = np.lexsort((k, v["read"]))
        k = k[order]
        rd = v["read"][order]
        state = states(v)[order]
        adjacent = (np.diff(k) == 1) & (np.diff(rd) == 0)
        keep = state[:-4] > 0
        for j in range(4):
            keep &= adjacent[j : j + len(keep)] & (state[j + 1 : j + 1 + len(keep)] > 0)
        keep &= COORD[k[4:]] + 2 - COORD[k[:-4]] <= 500
        starts = k[:-4][keep]
        code = pack(state)[keep]
        yield starts, code


def codes(item):
    seed, sid = item
    out = CACHE / (sid + ".npy")
    a = molecules(sid)
    result = np.zeros(len(GRID), "u2")
    rng = np.random.default_rng(22037 + seed)
    for starts, code in chromosome_patterns(a):
        # One random representative per library and start, independent of state.
        rand = rng.permutation(len(starts))
        unique, take = np.unique(starts[rand], return_index=True)
        result[unique] = code[rand[take]]
    temp = out.with_suffix(".partial.npy")
    np.save(temp, result)
    temp.replace(out)
    print(sid, np.count_nonzero(result), flush=True)


def profiles(which):
    for unit, g in META.groupby("donor", sort=True):
        if which == "public":
            break
        rows = [np.load(CACHE / (s + ".npy"), mmap_mode="r") for s in sorted(g["sample"])]
        x = rows[0]
        if len(rows) > 1:
            assert len(rows) == 2
            # The same donor can only contribute once, even with two separate libraries.
            flip = np.random.default_rng(3431).integers(0, 2, len(x), dtype="u1")
            x = np.where((x == 0) | ((rows[1] > 0) & (flip == 1)), rows[1], x)
        yield unit, x
    if which == "public":
        for sid in EXTERNAL:
            yield sid, np.load(CACHE / (sid + ".npy"), mmap_mode="r")


def distribution(x):
    # Signed r-squared is defined only if both CpGs vary.
    ok = x != 0
    state = (x.astype("i4") - 1) & 31
    n = ok.sum(0)
    v = np.stack([((state >> j) & 1) * ok for j in range(5)])
    m = v.sum(1)
    cross = np.array([(v[i] * v[j]).sum(0) for i, j in PAIRS])
    a = m[[i for i, j in PAIRS]]
    b = m[[j for i, j in PAIRS]]
    d = cross * n - a * b
    norm = a * (n - a) * b * (n - b)
    r2 = np.divide(d * abs(d), norm, out=np.full_like(norm, np.nan, dtype=float), where=norm > 0)
    return r2, np.array([n - a - b + cross, b - cross, a - cross, cross])


@lru_cache(None)
def exact(z):
    return fisher_exact(np.array(z).reshape(2, 2), alternative="two-sided").pvalue


def search():
    d = dict(profiles("local"))
    assert len(d) == 26
    coverage = sum(((x != 0).astype("u1") for x in d.values()))
    print("Window counts", np.bincount(coverage))
    keep = np.flatnonzero(coverage >= 8)
    candidates = []
    minimum = []
    worst = []
    vary = []
    for i in range(0, len(keep), 30000):
        idx = keep[i : i + 30000]
        x = np.stack([v[idx] for v in d.values()])
        r2, t = distribution(x)
        valid = np.isfinite(r2).all(axis=0)
        vary.extend(idx[valid])
        good = valid & (r2.min(0) >= 0.5)
        for j in np.flatnonzero(good):
            p = max(exact(tuple(c)) for c in t[:, :, j].T)
            if p < 0.05:
                candidates.append(idx[j])
                minimum.append(r2[:, j].min())
                worst.append(p)
    ids = np.array(candidates, dtype=int)
    print("Eligible", len(keep), "all CpGs vary", len(vary), "linked", len(ids))
    np.savez(WORK / "screen.npz", tested=keep, vary=np.array(vary), coverage=coverage[keep], hits=ids)
    # Overlapping five-CpG windows form a single interval. Retain one representative
    # with the most covered donors, then the leftmost upon ties.
    tab = pd.DataFrame(
        dict(
            index=ids,
            chrom=CHROM[ids],
            start=COORD[ids],
            end=COORD[ids + 4] + 2,
            donors=coverage[ids],
            min_signed_r2=minimum,
            max_pair_p=worst,
        )
    )
    tab["block"] = ((tab.chrom != tab.chrom.shift()) | (tab.start >= tab.end.shift())).cumsum()
    g = tab.groupby("block")
    best = (
        tab.loc[g.donors.idxmax()]
        .set_index("block")
        .rename(columns={"start": "core_start", "end": "core_end"})
    )
    blocks = best.join(g.agg(start=("start", "min"), end=("end", "max"), windows=("index", "size")))
    blocks["cpgs"] = g["index"].max() - g["index"].min() + 5
    save(tab, "linked_windows")
    save(blocks.reset_index(), "candidate_blocks")
    print("Distinct blocks", len(blocks))
    print(blocks[["donors", "windows", "cpgs"]].describe())


if __name__ == "__main__":
    samples = list(META["sample"]) + EXTERNAL
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(codes, enumerate(samples)))
    search()
