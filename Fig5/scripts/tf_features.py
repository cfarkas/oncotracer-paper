"""Count distinct CpGs and confident calls per matrix, at native and matched depths."""

from concurrent.futures import ProcessPoolExecutor
import os
import numpy as np
import pandas as pd
from scipy import sparse
from native_depth import shuffled_indices, REPS
from tf_common import CACHE, FIG, META, RAW, LENGTHS, load, save, positions, states
from tf_intervals import META_PWM, N, WIDTH, genome, incidence

DOSE = load("layer_inputs")
CHROMS = range(1, 23)
NS = len(META)
EXAMPLES = ["MA0506.2", "MA0729.1", "MA0139.1", "MA1930.1"]
STEP = 5_000_000
ISLAND = pd.read_table(RAW / "cpgIslandExt.txt.gz", header=None, usecols=[1, 2, 3])
FOLDER = CACHE / "counts"
FOLDER.mkdir(exist_ok=True)


def membership():
    """Replay the original draws by molecule, including reads with zero CpG calls."""
    for i, sid in META["sample"].items():
        rows = DOSE[DOSE["sample"] == sid]
        if not len(rows):
            continue
        bp = pd.read_table(FIG / "work/depth" / sid / "reads.tsv", header=None, usecols=[1])[1].to_numpy()
        orders = shuffled_indices(i, len(bp))
        next(orders)
        take = np.full((len(bp), REPS), 4, "u1")
        for r, order in enumerate(orders):
            for x in rows[rows.replicate == r].sort_values("depth", ascending=False).itertuples():
                ix = order[: x.molecules]
                np.testing.assert_allclose(bp[ix].sum() / sum(LENGTHS), x.actual, atol=1e-9)
                take[ix, r] = int(round(x.depth * 100))
        np.save(FOLDER / f"{sid}.npy", take)


def samples(c, cg, matched=True):
    """Rows correspond to libraries then thinnings. Columns are reference dyads."""
    ix = [None] * (NS + (len(DOSE) if matched else 0))
    hist = np.zeros((2, 64, 64), np.int64)
    islands = ISLAND.loc[ISLAND[1] == f"chr{c}"].sort_values(2)
    island = np.searchsorted(np.sort(islands[2].values), cg, "right") > np.searchsorted(
        np.sort(islands[3].values), cg + 1, "right"
    )
    for i, sid in META["sample"].items():
        raw = positions(sid)
        lo, hi = raw["chr"].searchsorted(np.array([c, c + 1], "u1"))
        a = raw[lo:hi]
        loc = cg.searchsorted(a["pos"].astype("i4")).astype("i4")
        np.testing.assert_array_equal(cg[loc], a["pos"])
        cells = 4096 * island[loc] + 64 * (a["m"].astype("i4") // 4) + a["h"] // 4
        hist += np.bincount(cells, minlength=8192).reshape(hist.shape)
        state = states(a)
        good = state > 0
        state, loc = state[good], loc[good]
        ix[i] = (loc, state)
        rows = DOSE[DOSE["sample"] == sid]
        if matched and len(rows):
            mask = np.load(FOLDER / f"{sid}.npy", mmap_mode="r")[a["read"][good]]
            for r, sub in rows.groupby("replicate"):
                used = np.flatnonzero(mask[:, r] < 4)
                for x in sub.itertuples():
                    valid = used[mask[used, r] <= round(x.depth * 100)]
                    ix[x.Index + NS] = (loc[valid], state[valid])
    counts = np.array([len(row[0]) for row in ix])
    cols, values = map(np.concatenate, zip(*ix))
    rows = np.repeat(np.arange(len(ix), dtype="i4"), counts)

    def mat(keep):
        return sparse.csr_matrix(
            (np.ones(len(cols[keep]), "i4"), (rows[keep], cols[keep])), shape=(len(ix), len(cg))
        )

    x = {"n": mat(slice(None)), "m": mat(values == 2), "h": mat(values == 3)}
    x["covered"] = x["n"].copy()
    x["covered"].data.fill(1)
    return x, hist


def profile(cg, hits, x, examples=EXAMPLES):
    """Each dyad goes to its closest motif center, with negative strands reversed."""
    profiles = []
    for name in examples:
        j = META_PWM.index[META_PWM.matrix == name][0]
        subset = hits[hits["motif"] == j]
        start = subset["start"] + WIDTH[j] // 2
        z = np.zeros((NS, len(x) + 1, 150), int)
        if len(start):
            right = np.minimum(np.searchsorted(start, cg), len(start) - 1)
            left = np.maximum(right - 1, 0)
            nearest = np.where(abs(cg - start[left]) <= abs(cg - start[right]), left, right)
            delta = (cg - start[nearest]) * subset["strand"][nearest]
            bins = np.where((delta >= -1500) & (delta < 1500), 1 + (delta + 1500) // 20, 0)
            z[:, 0] = np.bincount(bins, minlength=151)[1:]
            for k, v in enumerate(x.values(), 1):
                for i in range(NS):
                    a, b = v.indptr[i : i + 2]
                    z[i, k] = np.bincount(bins[v.indices[a:b]], weights=v.data[a:b], minlength=151)[1:]
        profiles.append(z)
    return np.stack(profiles)


def windows(c, cg, core, x):
    any_core = np.asarray(core.sum(axis=0)).ravel() > 0
    chunks = int((LENGTHS[c - 1] + STEP - 1) // STEP)
    bins = cg // STEP
    frame = pd.DataFrame(
        dict(
            chrom=c,
            start=np.tile(np.arange(chunks) * STEP, NS),
            sample=np.repeat(META["sample"].values, chunks),
        )
    )
    frame["end"] = np.minimum(LENGTHS[c - 1], frame.start + STEP)
    for prefix, mask in (("genome", np.ones(len(cg), bool)), ("core", any_core)):
        frame[prefix + "_possible"] = np.tile(np.bincount(bins[mask], minlength=chunks), NS)
        for k, v in x.items():
            rows = []
            for i in range(NS):
                lo, hi = v.indptr[i : i + 2]
                cols = v.indices[lo:hi]
                rows.append(np.bincount(bins[cols], weights=v.data[lo:hi] * mask[cols], minlength=chunks))
            frame[prefix + "_" + k] = np.concatenate(rows).astype(int)
    frame.to_csv(FOLDER / f"win{c}.tsv", sep="\t", index=False)


def one(c):
    seq, hits = genome(c)
    cg = np.flatnonzero((seq[:-1] == 67) & (seq[1:] == 71)).astype("i4")
    del seq
    x, hist = samples(c, cg)
    ids = hits["motif"]
    s = hits["start"]
    mid = s + WIDTH[ids] // 2
    results = dict(
        hist=hist,
        profile=profile(cg, hits, x),
        sites=np.bincount(ids, minlength=N),
        totals=np.asarray(x["n"].sum(axis=1)).ravel(),
    )
    core = incidence(cg, ids, s, s + WIDTH[ids])
    windows(c, cg, core, x)
    center = incidence(cg, ids, mid - 100, mid + 100)
    flank = incidence(cg, ids, mid - 1500, mid - 1400) + incidence(cg, ids, mid + 1400, mid + 1500)
    flank.data.fill(1)
    flank = flank - flank.multiply(center)
    for label, reg in [("core", core), ("center", center), ("flank", flank)]:
        results[label + "_possible"] = np.asarray(reg.sum(axis=1)).ravel()
        for k, v in x.items():
            mat = v
            results[label + "_" + k] = (reg @ mat.T.tocsr()).toarray().T
    np.savez(FOLDER / f"summary{c}.npz", **results)
    print(c, len(cg), len(ids), int(results["totals"][:NS].sum()), flush=True)


def combine():
    total = {}
    for c in CHROMS:
        with np.load(FOLDER / f"summary{c}.npz") as z:
            for k in z.files:
                total[k] = total.get(k, 0) + z[k].astype("i8")
    np.testing.assert_array_equal(total["totals"][NS:], DOSE.calls)
    by_sample = load("chromosome_marks").groupby("sample").n.sum()
    np.testing.assert_array_equal(total["totals"][:NS], by_sample.loc[META["sample"]])
    win = pd.concat([pd.read_table(FOLDER / f"win{c}.tsv") for c in CHROMS])
    save(win, "tf_windows")
    assert (total["hist"].sum((1, 2)) > 0).all()
    assert total["hist"].sum() == sum(len(positions(sid)) for sid in META["sample"])
    i, a, b = np.indices(total["hist"].shape)
    save(
        pd.DataFrame(
            dict(island=i.ravel(), m_bin=a.ravel(), h_bin=b.ravel(), observations=total["hist"].ravel())
        ),
        "tf_probabilities",
    )
    i, j, k = np.indices((len(EXAMPLES), NS, 150))
    frame = pd.DataFrame(
        dict(
            matrix=np.array(EXAMPLES)[i.ravel()],
            sample=META["sample"].values[j.ravel()],
            offset_bp=20 * k.ravel() - 1490,
        )
    )
    for a, key in enumerate(["possible", "n", "m", "h", "covered"]):
        frame[key] = total["profile"][:, :, a, :].ravel()
    save(frame, "tf_profiles")
    tf = META_PWM.copy()
    tf["hits"] = total["sites"]
    for reg in ("core", "center", "flank"):
        tf[reg + "_possible"] = total[reg + "_possible"]
    save(tf, "tf_reference")
    frames = []
    for j, row in META.iterrows():
        sub = tf[["matrix", "tf"]].copy()
        sub["sample"], sub["group"] = row["sample"], row.group
        for k, v in total.items():
            if k.startswith(("center_", "core_", "flank_")) and not k.endswith("possible"):
                sub[k] = v[j]
        frames.append(sub.loc[tf.hits > 0])
    save(pd.concat(frames, ignore_index=True), "tf_native")
    np.savez_compressed(
        CACHE / "tf_dose.npz",
        **{
            k: v[NS:]
            for k, v in total.items()
            if k.startswith(("center_", "core_", "flank_")) and v.ndim == 2
        },
        sample=DOSE["sample"].to_numpy(str),
        rep=DOSE.replicate,
        depth=DOSE.depth,
    )
    print("Verified all native and matched calls", tf.hits.sum(), (tf.hits > 0).sum(), flush=True)


if __name__ == "__main__":
    membership()
    with ProcessPoolExecutor(int(os.getenv("TF_WORKERS", 10))) as pool:
        list(pool.map(one, CHROMS))
    combine()
