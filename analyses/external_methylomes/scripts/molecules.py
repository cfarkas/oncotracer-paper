"""Reapply Figures 5C and 7D–E to complete early time batches from independent native DNA."""

from concurrent.futures import ProcessPoolExecutor
import subprocess, sys, re
import pysam
from shared import RAW, WORK, F5, np, pd, save
from tf_common import CALL, LENGTHS, states, FASTA
import tf_promoters as promoter
import tf_linked as linked
from native_depth import summarize

study = "ONT 2026.11"
samples = [f"REP1_barcode0{i}" for i in range(1, 5)]
folder = WORK / "ont"
folder.mkdir(exist_ok=True)


def positions(sample):
    return np.memmap(folder / (sample + ".bin"), mode="r", dtype=CALL)


def prepare(sample):
    path = RAW / "ONT_TMP" / (sample + ".bam")
    tmp = folder / (sample + ".tmp")
    idx = folder / (sample + ".bin")
    program = F5 / "work/regulatory/tf_positions"
    out = subprocess.run([program, path, FASTA, tmp], check=True, capture_output=True, text=True)
    molecules = int(re.search(r"(\d+) primary autosomal", out.stderr).group(1))
    tmp.replace(idx)
    calls = positions(sample)
    assert calls["read"].max() < molecules and np.all(np.diff(calls["chr"].astype(int)) >= 0)
    a = np.zeros((molecules, 5), dtype="i4")
    with pysam.AlignmentFile(path, threads=2) as bam:
        assert "5mCG_5hmCG" in bam.header.to_dict()["RG"][0]["DS"]
        names = {bam.get_tid("chr" + str(i)): i for i in range(1, 23)}
        i = 0
        for r in bam:
            if r.flag & 3844 or r.mapping_quality < 20 or r.reference_id not in names:
                continue
            a[i, 0] = names[r.reference_id]
            a[i, 1] = sum(n for op, n in r.cigartuples if op in (0, 7, 8))
            i += 1
    assert i == molecules
    np.testing.assert_array_equal(a[calls["read"], 0], calls["chr"])
    codes = states(calls)
    for j, code in enumerate([2, 3, 1], 2):
        a[:, j] = np.bincount(calls["read"][codes == code], minlength=i)
    np.save(folder / (sample + ".npy"), a)
    print(sample, molecules, a[:, 1].sum() / LENGTHS.sum(), a[:, 2:].sum(axis=0), flush=True)


def precision():
    results = []
    for j, s in enumerate(samples):
        reads = np.load(folder / (s + ".npy"))
        rng = np.random.default_rng(891220 + j)
        for rep in range(12):
            rank = rng.permutation(len(reads))
            bases = np.cumsum(reads[rank, 1], dtype="i8")
            for target in [0.01, 0.02, 0.03, None]:
                n = (
                    len(rank)
                    if target is None
                    else int(bases.searchsorted(target * LENGTHS.sum(), side="right"))
                )
                assert n == len(rank) if target is None else n < len(rank)
                full = summarize(reads[rank[:n]])
                first = summarize(reads[rank[:n:2]])
                second = full - first
                n1 = first[1:].sum(axis=0)
                n2 = second[1:].sum(axis=0)
                ok = (n1 >= 100) & (n2 >= 100)
                assert ok.sum() >= 10
                for k, state in [(1, "5mC"), (2, "5hmC")]:
                    r = np.corrcoef(first[k, ok] / n1[ok], second[k, ok] / n2[ok])[0, 1]
                    results.append(
                        dict(
                            study=study,
                            sample=s,
                            draw=rep,
                            depth=target or "batch",
                            observed=full[0].sum() / LENGTHS.sum(),
                            reads=n,
                            chromosomes=ok.sum(),
                            mark=state,
                            r=r,
                        )
                    )
    df = save(pd.DataFrame(results), "half_draws")
    summary = (
        df.groupby(["study", "sample", "depth", "mark"], sort=False)
        .agg(
            r=("r", "median"),
            observed=("observed", "median"),
            q1=("r", lambda x: x.quantile(0.25)),
            q3=("r", lambda x: x.quantile(0.75)),
        )
        .reset_index()
    )
    save(summary, "halves")
    print(summary.groupby(["depth", "mark"], sort=False).r.median())


def combine(c):
    def load(key):
        heads = np.load(folder / f"{key}_{c}.npz")["heads"]
        frame = pd.DataFrame(heads, columns=["sample", "read", key, key + "_island", "n", "m", "h", "size"])
        frame[key + "_rate"] = (frame.m + frame.h) / frame.n
        return frame.drop(columns=["n", "m", "h", "size"])

    pairs = load("TSS").merge(load("CTCF"), on=["sample", "read"])
    pairs["distance"] = (pairs.TSS - pairs.CTCF).abs()
    # Select the closest eligible pair BEFORE applying the island filter, as in Figure 6.
    a = (
        pairs[pairs.distance.between(1000, 10000)]
        .sort_values(["distance", "TSS", "CTCF"])
        .drop_duplicates(["sample", "read"])
    )
    return a[(a.TSS_island == 0) & (a.CTCF_island == 0)].assign(chrom=c)


def links():
    promoter.META = pd.DataFrame({"sample": samples})
    promoter.positions = positions
    promoter.GENES = promoter.transcript_starts()
    promoter.OUT = folder
    with ProcessPoolExecutor(6) as workers:
        list(workers.map(promoter.collect, range(1, 23)))
    a = pd.concat([combine(i) for i in range(1, 23)], ignore_index=True)
    assert not a.duplicated(["sample", "read"]).any()
    a["sample"] = np.array(samples)[a["sample"].astype(int)]
    a["state"] = np.select([a.TSS_rate <= 0.2, a.TSS_rate >= 0.8], ["low", "high"], "intermediate")
    tab = (
        a.groupby(["sample", "state"])
        .agg(
            reads=("read", "size"),
            mean_ctcf_pct=("CTCF_rate", lambda x: 100 * x.mean()),
            median_distance=("distance", "median"),
        )
        .reset_index()
    )
    print(save(tab.assign(study=study), "linked"))
    # The local implementation runs the same 200,000 within-pair permutations.
    linked.save = lambda x, name: save(x.assign(study=study), "within_locus")
    linked.within_locus(a)


if __name__ == "__main__":
    if "--reuse" not in sys.argv:
        with ProcessPoolExecutor(4) as workers:
            list(workers.map(prepare, samples))
    precision()
    links()
