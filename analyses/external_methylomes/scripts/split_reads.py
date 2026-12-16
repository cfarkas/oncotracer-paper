"""Compare split-half reproducibility at equal call budgets. Keep entire molecules intact."""

import gzip, tarfile
from shared import F5, RAW, WORK, SOURCE, np, pd, save
from native_depth import summarize


def sturgeon():
    # The BED files are probe-restricted. Read the genome-wide, per-read files.
    archive = RAW / "GSE237874/GSE237874_RAW.tar"
    with tarfile.open(archive) as tar:
        for entry in tar:
            if not entry.name.endswith("per_read_modified_base_calls.txt.gz"):
                continue
            sample = entry.name.split("_")[0]
            arr = WORK / (sample + ".npy")
            if not arr.is_file():
                with gzip.open(tar.extractfile(entry)) as f:
                    a = pd.read_table(
                        f,
                        usecols=["read_id", "chrm", "mod_log_prob", "can_log_prob", "mod_base"],
                        dtype={"chrm": "category", "mod_base": "category"},
                    )
                assert a.mod_base.unique().tolist() == ["m"]
                prob = np.exp(a.mod_log_prob.to_numpy())
                unmod = np.exp(a.can_log_prob.to_numpy())
                assert np.abs(prob + unmod - 1).max() < 0.001
                a["m"] = (prob >= 0.80).astype(int)
                a["u"] = (unmod >= 0.80).astype(int)
                a["chrom"] = (
                    a.chrm.astype(str)
                    .str.replace("chr", "", regex=False)
                    .map({str(i): i for i in range(1, 23)})
                )
                # Keep one autosome per read. CHM13 coordinates are never projected onto GRCh38.
                g = a.dropna(subset=["chrom"]).groupby("read_id", sort=False)
                reads = g.agg(
                    chrom=("chrom", "first"), chroms=("chrom", "nunique"), m=("m", "sum"), u=("u", "sum")
                )
                b = (
                    reads[reads.chroms == 1]
                    .assign(bp=0, h=0)[["chrom", "bp", "m", "h", "u"]]
                    .to_numpy("i4")
                )
                np.save(arr, b)
            yield "GSE237874", sample, np.load(arr), False


def sources():
    yield from sturgeon()
    for i in range(1, 5):
        name = f"REP1_barcode0{i}"
        yield "ONT 2026.11", name, np.load(WORK / "ont" / (name + ".npy")), True
    for row in pd.read_table(SOURCE / "clinical.tsv").itertuples():
        a = pd.read_table(F5 / "work/depth" / row.sample / "reads.tsv", header=None, dtype="i4")
        yield "This Study", row.sample, a.to_numpy(), True


def main():
    rows = []
    for number, (study, sample, a, two) in enumerate(sources()):
        a = a[a[:, 2:].sum(1) > 0]
        rng = np.random.default_rng(630920 + number)
        n = a[:, 2:].sum()
        print(study, sample, len(a), n, flush=True)
        for rep in range(12):
            x = a[rng.permutation(len(a))]
            c = np.cumsum(x[:, 2:].sum(1))
            for target in [50000, 100000, 200000, 400000, 600000, 1000000]:
                if n < target:
                    continue
                size = c.searchsorted(target, side="right")
                first = summarize(x[:size:2])[1:]
                second = summarize(x[1:size:2])[1:]
                left, right = first.sum(0), second.sum(0)
                good = (left >= 100) & (right >= 100)
                for i, mark in enumerate(["5mC", "5hmC"] if two else ["5mC"]):
                    corr = np.nan
                    if good.sum() >= 10:
                        corr = np.corrcoef(first[i, good] / left[good], second[i, good] / right[good])[0, 1]
                    rows.append(
                        dict(
                            study=study,
                            sample=sample,
                            mark=mark,
                            budget=target,
                            draw=rep,
                            observed=c[size - 1],
                            molecules=size,
                            chromosomes=good.sum(),
                            r=corr,
                        )
                    )
    raw = save(pd.DataFrame(rows), "split_draws")
    stats = (
        raw.groupby(["study", "sample", "mark", "budget"])
        .agg(
            draws=("r", "count"),
            observed=("observed", "median"),
            r=("r", "median"),
            chromosomes=("chromosomes", "median"),
            q1=("r", lambda x: x.quantile(0.25)),
            q3=("r", lambda x: x.quantile(0.75)),
        )
        .reset_index()
    )
    save(stats, "split")
    print(stats.groupby(["study", "mark", "budget"]).r.agg(["count", "median"]).round(3).to_string())


if __name__ == "__main__":
    main()
