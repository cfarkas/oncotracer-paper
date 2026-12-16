"""Map public CNS calls by 450K probe ID. Do not match hg19 to hg38 positions."""

from concurrent.futures import ThreadPoolExecutor
import gzip, re, tarfile
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack, save_npz
from catalog import BASE, RAW, REG

PAPER = BASE.parent
WORK = BASE / "work/public_cns"
WORK.mkdir(exist_ok=True)
CALLS = PAPER / "Fig4/cpg_calling/classifiers/dorado_sup52_cpg_v2"
annotation = pd.read_csv(
    CALLS / "LocalStudya2d6a6a8276176f8/bed/merged_probes_methyl_calls.txt",
    sep="\t",
    usecols=["ID_REF", "chr"],
    dtype=str,
)
probes = pd.Index(annotation.ID_REF)
assert probes.is_unique
autosomes = annotation.chr.isin(map(str, range(1, 23))).values


def encode(ids, states):
    idx = probes.get_indexer(ids)
    vals = np.asarray(states, dtype=float)
    good = (idx >= 0) & np.isfinite(vals) & autosomes[idx] & (vals != 0.5)
    u = idx[good]
    assert (vals[good] >= 0).all() and (vals[good] <= 1).all()
    # Opposing measurements of one dyad cancel. Missing data always remain zero.
    values = np.where(vals[good] > 0.5, 1, -1).astype("i4")
    v = csr_matrix((values, (np.zeros(len(u), int), u)), shape=(1, len(probes)))
    v.eliminate_zeros()
    return v.sign().astype("i1")


def read_bed(stream, expected=None):
    d = pd.read_csv(stream, sep=r"\s+", usecols=["probe_id", "methylation_call"]).dropna()
    if expected is not None:
        assert len(d) == expected, (len(d), expected)
    return encode(d.probe_id, d.methylation_call)


def samples(k):
    raw = gzip.open(REG / (k + ".soft.gz"), "rt").read().split("^SAMPLE = ")[1:]
    result = {}
    for item in raw:
        if "!Sample_platform_id = GPL24106" not in item:
            continue
        if k == "GSE289246" and "!Sample_description = low-pass WGS" not in item:
            continue
        lines = item.splitlines()
        sample = lines[0].strip()
        name = next(s.split(" = ", 1)[1] for s in lines if s.startswith("!Sample_title = "))
        # Only reference diagnoses are outcomes. The study's own model calls are ignored.
        diagnosis = next(
            (
                s.split(": ", 1)[1]
                for s in lines
                if s.startswith(
                    (
                        "!Sample_characteristics_ch1 = reference diagnosis: ",
                        "!Sample_characteristics_ch1 = tumor type: ",
                    )
                )
            ),
            "",
        )
        unit = re.sub(r"-[A-D]$", "", name) if k == "GSE209865" else name
        result[sample] = dict(study=k, sample=sample, unit=unit, diagnosis=diagnosis)
    return result


def series(k):
    meta = samples(k)
    found = set()
    with tarfile.open(RAW / k / f"{k}_RAW.tar") as archive:
        for member in archive:
            if ".bed" not in member.name:
                continue
            gsm = member.name.split("_")[0]
            assert gsm in meta and gsm not in found
            found.add(gsm)
            with gzip.open(archive.extractfile(member), "rb") as f:
                yield meta[gsm], read_bed(f)
    assert found == set(meta)


def cross(item):
    gsm, row = item
    (path,) = list((RAW / "GSE289246").glob(gsm + "_*.gz"))
    df = pd.read_csv(path, sep="\t", usecols=[9, 10, 11], low_memory=False)
    df.columns = ["n", "percent", "id"]
    df = df.dropna(subset=["id"])
    df = df[df.id.str.startswith("cg") & (df.n > 0)]
    return row, encode(df.id, df.percent / 100)


def local():
    meta = pd.read_table(PAPER / "Fig5/source_data/clinical.tsv").set_index("sample")
    status = pd.read_table(PAPER / "Fig1/source_data/figure_methylome_rows.tsv")
    for r in status.query('model=="Sturgeon" and display_status=="completed"').itertuples():
        sample = r.library_id.split(":")[1]
        if r.recall_applied:
            path = CALLS / sample / "bed/merged_probes_methyl_calls.bed"
        elif sample == "LocalStudy4a830837af728a1c":
            path = (
                PAPER
                / "Fig4/cpg_calling/classifiers/full_native_replay/sturgeon_inputs"
                / f"{sample}.bed"
            )
        else:
            path = (
                PAPER
                / "oncotracer_outputs/ONT_Nov2026/results/07_methylation/samples"
                / sample
                / "07_methylation/sturgeon"
                / sample
                / f"{sample}.sturgeon.bed"
            )
        assert meta.loc[sample, "domain"] == "CNS"
        info = dict(
            study="This Study",
            sample=sample,
            unit=meta.loc[sample, "donor"],
        )
        yield info, read_bed(path, int(r.covered_probes))


if __name__ == "__main__":
    assert len(samples("GSE289246")) == 68
    for k in ("This Study", "GSE209865", "GSE255044", "GSE289246"):
        with ThreadPoolExecutor(4) as pool:
            rows = (
                local()
                if k == "This Study"
                else pool.map(cross, samples(k).items()) if k == "GSE289246" else series(k)
            )
            info, values = zip(*rows)
            x = vstack(values, format="csr")
            df = pd.DataFrame(info)
            df["measured"] = x.getnnz(axis=1)
            print(
                k,
                len(df),
                df.unit.nunique(),
                int(df.measured.min()),
                int(df.measured.max()),
                flush=True,
            )
            assert len(df) == {"This Study": 11, "GSE209865": 415, "GSE255044": 21, "GSE289246": 68}[k]
            save_npz(WORK / (k + ".npz"), x)
            df.to_csv(WORK / (k + ".tsv"), sep="\t", index=False)
