"""Shared data definitions for the regulatory analysis. Coordinates are 0-based GRCh38."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pandas as pd
from blast_sites import FIG, OUT, FASTA, ROUTES

RAW = FIG / "raw_data/regulatory"
CACHE = FIG / "work/regulatory"
CACHE.mkdir(exist_ok=True, parents=True)
PAPER = FIG.parent
MOTIFS = RAW / "JASPAR2022_CORE_vertebrates_non-redundant_pfms_jaspar.txt"
CALL = np.dtype([("read", "<u4"), ("pos", "<u4"), ("chr", "u1"), ("m", "u1"), ("h", "u1"), ("pad", "u1")])
META = pd.read_table(OUT / "clinical.tsv")
META["group"] = META.clinical_group.map(
    {
        "Acute myeloid leukemia": "AML",
        "Acute lymphoblastic leukemia": "ALL",
        "Non-oncological control": "Control",
    }
).where(META.domain == "blood", "CNS")
META["material"] = META.registry_specimen
assert META.loc[META["sample"] == "LocalStudya2d6a6a8276176f8", "material"].item() == "CNS tissue"
LENGTHS = (
    pd.read_table(FASTA + ".fai", header=None, index_col=0)
    .loc[[f"chr{i}" for i in range(1, 23)], 1]
    .to_numpy()
)
ROUTE = (
    pd.read_table(ROUTES)[["sample", "analysis_modbam"]]
    .drop_duplicates()
    .set_index("sample")
    .analysis_modbam
)
assert len(ROUTE) == len(META) == 27 and META.group.notna().all()


def save(frame, name):
    frame.to_csv(OUT / (name + ".tsv"), index=False, sep="\t", float_format="%.11g")


def load(name):
    return pd.read_table(OUT / (name + ".tsv"))


def sha(f):
    with Path(f).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def states(calls):
    """State 0 is an ambiguous call, 1 is canonical cytosine, 2 is 5mC, 3 is 5hmC."""
    m, h = calls["m"], calls["h"]
    return np.select([m >= 205, h >= 205, (m.astype(np.int16) + h) <= 50], [2, 3, 1], 0).astype("u1")


def positions(sid):
    return np.memmap(CACHE / (sid + ".bin"), mode="r", dtype=CALL)


def decode(sid):
    p = Path(ROUTE.loc[sid])
    meta = json.loads((FIG / "work/depth" / sid / "complete.json").read_text())
    assert meta["bam"] == [p.name, p.stat().st_size, p.stat().st_mtime_ns]
    signature = dict(source=meta["bam"], code=sha(FIG / "scripts/tf_positions.cpp"), genome=meta["genome"])
    cache = CACHE / (sid + ".bin")
    stamp = CACHE / (sid + ".json")
    if not (stamp.exists() and cache.exists() and json.loads(stamp.read_text()) == signature):
        tmp = cache.with_suffix(".partial")
        subprocess.run([CACHE / "tf_positions", p, FASTA, tmp], check=True)
        tmp.replace(cache)
    raw = positions(sid)
    a = pd.read_table(FIG / "work/depth" / sid / "reads.tsv", header=None, dtype="i4").to_numpy()
    assert np.array_equal(a[raw["read"], 0], raw["chr"])
    state = states(raw)
    for k, code in enumerate([2, 3, 1]):
        np.testing.assert_array_equal(
            np.bincount(raw["read"][state == code], minlength=len(a)), a[:, k + 2]
        )
    stamp.write_text(json.dumps(signature, indent=2) + "\n")
    print(sid, len(raw), "verified calls", flush=True)


if __name__ == "__main__":
    prefix = Path(os.environ.get("HTSLIB_PREFIX", Path(shutil.which("samtools")).resolve().parents[1]))
    subprocess.run(
        [
            "c++",
            "-O3",
            "-std=c++17",
            FIG / "scripts/tf_positions.cpp",
            "-I" + str(prefix / "include"),
            "-L" + str(prefix / "lib"),
            "-Wl,-rpath," + str(prefix / "lib"),
            "-lhts",
            "-o",
            CACHE / "tf_positions",
        ],
        check=True,
    )
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(decode, META["sample"]))
