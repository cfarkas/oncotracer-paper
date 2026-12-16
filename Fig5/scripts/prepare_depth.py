"""Index molecules once per alignment. Reuse only matching input and decoder versions."""

from concurrent.futures import ThreadPoolExecutor
import json, hashlib, shutil, subprocess, os
from pathlib import Path
import pandas as pd
from blast_sites import FASTA, FIG, ROUTES

CACHE = FIG / "work/depth"
SRC = FIG / "scripts/cpg_reads.cpp"
BIN = CACHE / "cpg_reads"


def file_key(path):
    p = Path(path)
    return [p.name, p.stat().st_size, p.stat().st_mtime_ns]


def prepare(job):
    name, bam = job
    d = CACHE / name
    d.mkdir(exist_ok=True)
    stamp = d / "complete.json"
    signature = dict(
        bam=file_key(bam), genome=file_key(FASTA), script=hashlib.sha256(SRC.read_bytes()).hexdigest()
    )
    if (
        stamp.exists()
        and json.loads(stamp.read_text()) == signature
        and (d / "reads.tsv").exists()
        and (d / "sites.tsv").exists()
        and (d / "coordinates.tsv").exists()
    ):
        return
    print("Indexing", name, flush=True)
    subprocess.run([BIN, bam, FASTA, d / "reads.tmp", d / "sites.tmp", d / "coordinates.tmp"], check=True)
    for f in ("reads", "sites", "coordinates"):
        (d / (f + ".tmp")).replace(d / (f + ".tsv"))
    stamp.write_text(json.dumps(signature, indent=2) + "\n")
    print("Indexed", name, flush=True)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    prefix = Path(os.environ.get("HTSLIB_PREFIX", Path(shutil.which("samtools")).resolve().parents[1]))
    if not BIN.exists() or SRC.stat().st_mtime_ns > BIN.stat().st_mtime_ns:
        subprocess.run(
            [
                "c++",
                "-O3",
                "-std=c++17",
                SRC,
                "-I" + str(prefix / "include"),
                "-L" + str(prefix / "lib"),
                "-Wl,-rpath," + str(prefix / "lib"),
                "-lhts",
                "-o",
                BIN,
            ],
            check=True,
        )
    jobs = pd.read_table(ROUTES)[["sample", "analysis_modbam"]].drop_duplicates()
    assert len(jobs) == 27 and jobs["sample"].is_unique
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(prepare, jobs.itertuples(index=False, name=None)))
