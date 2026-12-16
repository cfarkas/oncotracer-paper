"""Make local, restricted reference projections and summary tracks. No upload step."""
from concurrent.futures import ThreadPoolExecutor
import argparse
from collections import Counter
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from inventory import ROOT, F1, OUT, require, table, save
from test_projection import build

BIN = OUT / "reference_projection"
DERIVED = OUT / "derived"
REF = Path((OUT / "reference.txt").read_text().strip())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identity(path):
    s = path.stat()
    return [path.name, s.st_size, s.st_mtime_ns]


def inputs():
    chosen = {r["selected_library_id"]: r for r in table(F1 / "selected_coverage.tsv")}
    keys = {r["library"]: r["library_id"] for r in table(OUT / "key.tsv")}
    libraries = {r["library_id"]: r for r in table(F1 / "cna_summary.tsv")}
    rows = []
    for row in table(OUT / "alignments.tsv"):
        lib = keys[row["library"]]
        sample = libraries[lib]["sample"]
        if row["platform"] == "ONT":
            # Figure 1 and the modification analysis use different alignments of the same library.
            paths = list((ROOT / "oncotracer_outputs").glob(
                "ONT_*/results/01_samurai_ont/bam/" + sample + ".sorted.bam"))
            require(len(paths) == 1, "Ambiguous ONT depth input")
            aligned = paths[0]
        else:
            aligned = ROOT / row["alignment"]
        require(aligned.is_file() and aligned.resolve().is_relative_to(ROOT), "Missing input")
        observed = chosen.get(lib)
        if observed:
            require(aligned.samefile(observed["bam"]), "Depth source has changed")
        row.update(bam=aligned, sample=sample, observed=observed, stamp=identity(aligned))
        rows.append(row)
    require(len(rows) == len(set(keys)) == 64 and len(chosen)==57, "Library set changed")
    require(len({r["bam"].resolve() for r in rows}) == 64, "Duplicate alignment")
    return sorted(rows, key=lambda x:x["stamp"][1])


def measure(prog, *args):
    result = subprocess.run([prog,*args], text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError("Projection or verification failed: " + result.stderr[-250:])
    return tuple(map(int, result.stdout.split()))


def process(row):
    name, path = row["library"], row["bam"]
    dest = DERIVED / name
    signature = dict(source=row["stamp"], reference=identity(REF), tool=sha(BIN))
    if dest.exists():
        r = json.loads((dest/"verified.json").read_text())
        require(r["inputs"] == signature and all(sha(dest/k)==v for k,v in r["files"].items()),
                "Existing output changed, review before overwriting")
        return r["result"]
    require(shutil.disk_usage(OUT).free > 100 * 1024**3, "Low free space")
    with tempfile.TemporaryDirectory(dir=DERIVED) as tmp:
        stage = Path(tmp)
        output = stage / (name + ".reference.bam")
        depth = stage / (name + ".depth100kb.tsv")
        subprocess.run(["samtools","quickcheck",path], check=True)
        records, kept, bases = measure(BIN,"project",REF,path,output,depth)
        require(identity(path) == row["stamp"], "Input changed during processing")
        subprocess.run(["samtools","quickcheck",output], check=True)
        require(measure(BIN,"verify",REF,output)==(kept,kept,bases), "Verification failed")
        subprocess.run(["samtools","index","-@", "2",output], check=True)
        require(sum(int(x["aligned_bases"]) for x in table(depth)) == bases, "Binning failed")
        if row["observed"]:
            original = row["observed"]
            require((kept,bases)==(int(original["retained_reads"]),int(original["aligned_bases"])),
                    "Figure 1 coverage differs")
        summary = dict(library=name,platform=row["platform"], input_records=records, retained=kept,
                       aligned_bases=bases, matches_figure1="yes" if row["observed"] else "not selected",
                       release="hold")
        receipt = dict(inputs=signature,result=summary,files={f.name:sha(f) for f in stage.iterdir()})
        (stage / "verified.json").write_text(json.dumps(receipt, indent=2)+"\n")
        stage.rename(dest)
    print(time.strftime("%F %T"), row["platform"], "verified", name, kept, bases, flush=True)
    return summary


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    os.umask(0o077)
    DERIVED.mkdir(mode=0o700, exist_ok=True)
    lock = (OUT / "projection.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    rows=inputs()
    build(BIN)
    # Test one selected library from each platform before launching the complete queue.
    pilots=[next(x for x in rows if x["observed"] and x["platform"]==k) for k in ("ONT","Illumina")]
    with ThreadPoolExecutor(args.workers) as pool:
        checks=list(pool.map(process,pilots))
        save(OUT / "pilot.tsv", checks)
        if args.pilot:
            return
        errors=[]
        jobs=[pool.submit(process,r) for r in rows if r not in pilots]
        for job in jobs:
            try:
                checks.append(job.result())
            except Exception as e:
                errors.append(str(e))
                print("ERROR", str(e), flush=True)
    save(OUT / "projections.tsv", checks)
    require(not errors and len(checks)==64 and sum(r["matches_figure1"]=="yes" for r in checks)==57,
            "Review incomplete projections")
    print("Verified",dict(Counter(r["platform"] for r in checks)),flush=True)


if __name__=="__main__":
    main()
