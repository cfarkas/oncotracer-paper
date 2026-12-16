"""Build a restricted inventory from the study's library table. No clinical columns are copied."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "metadata/archive_preparation"
RAW = ROOT / "raw_data"
F1 = ROOT / "Fig1/source_data"


def table(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def save(dest, rows):
    if not rows:
        raise ValueError("Empty inventory")
    with tempfile.NamedTemporaryFile("w", dir=dest.parent, delete=False) as f:
        writer = csv.DictWriter(f, list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    Path(f.name).replace(dest)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sources():
    libraries = table(F1 / "cna_summary.tsv")
    groups = {}
    for r in table(F1 / "selected_cna_summary.tsv"):
        for key in r["represented_libraries"].split(";"):
            require(key not in groups, "Duplicate library in Figure 1")
            groups[key] = r["library_id"]
    require(len(groups) == len(libraries) == 64 and len(set(groups.values())) == 57,
            "Reconcile the library table with the current manuscript")
    bam = {r["selected_library_id"]: Path(r["bam"]) for r in table(F1 / "selected_coverage.tsv")
           if r["sequencing_technology"] == "Illumina"}
    routes = defaultdict(set)
    for r in table(ROOT / "Fig4/read_attention/source_data/cohort_assignments.tsv"):
        routes[r["sample"]].add(Path(r["analysis_modbam"]))
    require(len(bam) == 37 and len(routes) == 27, "Unexpected technology counts")
    nov = defaultdict(list)
    for r in table(ROOT / "run_settings/ont_nov2026_pool/state/paper_raw_files.tsv"):
        nov[r["sample"]].append(r)
    require(len(nov) == 8, "Check resequencing coverage")
    return libraries, groups, bam, routes, nov


def inventory():
    os.umask(0o077)
    OUT.mkdir(mode=0o700, exist_ok=True)
    require(not OUT.is_symlink() and not (OUT.stat().st_mode & 0o077), "Restrict the archive directory")
    libraries, groups, bam, routes, nov = sources()
    aliases = OUT / "key.tsv"
    byid = {x["library_id"]: x for x in table(aliases)} if aliases.exists() else {}
    specimens = {}
    key, files, analyses = [], [], []
    physical = set()
    for row in sorted(libraries, key=lambda r: r["library_id"]):
        lib, sample, collection = row["library_id"], row["sample"], row["collection"]
        old = byid.get(lib, {})
        alias = old.get("library") or "L" + secrets.token_hex(7)
        specimen = specimens.setdefault(groups[lib], old.get("specimen") or "S" + secrets.token_hex(7))
        require(not old or old["specimen"] == specimen, "Specimen link changed")
        ont = collection == "ONT"
        platform = "ONT" if ont else "Illumina"
        key.append(dict(library_id=lib, library=alias, specimen=specimen, collection=collection))
        if ont:
            require(len(routes[sample]) == 1, "Ambiguous modified alignment")
            alignment = next(iter(routes[sample]))
        else:
            alignment = bam[lib]
        require(alignment.is_file() and alignment.resolve().is_relative_to(ROOT), "Check BAM paths")
        analyses.append(dict(library=alias, specimen=specimen, platform=platform,
                             alignment=str(alignment.relative_to(ROOT)), bytes=alignment.stat().st_size,
                             mtime_ns=alignment.stat().st_mtime_ns))
        entries = []
        if sample in nov and ont:
            # Use the two original runs. Pooled POD5 files and links in the sample directory are copies.
            require(len({x["run"] for x in nov[sample]}) == 2, "Missing acquisition")
            for x in nov[sample]:
                f = ROOT / x["paper_file"]
                require(f.stat().st_size == int(x["bytes"]), "Acquisition size changed")
                entries.append((f, x["kind"], x["run"], x["sha256"]))
        elif ont:
            for category in ("fastq_pass", "fastq_fail", "pod5_pass", "pod5_fail"):
                base = RAW / "ONT" / sample / category
                paths = sorted(base.rglob("*.pod5" if category.startswith("pod5") else "*.fastq.gz"))
                require(paths or category.endswith("fail"), "Missing ONT input")
                entries.extend((f, category, "archived", "") for f in paths)
        else:
            for mate in ("R1", "R2"):
                ext = ".fq.gz" if collection == "Illumina_fresh" else ".fastq.gz"
                f = RAW / collection / (sample + "_" + mate + ext)
                entries.append((f, mate, "archived", ""))
        counts = Counter()
        for f, kind, acquisition, expected in entries:
            require(f.is_file() and f.resolve().is_relative_to(RAW) and not f.is_symlink(), "Check original path")
            stat = f.stat()
            require((stat.st_dev, stat.st_ino) not in physical, "Repeated physical input")
            physical.add((stat.st_dev, stat.st_ino))
            counts[kind] += 1
            ext = ".fastq.gz" if "fastq" in kind or kind in {"R1","R2"} else "." + f.suffix[1:]
            name = f"{alias}_{kind}_{counts[kind]:04}{ext}"
            files.append(dict(library=alias, specimen=specimen, platform=platform, name=name, kind=kind,
                              acquisition=acquisition, original=str(f.relative_to(ROOT)), bytes=stat.st_size,
                              mtime_ns=stat.st_mtime_ns, prior_sha256=expected))
    require(len({x["name"] for x in files}) == len(files), "Name collision")
    require(len({r["library"] for r in analyses}) == 64 and len(set(specimens.values())) == 57,
            "Alias collision")
    require(not byid or set(byid) == set(groups), "Library membership changed")
    require(len({r["alignment"] for r in analyses}) == len(analyses), "Repeated BAM")
    reference = Path(json.loads((ROOT / "Fig4/cpg_calling/inputs/hg38_lr_hq.json").read_text())
                     ["inputs"]["reference"]["path"])
    require(reference.is_file() and Path(str(reference) + ".fai").is_file(), "Missing assembly")
    subprocess.run(["samtools", "quickcheck", *[ROOT / r["alignment"] for r in analyses]], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    save(aliases, key)
    save(OUT / "originals.tsv", files)
    save(OUT / "alignments.tsv", analyses)
    (OUT / "reference.txt").write_text(str(reference) + "\n")
    save(OUT / "library_review.tsv", [dict(library=x["library"], specimen=x["specimen"], platform=x["platform"],
         public_read_consent="unverified", controlled_access_authorization="unverified", status="hold")
         for x in analyses]) if not (OUT / "library_review.tsv").exists() else None
    print(len(analyses), "libraries", len(files), "archived sources", sum(x["bytes"] for x in files),
          "bytes", dict(Counter(x["kind"] for x in files)), flush=True)


def check_file(row):
    f = ROOT / row["original"]
    require(f.resolve().is_relative_to(RAW) and not f.is_symlink(), "Changed original path")
    def unchanged():
        s = f.stat()
        require((s.st_size, s.st_mtime_ns) == (int(row["bytes"]), int(row["mtime_ns"])), "Original changed")
    unchanged()
    md5 = hashlib.md5(usedforsecurity=False)
    sha = hashlib.sha256()
    with f.open("rb") as stream:
        while block := stream.read(4 << 20):
            md5.update(block)
            sha.update(block)
    unchanged()
    require(not row["prior_sha256"] or sha.hexdigest() == row["prior_sha256"], "Intake hash mismatch")
    return [row["name"], row["bytes"], row["mtime_ns"], md5.hexdigest(), sha.hexdigest()]


def checksums(workers):
    # Partial receipts are resumable. An interrupted last line is never a valid receipt.
    os.umask(0o077)
    items = table(OUT / "originals.tsv")
    dst = OUT / "original_checksums.tsv"
    old = table(dst) if dst.exists() else []
    cache = {(a["name"], a["bytes"], a["mtime_ns"]): a for a in old if len(a.get("sha256") or "") == 64
             and len(a.get("md5") or "") == 32}
    retained = []
    jobs = []
    for row in items:
        s = (ROOT / row["original"]).stat()
        require((str(s.st_size), str(s.st_mtime_ns)) == (row["bytes"], row["mtime_ns"]), "Source changed")
        k = row["name"], row["bytes"], row["mtime_ns"]
        if k in cache:
            retained.append(cache[k])
        else:
            jobs.append(row)
    fields = ["name", "bytes", "mtime_ns", "md5", "sha256"]
    with tempfile.NamedTemporaryFile("w", dir=OUT, delete=False) as temp:
        w = csv.DictWriter(temp, fields, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(retained)
    Path(temp.name).replace(dst)
    done = len(retained)
    total = sum(int(x["bytes"]) for x in retained)
    with dst.open("a", buffering=1) as f, ThreadPoolExecutor(workers) as pool:
        out = csv.writer(f, delimiter="\t", lineterminator="\n")
        for a in pool.map(check_file, jobs):
            out.writerow(a)
            done += 1
            total += int(a[1])
            if done % 50 == 0 or done == len(items):
                print(time.strftime("%F %T"), done, "/", len(items), round(total / 1e9, 2), "GB", flush=True)
    require(len(table(dst)) == len(items), "Incomplete receipts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("inventory", "hash"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.step == "inventory":
        inventory()
    else:
        checksums(args.workers)
