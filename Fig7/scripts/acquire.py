"""Resumable public ONT download queue. Patient data are never sent to an archive."""

from catalog import BASE, RAW, REG, PRIOR, S3, PREFIX
from xml.etree import ElementTree as ET
from urllib.parse import quote
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import argparse, csv, fcntl, gzip, hashlib, json, shutil, subprocess, time

MANIFEST = REG / "files.tsv"
EXCLUSIONS = BASE / "provenance/ena_excluded.tsv"
LOG = RAW / "receipts"
LOG.mkdir(exist_ok=True)
ARCHIVE = "ONT_2026.11"
RUNS = {
    "PRJNA1146547": "PRJNA1146547",
    "PRJNA1176014": "GSE280038",
    "PRJNA1524258": "PRJNA1524258",
    "PRJNA1175557": "GSE279925",
    "PRJNA1302524": "GSE304784",
}
PREVIOUS = BASE.parent / "Fig5/raw_data/public_methylomes"


def excluded_ena():
    """Only skip failed copies with the same path and ENA checksum."""
    if not EXCLUSIONS.exists():
        return set()
    with EXCLUSIONS.open() as stream:
        return {(r["path"], r["expected"]) for r in csv.DictReader(stream, delimiter="\t")}


def excluded(row, failures):
    return row["priority"] == "1" and (row["path"], row["expected"]) in failures


def item(group, name, url, n, checksum="", run="", priority=0):
    assert not Path(name).is_absolute() and ".." not in Path(name).parts
    return dict(
        study=group, path=name, url=url, bytes=int(n), expected=checksum, run=run, priority=priority
    )


def geo(group, nanopore_ids=()):
    listing = REG / (group + ".files")
    if not listing.exists():
        listing = PRIOR / listing.name
    for row in csv.DictReader(listing.open(), delimiter="\t"):
        f = row["Name"]
        if group == "GSE289246":
            # Restrict mixed-platform crossNN to its 68 MinION low-pass genomes.
            if not f.startswith("GSM") or f.split("_")[0] not in nanopore_ids:
                continue
            gsm = f.split("_")[0]
            yield item(
                group,
                group + "/" + f,
                f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{gsm[:-3]}nnn/{gsm}/suppl/{f}",
                row["Size"],
            )
        elif f.endswith("_RAW.tar"):
            yield item(
                group,
                group + "/" + f,
                f"https://ftp.ncbi.nlm.nih.gov/geo/series/{group[:-3]}nnn/{group}/suppl/{f}",
                row["Size"],
            )


def catalog():
    raw = gzip.open(REG / "GSE289246.soft.gz", "rt").read()
    nanopore_ids = {
        s.splitlines()[0].strip()
        for s in raw.split("^SAMPLE = ")[1:]
        if "!Sample_platform_id = GPL24106" in s and "!Sample_description = low-pass WGS" in s
    }
    cross = list(geo("GSE289246", nanopore_ids))
    assert len(cross) == len(nanopore_ids) == 68
    yield from cross
    for k in ("GSE279925", "GSE255044", "GSE280038"):
        yield from geo(k)
    for k in ("GSE237874", "GSE280090", "GSE304784", "GSE209865"):
        dest = RAW / k
        if not dest.exists():
            dest.symlink_to(PREVIOUS / k, target_is_directory=True)
        for r in json.loads((PRIOR / (k + "_sha256.json")).read_text()):
            p = RAW / r["file"]
            assert p.exists() and p.stat().st_size == int(r["bytes"])
            yield item(k, r["file"], r["url"], r["bytes"], r["sha256"])
    for acc, study in RUNS.items():
        for r in csv.DictReader((REG / (acc + ".tsv")).open(), delimiter="\t"):
            if r["instrument_platform"] != "OXFORD_NANOPORE" or r["library_source"] != "GENOMIC":
                continue
            # Prefer original BAM over converted FASTQ for the same molecules.
            form = "submitted" if r["submitted_ftp"].endswith(".bam") else "fastq"
            for path, size, md5 in zip(
                *(r[form + "_" + key].split(";") for key in ("ftp", "bytes", "md5")), strict=True
            ):
                assert path.startswith("ftp.sra.ebi.ac.uk/") and len(md5) == 32
                name = acc + "/" + r["run_accession"] + "/" + Path(path).name
                yield item(study, name, "https://" + path, size, md5, r["run_accession"], 1)
    existing = {r["url"]: r for r in json.loads((PRIOR / "ONT_TMP_sha256.json").read_text())}
    for file in sorted(REG.glob("ont*.xml")):
        root = ET.parse(file)
        assert root.findtext("{*}Prefix") == PREFIX
        for obj in root.findall("{*}Contents"):
            key = obj.findtext("{*}Key")
            if ".DS_Store" in key or not int(obj.findtext("{*}Size")):
                continue
            assert key.startswith(PREFIX)
            name = ARCHIVE + "/" + key.removeprefix(PREFIX)
            url = S3 + quote(key, safe="/")
            if url in existing:
                old = PREVIOUS / existing[url]["file"]
                dst = RAW / name
                dst.parent.mkdir(exist_ok=True, parents=True)
                if not dst.exists():
                    dst.symlink_to(old)
                assert dst.samefile(old)
            kind = 2 if "/bam_pass/" in key else 4 if key.endswith(".pod5") else 3
            yield item(
                ARCHIVE,
                name,
                url,
                obj.findtext("{*}Size"),
                obj.findtext("{*}ETag").strip('"'),
                name.split("/")[1],
                kind,
            )
    assert root.findtext("{*}IsTruncated") == "false"


def receipt(a):
    return LOG / (hashlib.sha256(a["path"].encode()).hexdigest() + ".json")


def digest(file, expected):
    # S3 uses the MD5 of ordered 8 MiB part digests for this multipart release.
    sha = hashlib.sha256()
    md5 = hashlib.md5()
    parts = 0
    with file.open("rb") as f:
        while b := f.read(8 * 1024 * 1024):
            sha.update(b)
            if "-" in expected:
                md5.update(hashlib.md5(b).digest())
                parts += 1
            elif len(expected) == 32:
                md5.update(b)
    actual = (
        md5.hexdigest() + f"-{parts}"
        if parts
        else sha.hexdigest() if len(expected) == 64 else md5.hexdigest()
    )
    if expected and actual != expected:
        raise ValueError(f"checksum {actual} != {expected}")
    return sha.hexdigest()


def valid_receipt(a, f, meta):
    stat = f.stat()
    return (
        stat.st_size == int(a["bytes"])
        and meta["mtime"] == stat.st_mtime_ns
        and all(meta.get(k) == a[k] for k in ["path", "expected", "url", "study"])
        and len(meta["sha256"]) == 64
    )


def retrieve(a):
    f = RAW / a["path"]
    log = receipt(a)
    n = int(a["bytes"])
    if log.exists() and f.exists() and f.stat().st_size == n:
        meta = json.loads(log.read_text())
        if valid_receipt(a, f, meta):
            return True
    f.parent.mkdir(parents=True, exist_ok=True)
    part = f.with_suffix(f.suffix + ".part")
    try:
        url = a["url"]
        if not f.exists():
            if shutil.disk_usage(RAW).free < n + 100 * 1024**3:
                raise OSError("insufficient destination space")
            # An interrupted stream may still have written useful bytes. Reopen the file
            # and resume at its actual length. ENA exposes the same volume on two hosts.
            failures = 0
            hosts = [url]
            if url.startswith("https://ftp.sra.ebi.ac.uk/"):
                hosts.append(url.replace("ftp.sra.ebi.ac.uk", "ftp.ebi.ac.uk"))
            while not part.exists() or part.stat().st_size < n:
                start = part.stat().st_size if part.exists() else 0
                url = hosts[failures % len(hosts)]
                ret = subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--continue-at",
                        "-",
                        "--connect-timeout",
                        "25",
                        "--speed-limit",
                        "8192",
                        "--speed-time",
                        "100",
                        "--output",
                        part,
                        url,
                    ]
                )
                if ret.returncode == 0:
                    break
                size = part.stat().st_size if part.exists() else 0
                failures = 0 if size - start >= 8 * 1024**2 else failures + 1
                if failures >= 6:
                    raise OSError(f"curl {ret.returncode}, {size}/{n} bytes")
                time.sleep(2 + failures * 4)
        src = f if f.exists() else part
        if src.stat().st_size != n:
            raise ValueError(f"incomplete {src.stat().st_size} of {n}")
        try:
            checksum = digest(src, a["expected"])
        except ValueError:
            if src == part:
                part.replace(part.with_suffix(".invalid"))
            raise
        if f.suffix == ".bam":
            subprocess.run(["samtools", "quickcheck", "-u", src], check=True)
        if f.suffix == ".tar":
            subprocess.run(["tar", "tf", src], stdout=subprocess.DEVNULL, check=True)
        if f.suffix == ".gz" and not a["expected"]:
            subprocess.run(["gzip", "-t", src], check=True)
        if src == part:
            part.replace(f)
            part.with_suffix(".invalid").unlink(missing_ok=True)
        data = dict(
            a, retrieved_url=url, sha256=checksum, mtime=f.stat().st_mtime_ns, verified=time.time()
        )
        temp = log.with_suffix(".new")
        temp.write_text(json.dumps(data, indent=1) + "\n")
        temp.replace(log)
        print("OK", a["study"], a["path"], n, flush=True)
        return True
    except Exception as exc:
        print("FAIL", a["path"], str(exc)[:235], flush=True)
        return False


def status(rows):
    counts = Counter()
    sizes = Counter()
    done = Counter()
    stored = Counter()
    for row in rows:
        k = row["study"]
        counts[k] += 1
        sizes[k] += int(row["bytes"])
        f = RAW / row["path"]
        part = f.with_suffix(f.suffix + ".part")
        if f.exists():
            stored[k] += f.stat().st_size
            if receipt(row).exists() and valid_receipt(row, f, json.loads(receipt(row).read_text())):
                done[k] += 1
        elif part.exists():
            stored[k] += part.stat().st_size
    for k in sorted(counts):
        print(k, f"{done[k]}/{counts[k]} verified", f"{stored[k]/1e9:.3f}/{sizes[k]/1e9:.3f} GB")
    print(
        "TOTAL",
        sum(done.values()),
        len(rows),
        f"{sum(stored.values())/1e9:.2f}/{sum(sizes.values())/1e9:.2f} GB",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["plan", "fetch", "status"])
    p.add_argument("--lane", choices=["all", "geo", "ena", "bam", "aux", "signal"], default="all")
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    if args.action == "plan":
        rows = list(catalog())
        assert len({r["path"] for r in rows}) == len(rows)
        with MANIFEST.open("w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys(), delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    rows = list(csv.DictReader(MANIFEST.open(), delimiter="\t"))
    if args.lane != "all":
        lane = str(["geo", "ena", "bam", "aux", "signal"].index(args.lane))
        rows = [a for a in rows if a["priority"] == lane]
    failures = excluded_ena()
    active = [a for a in rows if not excluded(a, failures)]
    if len(active) < len(rows):
        print(f"{len(rows) - len(active)} ENA files excluded after failed transfers.")
    rows = active
    if args.action == "fetch":
        if args.lane == "all":
            p.error("Select a download lane or run bash Fig7/download.sh")
        lock = (RAW / (args.lane + ".lock")).open("w")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows.sort(
            key=lambda r: (
                int(r["priority"]),
                0 if r["path"].endswith("_0.bam") else 1,
                int(r["bytes"]),
            )
        )
        if args.lane == "ena":
            # Give every study a slot, including the larger B-ALL BAMs.
            seen = Counter()

            def priority(r):
                k = r["study"]
                seen[k] += 1
                return (min(seen[k], 2), int(r["bytes"]))

            rows.sort(key=priority)
        pending = rows
        for attempt in range(4):
            with ThreadPoolExecutor(args.workers) as pool:
                pending = [row for row, ok in zip(pending, pool.map(retrieve, pending)) if not ok]
            if not pending:
                break
            if attempt < 3:
                time.sleep(45 * (attempt + 1))
        status(rows)
        raise SystemExit(bool(pending))
    status(rows)
