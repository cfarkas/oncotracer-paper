"""Fetch selected public de-identified methylomes. Never download raw signal or a plasma cohort."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree as ET
import argparse, csv, hashlib, json, subprocess

HERE = Path(__file__).resolve().parents[1]
INDEX = HERE / "registry"
RAW = HERE.parents[1] / "Fig5/raw_data/public_methylomes"
S3 = "https://ont-open-data.s3.amazonaws.com/"
FTP = "https://ftp.ncbi.nlm.nih.gov/geo"


def downloads(group):
    if group == "ONT_TMP":
        # File 0 is a complete time batch, internally coordinate sorted. A byte prefix would bias coverage.
        for obj in ET.parse(INDEX / "ont_release.xml").findall("{*}Contents"):
            key = obj.findtext("{*}Key")
            if (
                "Barcoded_4plex_REP1/" in key
                and "/bam_pass/" in key
                and key.endswith("_0.bam")
                and key.split("/")[-2] in [f"barcode0{i}" for i in range(1, 5)]
            ):
                yield "REP1_" + key.split("/")[-2] + ".bam", S3 + key, int(obj.findtext("{*}Size"))
        return
    if group == "tables":
        yield "GSE280090/tables.xlsx", "https://pmc-oa-opendata.s3.amazonaws.com/PMC12513838.1/41588_2025_2321_MOESM3_ESM.xlsx", None
        yield "ALMA/alma.csv.gz", "https://github.com/f-marchi/ALMA/releases/download/v0.2.0/20samples_nanopore_866857cpgs.csv.gz", 20284141
        return
    for row in csv.DictReader((INDEX / (group + ".files")).open(), delimiter="\t"):
        name = row["Name"]
        if group in ["GSE209865", "GSE255044", "GSE237874", "GSE320108"]:
            if name.endswith("_RAW.tar"):
                yield name, f"{FTP}/series/{group[:-3]}nnn/{group}/suppl/{name}", int(row["Size"])
        elif name.endswith(".gz"):
            gsm = name.split("_")[0]
            yield name, f"{FTP}/samples/{gsm[:-3]}nnn/{gsm}/suppl/{name}", int(row["Size"])


def get(job):
    group, (name, url, size) = job
    file = RAW / ("" if group == "tables" else group) / name
    file.parent.mkdir(parents=True, exist_ok=True)
    if not file.is_file() or (size and file.stat().st_size != size):
        tmp = file.with_suffix(file.suffix + ".part")
        if tmp.exists() and size and tmp.stat().st_size >= size:
            tmp.unlink()
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--connect-timeout",
                "20",
                "--speed-limit",
                "1024",
                "--speed-time",
                "55",
                "--retry",
                "4",
                "-C",
                "-",
                "-o",
                tmp,
                url,
            ],
            check=True,
        )
        if size and tmp.stat().st_size != size:
            raise ValueError(f"Size mismatch for {name}, expected {size}")
        if name.endswith(".bam"):
            subprocess.run(["samtools", "quickcheck", tmp], check=True)
        tmp.replace(file)
    with file.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    print(group, name, file.stat().st_size, flush=True)
    return dict(file=str(file.relative_to(RAW)), url=url, bytes=file.stat().st_size, sha256=sha)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("groups", nargs="+")
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    for group in args.groups:
        jobs = [(group, item) for item in downloads(group)]
        assert jobs and (group != "ONT_TMP" or len(jobs) == 4)
        if group == "GSE280090":
            jobs.sort(key=lambda x: x[1][2])
        with ThreadPoolExecutor(args.workers) as pool:
            rows = list(pool.map(get, jobs))
        receipt = INDEX / (group + "_sha256.json")
        if receipt.exists():
            if json.loads(receipt.read_text()) != rows:
                raise ValueError(f"The data release has changed. Check {receipt} before updating.")
        else:
            receipt.write_text(json.dumps(rows, indent=2) + "\n")
