"""Retrieve published native Nanopore methylation calls from sorted neuronal populations for Supplementary Figure 6."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from indexed_bed import interval_rows, linear_offsets

ROOT = Path(__file__).resolve().parents[1] / "raw_data/public_methylomes"
REGIONS = ROOT / "sorted_regions.bed"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def http():
    session = requests.Session()
    retry = Retry(total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def fetch_profile(row):
    study, accession = row["study"], row["accession"]
    folder = ROOT / study
    folder.mkdir(parents=True, exist_ok=True)
    name = accession + ".CpG.bed.gz"
    output = folder / name
    receipt = folder / (accession + ".json")
    regions_hash = sha(REGIONS)
    if output.exists() and receipt.exists():
        old = json.loads(receipt.read_text())
        if (old["url"], old["regions_sha256"], old["sha256"]) == (
            row["calls_url"],
            regions_hash,
            sha(output),
        ):
            return
    with tempfile.TemporaryDirectory(dir=folder) as tmp, http() as session:
        tmp = Path(tmp)
        stage = tmp / name
        counts = Counter()
        # GEO wraps the BGZF tabix index in one additional layer of gzip.
        response = session.get(row["index_url"], timeout=(15, 90))
        response.raise_for_status()
        offsets = linear_offsets(gzip.decompress(response.content))
        with REGIONS.open() as bed, stage.open("wb") as raw, gzip.GzipFile(
            filename="", fileobj=raw, mode="wb", mtime=0
        ) as sink:
            for chrom, start, end in csv.reader(bed, delimiter="\t"):
                for tag, line in interval_rows(
                    session, row["calls_url"], offsets, chrom, int(start), int(end)
                ):
                    mark, context, *_ = tag.split(b",")
                    counts[mark.decode()] += 1
                    if context == b"CG":
                        sink.write(line)
        if not counts:
            raise ValueError("No rows returned for " + accession)
        # Iterating to the end also checks the gzip trailer and CRC.
        with gzip.open(stage, "rb") as stream:
            rows = sum(1 for _ in stream)
        if not rows:
            raise ValueError("Empty methylation profile " + accession)
        record = {
            "study": study,
            "accession": accession,
            "url": row["calls_url"],
            "index_url": row["index_url"],
            "source_sample": row["source_sample"],
            "population": row["population"],
            "stored_rows": rows,
            "regions_sha256": regions_hash,
            "source_modification_rows": dict(counts),
            "bytes": stage.stat().st_size,
            "sha256": sha(stage),
        }
        metadata = tmp / "receipt.json"
        metadata.write_text(json.dumps(record, indent=2) + "\n")
        stage.replace(output)
        metadata.replace(receipt)
        print(f"{accession}  {rows:,} records", flush=True)


def main():
    with (ROOT / "accessions.tsv").open() as stream:
        rows = [r for r in csv.DictReader(stream, delimiter="\t") if r["study"] == "GSE339321"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch_profile, rows))


if __name__ == "__main__":
    main()
