"""Collect licensed journal articles through Europe PMC and the NLM public article dataset."""

import csv
import hashlib
import json
import re
import time
import threading
import urllib.parse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
import pymupdf as pdf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "pdf"
S3 = "https://pmc-oa-opendata.s3.amazonaws.com/"
API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
QUERIES = {
    "nanopore_cancer": "(nanopore AND (methylation OR methylome OR epigenetic) AND (tumor OR tumour OR cancer OR leukemia OR leukaemia OR glioma))",
    "shallow_genomes": '(("low-pass" OR "low pass" OR "shallow whole genome" OR "low coverage whole genome") AND ("copy number" OR "copy-number") AND (tumor OR tumour OR cancer OR leukemia OR glioma))',
    "deconvolution": '(("cell type" OR "cell composition" OR "cell-type" OR "cell fractions") AND ("DNA methylation" OR methylomes) AND (deconvolution OR deconvolve OR "reference atlas"))',
    "neural_tumors": '((glioma OR ependymoma OR "brain tumor" OR "brain tumour" OR "central nervous system tumors") AND ("DNA methylation classifier" OR "methylation profiling" OR "methylation classification" OR "methylation-based classification"))',
    "leukemia": '((leukemia OR leukaemia) AND ("methylation profiling" OR "DNA methylation" OR hydroxymethylation) AND (lineage OR subtype OR subtypes OR classification OR blasts))',
    "regulatory_methylation": '(("CTCF" OR "transcription factor binding sites" OR "transcription factor binding") AND ("DNA methylation" OR hydroxymethylation) AND (cancer OR leukemia OR glioma OR nanopore OR methylomes))',
    "long_reads": '(nanopore AND ("copy number" OR "copy-number" OR methylome OR "5-hydroxymethylcytosine") AND (human OR tumour OR tumor OR clinical OR brain OR leukemia))',
}
TARGET = 120
local = threading.local()


def get(url, **kwargs):
    if not hasattr(local, "sess"):
        local.sess = requests.Session()
        local.sess.headers.update({"User-Agent": "OncoTracer-paper-literature/1.0 (research corpus)"})
    for delay in [1, 3, 6]:
        try:
            r = local.sess.get(url, timeout=(12, 55), **kwargs)
            if r.status_code in [403, 404]:
                raise ValueError(str(r.status_code))
            r.raise_for_status()
            return r
        except requests.RequestException:
            if delay == 6:
                raise
            time.sleep(delay)


def rank(d):
    t = d["title"].lower()
    score = sum(
        w
        for w, s in [
            (16, "nanopore"),
            (10, "methyl"),
            (7, "deconvol"),
            (6, "genome"),
            (6, "copy number"),
            (6, "copy-number"),
            (6, "leuk"),
            (4, "cancer"),
            (4, "epigen"),
            (5, "tumor"),
            (5, "glioma"),
            (5, "ependymoma"),
            (5, "tumour"),
            (4, "cell type"),
            (4, "long-read"),
            (4, "ctcf"),
            (4, "classifier"),
        ]
        if s in t
    )
    j = d.get("journalInfo", {}).get("journal", {}).get("medlineAbbreviation", "")
    if j in (
        "Genome Biol",
        "Genome Res",
        "Nat Commun",
        "Nat Biotechnol",
        "Nat Genet",
        "Nucleic Acids Res",
        "Bioinformatics",
        "Genome Med",
        "Clin Epigenetics",
        "Nat Methods",
        "Sci Adv",
        "Nat Cancer",
        "Blood",
        "Leukemia",
        "Neuro Oncol",
    ):
        score += 10
    return score + int(d["pubYear"]) - 2018


def discover(item):
    theme, expr = item
    query = (
        "TITLE_ABS:"
        + expr
        + ' AND OPEN_ACCESS:y AND HAS_PDF:y AND SRC:MED AND LANG:eng AND FIRST_PDATE:[2018-01-01 TO 2026-12-14] AND (LICENSE:"cc by" OR LICENSE:"cc0") NOT (PUB_TYPE:"Review" OR PUB_TYPE:"Editorial" OR PUB_TYPE:"Published Erratum" OR PUB_TYPE:"Retracted Publication")'
    )
    data = get(API, params={"query": query, "format": "json", "resultType": "core", "pageSize": 200}).json()
    rows = []
    for d in data["resultList"]["result"]:
        if (
            not d.get("pmcid")
            or not d.get("doi")
            or d.get("license") not in ("cc by", "cc0")
            or not d.get("title")
        ):
            continue
        s = d["title"].lower()
        if re.search(
            r"\b(correction|erratum|systematic review|retraction|protocol|plant|wheat|dog|dogs|trout|chicken|maize|rice|bacteria|case report|perspective|review|cell-free|cell free|prenatal|liquid biops\w+|circulating|plasma|rna modification|viral|microbiome|forensic|rna sequencing|proceedings|reply|overview)\b|cfDNA|sars-cov",
            s,
            re.I,
        ):
            continue
        if rank(d) < 10:
            continue
        rows.append(
            dict(
                topic=theme,
                pmcid=d["pmcid"],
                doi=d["doi"].lower(),
                year=d["pubYear"],
                title=d["title"],
                authors=d.get("authorString", ""),
                journal=d["journalInfo"]["journal"]["title"],
                rank=rank(d),
            )
        )
    print(theme, data.get("hitCount"), len(rows), flush=True)
    return sorted(rows, key=lambda v: -v["rank"])


def save_one(row):
    try:
        key = row["pmcid"] + ".1/" + row["pmcid"] + ".1"
        meta = get(S3 + key + ".json").json()
        if (
            meta["is_retracted"]
            or not meta["is_pmc_openaccess"]
            or meta["license_code"] not in ("CC BY", "CC0", "CC BY 4.0")
            or not meta.get("pdf_url")
            or meta.get("doi", "").lower() != row["doi"]
        ):
            raise ValueError("article license or ID")
        remote = urllib.parse.urlparse(meta["pdf_url"])
        url = S3 + remote.path.lstrip("/")
        fp = OUT / (row["pmcid"] + ".pdf")
        raw = fp.read_bytes() if fp.exists() else get(url).content
        if hashlib.md5(raw).hexdigest() != urllib.parse.parse_qs(remote.query)["md5"][
            0
        ] or not raw.startswith(b"%PDF-"):
            raise ValueError("wrong PDF checksum")
        # Parse outside the worker threads below.
        fp.write_bytes(raw)
        return dict(
            **row,
            license=meta["license_code"],
            pdf_url=url,
            metadata=S3 + key + ".json",
            file="pdf/" + fp.name,
            sha256=hashlib.sha256(raw).hexdigest(),
            bytes=len(raw),
        )
    except Exception as exc:
        print("Skip", row["pmcid"], str(exc)[:90], flush=True)


def collect():
    cache = ROOT / "logs/search.json"
    if not cache.exists():
        with ThreadPoolExecutor(3) as pool:
            pools = list(pool.map(discover, QUERIES.items()))
        cache.write_text(json.dumps(dict(zip(QUERIES, pools)), ensure_ascii=False))
    pools = {key: deque(v) for key, v in json.loads(cache.read_text()).items()}
    seen = set()
    pending = []
    while any(pools.values()):
        for theme, pool in pools.items():
            for _ in range(2 if theme == "nanopore_cancer" else 1):
                while pool:
                    v = pool.popleft()
                    ids = [v["doi"], v["pmcid"], re.sub("[^a-z0-9]", "", v["title"].lower())]
                    if any(k in seen for k in ids):
                        continue
                    seen.update(ids)
                    pending.append(v)
                    break
    return pending


def main():
    OUT.mkdir(exist_ok=True)
    pending = deque(collect())
    print("Candidates", len(pending), flush=True)
    rows = []
    counts = Counter()
    hashes = set()
    with ThreadPoolExecutor(5) as pool:
        while len(rows) < TARGET and pending:
            batch = [pending.popleft() for i in range(min(len(pending), 15, TARGET - len(rows)))]
            for r in pool.map(save_one, batch):
                if r is None:
                    continue
                path = ROOT / r["file"]
                try:
                    with pdf.open(path) as doc:
                        r["pages"] = len(doc)
                        if (
                            r["pages"] < 4
                            or r["sha256"] in hashes
                            or sum(len(page.get_text()) for page in doc) < 6500
                        ):
                            raise ValueError("empty, short or duplicate")
                except Exception:
                    path.unlink(missing_ok=True)
                    continue
                hashes.add(r["sha256"])
                counts[r["topic"]] += 1
                rows.append(r)
            print("Verified", len(rows), dict(counts), flush=True)
            if rows:
                with (ROOT / "catalog.csv").open("w") as f:
                    w = csv.DictWriter(f, fieldnames=rows[0].keys())
                    w.writeheader()
                    w.writerows(rows)
    assert len(rows) >= 100


if __name__ == "__main__":
    main()
