"""Freeze public archive listings; retrieve only public, human, cellular datasets."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode
from xml.etree import ElementTree as ET
import subprocess

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "raw_data"
REG = RAW / "registry"
REG.mkdir(exist_ok=True, parents=True)
PRIOR = BASE.parent / "analyses/external_methylomes/registry"
S3 = "https://ont-open-data.s3.amazonaws.com/"
PREFIX = "tumour_methylation_profiling_2026.11/Multiplex_Methylation_Whole_Genome_Sequencing/"


def get(url, target):
    if not target.exists():
        tmp = target.with_suffix(target.suffix + ".tmp")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--connect-timeout",
                "10",
                "--max-time",
                "120",
                "-o",
                tmp,
                url,
            ],
            check=True,
        )
        assert tmp.stat().st_size > 0
        tmp.replace(target)
    return target


def ena(acc):
    fields = "run_accession,sample_accession,study_accession,study_title,instrument_platform,library_strategy,library_source,library_selection,sample_title,experiment_title,base_count,submitted_ftp,submitted_bytes,submitted_md5,fastq_ftp,fastq_bytes,fastq_md5"
    query = urlencode(dict(accession=acc, result="read_run", fields=fields, format="tsv", limit=0))
    return get("https://www.ebi.ac.uk/ena/portal/api/filereport?" + query, REG / (acc + ".tsv"))


def geo(acc):
    return get(
        f"https://ftp.ncbi.nlm.nih.gov/geo/series/{acc[:-3]}nnn/{acc}/suppl/filelist.txt",
        REG / (acc + ".files"),
    )


def s3():
    params = {"list-type": "2", "prefix": PREFIX}
    for n in range(20):
        p = get(S3 + "?" + urlencode(params), REG / f"ont{n}.xml")
        root = ET.parse(p)
        if root.findtext("{*}IsTruncated") == "false":
            return p
        params["continuation-token"] = root.findtext("{*}NextContinuationToken")
    raise ValueError("Incomplete S3 listing")


def fetch(item):
    try:
        f = item[0](*item[1:])
        print(f.name, f.stat().st_size, flush=True)
    except Exception as e:
        print(str(e)[:140], flush=True)


if __name__ == "__main__":
    ids = "PRJNA1146547 PRJNA1524258 PRJNA1426402 PRJEB48142 PRJEB44439 PRJNA862740 PRJNA1175557 PRJNA1176184 PRJEB55802 PRJNA1221973 PRJNA815922 PRJNA1302524 PRJNA317271 PRJNA879930 PRJNA879971 PRJNA882066".split()
    for f in PRIOR.glob("GSE*.soft"):
        for l in f.read_text().splitlines():
            if l.startswith("!Series_relation = BioProject:") and l.split("/")[-1].startswith("PRJ"):
                ids.append(l.split("/")[-1])
    jobs = (
        [(s3,)]
        + [(ena, i) for i in dict.fromkeys(ids)]
        + [(geo, i) for i in ("GSE289246", "GSE213685", "GSE277455", "GSE270257", "GSE339321")]
    )
    for k in "GSE209865 GSE255044 GSE289246 GSE280038 GSE279925 GSE304784 GSE280090".split():
        url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{k[:-3]}nnn/{k}/soft/{k}_family.soft.gz"
        jobs.append((get, url, REG / (k + ".soft.gz")))
    jobs.append(
        (
            get,
            "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11269392/fullTextXML",
            REG / "PMC11269392.xml",
        )
    )
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch, jobs))
