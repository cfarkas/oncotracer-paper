"""Shared policy for independently queued normal blood and human brain references."""
import csv, datetime, hashlib, json, sqlite3, urllib.parse
from pathlib import Path
FIG4 = Path(__file__).resolve().parents[1]
EXPANSION = FIG4 / "reference_expansion_20261123"
OLD_DB = FIG4 / "blood_menet/collection.sqlite"
COMPLETE = {"downloaded", "archived", "reused_existing"}
COLLECTIONS = {
    "brain": (2_000_000_000_000, "brain_methylomes_2TB"),
    "normal_blood": (50_000_000_000, "normal_blood_reference_expansion"),
    "additional": (10_000_000_000, "independent_references_20261124"),
}
BASE = EXPANSION / "brain"
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(8*1024**2),b""): h.update(b)
    return h.hexdigest()
def write_json(path,value):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n"); tmp.replace(p)
def write_tsv(path,rows,fields=None):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]),delimiter="\t",extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
def readonly(path):
    c=sqlite3.connect("file:"+str(Path(path).resolve())+"?mode=ro",uri=True)
    c.row_factory=sqlite3.Row; return c
def text(record,*keys): return " | ".join(v for k in keys for v in record.get(k,[]))
def characteristics(record):
    out={}
    for item in record.get("characteristics_ch1",[]):
        k,sep,v=item.partition(":")
        if sep: out.setdefault(k.strip().lower(),[]).append(v.strip())
    return {k:"; ".join(v) for k,v in out.items()}
def safe_url(url,raw=False):
    url=url.replace("ftp://ftp.ncbi.nlm.nih.gov/","https://ftp.ncbi.nlm.nih.gov/")
    p=urllib.parse.urlparse(url)
    roots={"ftp.ncbi.nlm.nih.gov":"/geo/", "data.nemoarchive.org":"/biccn/",
           "neomorph.salk.edu":"/hba/tables/", "cells.ucsc.edu":"/brain-epigenome/"}
    if p.scheme!="https" or p.username or p.password or p.query or p.fragment:
        raise ValueError("Only credential-free canonical HTTPS URLs are accepted")
    if p.hostname not in roots or not p.path.startswith(roots[p.hostname]):
        raise ValueError("Unexpected reference host/path")
    if ".." in urllib.parse.unquote(p.path).split("/"): raise ValueError("Unsafe URL path")
    return url

def existing_identity(row,archives):
    path=Path(row["destination"]); a=archives.get(row["url"])
    result=dict(source_catalog=str(OLD_DB),source_status=row["status"],
                source_bytes=row["bytes"] or 0,source_sha256=row["sha256"] or "",
                source_path=str(path),archive_path="",archive_member="",archive_sha256="")
    if not result["source_sha256"]: return None
    if path.is_file() and path.stat().st_size==row["bytes"]: return result
    if a and a["state"] in ["verified","restored"]:
        archive=Path(a["archive_path"])
        if archive.is_file() and archive.stat().st_size==a["archive_bytes"]:
            result.update(archive_path=str(archive),archive_member=a["member"],archive_sha256=a["archive_sha256"])
            return result
    return None
