#!/usr/bin/env python3
"""Summarize retrieved collections without mistaking files for donors or training inputs."""
from pathlib import Path
import csv,collections,json,re,sqlite3,datetime
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/"blood_menet"
def main():
 c=sqlite3.connect(BASE/"collection.sqlite");c.row_factory=sqlite3.Row
 files=[dict(r) for r in c.execute("SELECT * FROM files WHERE status IN ('downloaded','archived','reused_existing')")]
 archives={r["url"]:dict(r) for r in c.execute("SELECT * FROM archives")} if c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='archives'").fetchone() else {}
 profiles={}
 p=BASE/"inputs/reference_profiles.tsv"
 if p.exists():
  with p.open() as f:profiles={r["id"]:r for r in csv.DictReader(f,delimiter="\t")}
 rows=[];studies=collections.defaultdict(list)
 for r in files:
  ann=json.loads(r["annotations"]);text=" ".join(str(v) for v in ann.values())+" "+Path(r["destination"]).name
  builds=[]
  if re.search(r"hg19|GRCh37",text,re.I):builds.append("hg19/GRCh37")
  if re.search(r"hg38|GRCh38",text,re.I):builds.append("hg38/GRCh38")
  if re.search(r"hs1|T2T|CHM13",text,re.I):builds.append("T2T/CHM13")
  fields={}
  for x in ann.get("characteristics_ch1",[]):
   k,sep,v=x.partition(":")
   if sep:fields[k.strip().lower()]=v.strip()
  label=next((v for k,v in fields.items() if k in ["cell type","cell_type","phenotype","cell population"]), "")
  donor=next((v for k,v in fields.items() if k in ["donor id","donor","subject id","patient id","individual","participant id"]), "")
  donor_basis="GEO annotation; study-local identity requires review" if donor else "not established"
  if r["sample"] in profiles:donor=profiles[r["sample"]]["donor"];donor_basis="Publisher Table S1; verified for frozen pilot"
  evidence=";".join(builds) or "not established"
  archive=archives.get(r["url"],{}) if r["status"]=="archived" else {}
  row=dict(series=r["accession"],sample=r["sample"],title=r["title"],filename=Path(r["destination"]).name,
   bytes=r["bytes"],download_status=r["status"],assembly_evidence=evidence,
   assembly_ambiguous=len(builds)>1,cell_label_as_reported=label,donor_as_reported=donor,donor_basis=donor_basis,
   collection_scope=ann["collection_scope"],admission_status="requires_explicit_reference_audit",
   independent_cohort_note="PBMC reanalysis of GSE250282; do not count as an independent cohort" if r["accession"]=="GSE303678" else "",
   frozen_pilot_profile=r["sample"] in profiles,sha256=r["sha256"],original_path=r["destination"],
   path=archive.get("archive_path",r["destination"]),storage_format="7z" if archive else "original",
   archive_bytes=archive.get("archive_bytes",""),archive_sha256=archive.get("archive_sha256",""),
   archive_member=archive.get("member",""),url=r["url"])
  rows.append(row);studies[r["accession"]].append(row)
 summary=[]
 for acc,rr in sorted(studies.items()):
  series=c.execute("SELECT title FROM series WHERE accession=?",(acc,)).fetchone()
  summary.append(dict(series=acc,title=series[0] if series else "",completed_files=len(rr),
    sample_accessions=len({r["sample"] for r in rr if r["sample"].startswith("GSM")}),
    series_level_objects=sum(r["sample"].startswith("GSE") for r in rr),bytes=sum(r["bytes"] for r in rr),
    new_bytes=sum(r["bytes"] for r in rr if r["download_status"] in ("downloaded","archived")),
    independent_donors="not inferred from number of files",newly_admitted_to_model=0))
 for name,rr in [("collection_admission_audit.csv",rows),("collection_studies.csv",summary)]:
  with (BASE/name).open("w",newline="",encoding="utf-8-sig") as f:
   w=csv.DictWriter(f,fieldnames=list(rr[0]) if rr else ["no_completed_data"]);w.writeheader();w.writerows(rr)
 data=dict(updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
  contributing_GEO_accessions=len(studies),completed_files=len(rows),
  independent_cohort_count="not established; parent/subseries and reanalyses need review",
  unique_GSM_accessions=len({r["sample"] for r in rows if r["sample"].startswith("GSM")}),
  completed_bytes=sum(r["bytes"] for r in rows),
  newly_downloaded_bytes=sum(r["bytes"] for r in rows if r["download_status"] in ("downloaded","archived")),
  label= "Retrieved objects only; not counts of independent cells, donors, or trained datasets",
  all_new_datasets_require_audit_before_training=True)
 (BASE/"collection_admission_summary.json").write_text(json.dumps(data,indent=2)+"\n")
 print(json.dumps(data,indent=2))
if __name__=="__main__":main()
