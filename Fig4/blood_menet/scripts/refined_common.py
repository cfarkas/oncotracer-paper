"""Shared, versioned inputs for the sparse blood/marrow refinement experiment."""
import csv, datetime, hashlib, json, sqlite3
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
PAPER=ROOT.parent
BASE=ROOT/"blood_menet/refined_20261121"
PREVIOUS=ROOT/"blood_menet/expanded_20261121"
REFERENCE=PAPER/"oncotracer_outputs/Illumina_Fresh/reference/references/samurai_hg38/genome.fa"
CHROMS=["chr"+str(i) for i in range(1,23)]
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(path):
 h=hashlib.sha256()
 with Path(path).open("rb") as f:
  for block in iter(lambda:f.read(8*1024**2),b""):h.update(block)
 return h.hexdigest()
def stamp(path,full=True):
 path=Path(path).resolve();s=path.stat();r=dict(path=str(path),bytes=s.st_size)
 if full:r["sha256"]=sha(path)
 else:r["mtime_ns"]=s.st_mtime_ns
 return r
def verify(item):
 p=Path(item["path"])
 if p.stat().st_size!=item["bytes"] or ("sha256" in item and sha(p)!=item["sha256"]):
  raise ValueError("Changed input: "+str(p))
def write_json(path,data):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+".tmp")
 tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n");tmp.replace(p)
def read_tsv(path):
 with Path(path).open() as f:return list(csv.DictReader(f,delimiter="\t"))
def write_tsv(path,rows,fields=None):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+".tmp")
 with tmp.open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]),delimiter="\t");w.writeheader();w.writerows(rows)
 tmp.replace(p)
def load_npz(path):
 with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def catalog():
 c=sqlite3.connect(f"file:{ROOT/'blood_menet/collection.sqlite'}?mode=ro",uri=True)
 c.row_factory=sqlite3.Row;return c
def characteristics(record):
 out={}
 for item in record.get("characteristics_ch1",[]):
  k,sep,v=item.partition(":")
  if sep:out[k.strip().lower()]=v.strip()
 return out
def status(stage,**kwargs):write_json(BASE/"status.json",dict(updated_at=now(),stage=stage,**kwargs))
def structure():
 lengths={}
 for line in Path(str(REFERENCE)+".fai").read_text().splitlines():
  c,n,*_=line.split("\t")
  if c in CHROMS:lengths[c]=int(n)
 offsets={};total=0
 for c in CHROMS:offsets[c]=total;total+=(lengths[c]+999)//1000
 return lengths,offsets,total

FINE_PARENT={
 "Basophil":"Granulocyte","Eosinophil":"Granulocyte","Neutrophil":"Granulocyte",
 "Erythroid progenitor":"Erythroid progenitor","Megakaryocyte":"Megakaryocyte",
 "HSC/MPP":"Progenitor","Lymphoid progenitor":"Progenitor","Myeloid progenitor":"Progenitor",
 "Memory B cell":"B cell","Naive B cell":"B cell",
 "Memory CD4 T cell":"CD4 T cell","Naive CD4 T cell":"CD4 T cell","Regulatory T cell":"CD4 T cell",
 "Memory CD8 T cell":"CD8 T cell","Naive CD8 T cell":"CD8 T cell",
 "Monocyte":"Monocyte","NK cell":"NK cell"}
