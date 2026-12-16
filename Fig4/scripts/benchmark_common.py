"""Shared scientific I/O for the multi-reference Figure 4 benchmark."""
from pathlib import Path
import csv,datetime,hashlib,json
ROOT=Path(__file__).resolve().parents[1];PAPER=ROOT.parent;BENCH=ROOT/'benchmark'
REFERENCE=PAPER/'oncotracer_outputs/Illumina_Fresh/reference/references/samurai_hg38/genome.fa'
def read_tsv(path):
 with Path(path).open(newline='') as f:return list(csv.DictReader(f,delimiter='\t'))
def write_tsv(path,rows,fields=None):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]),delimiter='\t',extrasaction='ignore');w.writeheader();w.writerows(rows)
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def stamp(path,full=True):
 p=Path(path).resolve();s=p.stat();r=dict(path=str(p),bytes=s.st_size,mtime_ns=s.st_mtime_ns)
 if full:r['sha256']=sha(p)
 return r
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
def load_json(path):return json.loads(Path(path).read_text())
def write_json(path,obj):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);s=json.dumps(obj,indent=2,allow_nan=False)+'\n'
 if p.exists() and p.read_text()==s:return
 tmp=p.with_name(p.name+'.tmp');tmp.write_text(s);tmp.replace(p)
def write_text_stable(path,text):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 if not p.exists() or p.read_text()!=text:p.write_text(text)
