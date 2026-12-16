"""I/O and paths owned by Supplementary Figure 1."""
import csv,hashlib,json,uuid
from pathlib import Path
SUPP1=Path(__file__).resolve().parents[2]
PAPER=SUPP1.parent
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def write_json(path,data):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp-'+uuid.uuid4().hex);tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(p)

def stamp(path):
 p=Path(path);s=p.stat();return {'path':str(p),'bytes':s.st_size,'mtime_ns':s.st_mtime_ns,'sha256':sha(p)}
def read_table(path,delimiter='\t'):
 with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f,delimiter=delimiter))
def table(path,rows,fields=None):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)

import sys
sys.path.insert(0,str(PAPER/"run_settings/paper_figures"))
from human_genes import symbol
