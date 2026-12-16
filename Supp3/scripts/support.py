"""Shared I/O and count-to-feature conversion for the MEnet comparison."""
from pathlib import Path
import csv,hashlib,json,datetime,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
PAPER=ROOT.parent
FIG4=PAPER/'Fig4'
REFERENCE=PAPER/'oncotracer_outputs/Illumina_Fresh/reference/references/samurai_hg38/genome.fa'
POLICY=json.loads((ROOT/'inputs/comparison_policy.json').read_text())
def read_tsv(p):
 with Path(p).open(newline='') as f:return list(csv.DictReader(f,delimiter='\t'))
def write_tsv(p,rows,fields=None):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def stamp(p,full=True):
 p=Path(p).resolve();s=p.stat();r=dict(path=str(p),bytes=s.st_size,mtime_ns=s.st_mtime_ns)
 if full:r['sha256']=sha(p)
 return r
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write_json(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def load_json(p):return json.loads(Path(p).read_text())
def flags(p):
 return sum(int(v)<<i for i,v in enumerate(v for t in [.7,.8,.9] for v in [p>=t or p<=1-t,p>=t]))
def cpg_counts(z,threshold=80,weights=None):
 shift={70:0,80:2,90:4}[threshold];n=((z['flags']>>shift)&1).astype(float);m=((z['flags']>>(shift+1))&1).astype(float)
 if weights is not None:n*=weights[z['read_idx']];m*=weights[z['read_idx']]
 size=len(z['cpg_feature'])
 return np.bincount(z['cpg_idx'],weights=m,minlength=size),np.bincount(z['cpg_idx'],weights=n,minlength=size)
def feature_vector(z,n_features,threshold=80,weights=None,weighted=False):
 m,n=cpg_counts(z,threshold,weights);idx=z['cpg_feature'];keep=(idx>=0)&(n>0)
 covered=np.bincount(idx[keep],minlength=n_features)
 sums=np.bincount(idx[keep],weights=m[keep] if weighted else m[keep]/n[keep],minlength=n_features)
 den=np.bincount(idx[keep],weights=n[keep],minlength=n_features) if weighted else covered
 x=np.full(n_features,np.nan);good=den>0;x[good]=sums[good]/den[good]
 return x,dict(covered_regions=int(good.sum()),covered_CpGs=int(keep.sum()),confident_CpG_calls=int(n[keep].sum()))
def informative_reads(z,threshold=80,model='menet'):
 shift={70:0,80:2,90:4}[threshold];idx=z['cpg_feature'] if model=='menet' else z['cpg_pan39']
 good=(((z['flags']>>shift)&1)>0)&(idx[z['cpg_idx']]>=0)
 return np.unique(z['read_idx'][good])
