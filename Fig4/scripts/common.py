"""Shared paths and auditable I/O for Figure 4."""
from pathlib import Path
import csv, hashlib, json, datetime
ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT.parent
REFERENCE = PAPER/'oncotracer_outputs/Illumina_Fresh/reference/references/samurai_hg38/genome.fa'
BLOOD = ['B-cell','T-cell','NK-cell','monocyte','granulocyte','erythrocyte_progenitor']
BRAIN = ['Astro','Micro','Endo','Oligo','OPC','Inh','Exc']
POLICY = dict(mapq=20,baseq=20,exclude_flags=3844,thresholds=[.7,.8,.9],primary_threshold=.8,
    modified_base='5mC + 5hmC',reference_motif='CG',min_reads=100,min_markers=50,min_calls=200,
    bootstrap_replicates=200,downsample_replicates=20,seed=20261111,
    max_interval_width=.30,max_sensitivity_shift=.20,
    primary_error_rate=0.,sensitivity_error_rates=[.02,.05,.10],
    brain_primary='brain_tian',brain_sensitivity='brain_lee',blood_primary='blood6',
    interpretation='Exploratory reference-cell DNA contributions; not tumor purity or blast fraction')
def read_tsv(path):
    with Path(path).open(newline='') as h:return list(csv.DictReader(h,delimiter='\t'))
def write_tsv(path,rows,fields=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=fields or list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def load_json(path):return json.loads(Path(path).read_text())
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def stamp(path,full=True):
    p=Path(path).resolve();s=p.stat();r=dict(path=str(p),bytes=s.st_size,mtime_ns=s.st_mtime_ns)
    if full:r['sha256']=sha(p)
    return r
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def atlas(name):
    import numpy as np
    rows=read_tsv(ROOT/'inputs'/f'{name}.tsv');cts=load_json(ROOT/'inputs/atlas_manifest.json')[name]['cell_types']
    return rows,cts,np.array([[float(r[c]) for c in cts] for r in rows])
def primary(sample):return {'blood':'blood6','CNS':'brain_tian','unresolved':'pan39'}[sample['domain']]
def models_for(sample):return ['brain_tian','brain_lee'] if sample['domain']=='CNS' else ['blood6','pan39'] if sample['domain']=='blood' else ['pan39']
