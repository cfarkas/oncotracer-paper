import csv,gzip,hashlib,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PAPER=ROOT.parent
COLORS={'Follicular / small B-cell':'#658621','Hodgkin':'#a45e9f','Large B-cell':'#138b99','Mantle cell':'#e27b43'}
ORDER=list(COLORS)

def read(p,delimiter='\t',encoding='utf-8-sig'):
    with Path(p).open(encoding=encoding,newline='') as f:return list(csv.DictReader(f,delimiter=delimiter))
def write(path,rows,fields=None):
    p=ROOT/path;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
def dump(path,obj):
    p=ROOT/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def key(r):return r['chrom'].removeprefix('chr'),int(r['pos']),r['ref'],r['alt']
def variant_id(k):return f'chr{k[0]}:{k[1]}:{k[2]}>{k[3]}'
def rows_gz(p):
    with gzip.open(p,'rt',newline='') as f:yield from csv.DictReader(f,delimiter='\t')
def genes(text):
    return {re.sub(r':\d+$','',x) for x in re.split(r'[|;,]',text) if x and x not in ('.','NONE','intergenic')}
def number(x):
    try:
        v=float(x)
        return v if v==v and abs(v)!=float('inf') else None
    except (ValueError,TypeError):return None

def family(diagnosis):
    d=diagnosis.lower()
    if 'follicular' in d:return 'Follicular / small B-cell'
    if 'mantle' in d:return 'Mantle cell'
    if 'hodgkin' in d and 'non-hodgkin' not in d:return 'Hodgkin'
    if 'dlbcl' in d or ('large' in d and 'b-cell' in d):return 'Large B-cell'
    raise ValueError('Unrecognized reported diagnosis: '+diagnosis)

def short_diagnosis(d):
    x=d.lower()
    if 'follicular' in x:return 'Follicular, grade 2' if 'grade 2' in x else 'Follicular / small B-cell'
    if 'mantle' in x:return 'Mantle cell lymphoma'
    if 'hodgkin' in x and 'non-hodgkin' not in x:
        return 'HL, lymphocyte-rich' if 'lymphocyte-rich' in x else 'cHL, nodular sclerosis' if 'nodular sclerosis' in x else 'HL, subtype unspecified'
    if 'mediastinal' in x:return 'Mediastinal / high-grade B-cell'
    if 'probable' in x:return 'Probable DLBCL, GCB'
    if 'non-germinal' in x:return 'DLBCL, non-GCB'
    if 'germinal' in x:return 'High-grade / DLBCL, GCB' if 'high-grade' in x else 'DLBCL, GCB'
    if 'high-grade' in x:return 'High-grade large B-cell'
    return 'DLBCL'
