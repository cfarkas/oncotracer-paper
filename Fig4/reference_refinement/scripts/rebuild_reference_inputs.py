"""Rebuild published blood-reference inputs from pinned CpG count files.

Public downloads stay under Figure4 raw_data. The rebuild writes a separate
cache and checks the preserved numerical input rather than overwriting it.
The main workflow gathers all source references with 01_gather_all_methylome_data.sh.
"""
from pathlib import Path
import argparse, collections, shutil, subprocess, sys
import numpy as np
import pandas as pd
import pysam
BASE=Path(__file__).resolve().parents[1]
FIG4=BASE.parent
PAPER=FIG4.parent
OUT=BASE/'cache/reference_rebuild'
sys.path.insert(0,str(FIG4/'scripts'))
from common import read_tsv, write_tsv, write_json, load_json, stamp, sha, now, REFERENCE
CLASSES=['Bcell','CD4','CD8','NK','Mono','Neut']

def download_assets(offline):
 rows=[]
 for a in load_json(OUT/'download_manifest.json')['artifacts']:
  dest=PAPER/a['path']
  if not dest.exists():
   if offline:raise FileNotFoundError('Missing offline public asset: '+str(dest))
   dest.parent.mkdir(parents=True,exist_ok=True);part=dest.with_suffix(dest.suffix+'.reference.part')
   subprocess.run(['curl','--fail','--location','--retry','3','--connect-timeout','45','--max-time','1800','--output',str(part),a['url']],check=True)
   if part.stat().st_size!=a['expected_bytes'] or sha(part)!=a['sha256']:raise ValueError('Downloaded asset differs from frozen identity: '+a['id'])
   part.replace(dest)
  if dest.stat().st_size!=a['expected_bytes'] or sha(dest)!=a['sha256']:raise ValueError('Public asset changed: '+a['id'])
  rows.append(dict(id=a['id'],path=str(dest),sha256=a['sha256'],bytes=a['expected_bytes'],url=a['url'],status='verified'))
 write_tsv(OUT/'public_asset_validation.tsv',rows)

def prepare_references(features):
 profiles=load_json(OUT/'download_manifest.json')['reference_profiles'];B=np.full((3,len(features),6),np.nan,np.float32);N=np.zeros_like(B);sources=[];rows=[]
 with pysam.FastaFile(str(REFERENCE)) as fa:
  offsets={};offset=0
  for c in range(1,23):
   offsets['chr'+str(c)]=offset;offset+=(fa.get_reference_length('chr'+str(c))+999)//1000
  ix=np.array([offsets[r['chrom']]+int(r['start'])//1000 for r in features])
  index={(r['chrom'],int(r['start'])//1000):i for i,r in enumerate(features)}
  for r in profiles:
   raw=FIG4/'raw_data/single_cell_methylomes'/r['path'];cache=FIG4/'refinement/cache/genome_bins'/(r['id']+'.npz');receipt=cache.with_suffix('.json');qc={};mode='direct_raw_CpG_aggregation'
   if cache.exists() and receipt.exists():
    old=load_json(receipt)
    if old['inputs']['raw']['sha256']!=sha(raw) or old['output']['sha256']!=sha(cache):raise ValueError('Changed upstream reference cache '+r['id'])
    if old['inputs']['bin_bp']!=1000 or old['inputs']['coordinate']!='hg38 one-based forward-C to zero-based; dyad within bin':raise ValueError('Incompatible binning cache')
    z=np.load(cache);m=z['M'][ix];n=z['N'][ix];mode='verified_raw_derived_genome_bin_cache';qc=old['qc'];sources.append(stamp(receipt))
   else:
    m=np.zeros(len(features),np.int64);n=m.copy();qc=collections.Counter();seq={}
    for f in pd.read_csv(raw,sep='\t',header=None,names=['chrom','pos','m','n'],dtype={'chrom':str,'pos':'int64','m':'int64','n':'int64'},chunksize=500000):
     if ((f.m<0)|(f.n<f.m)).any():raise ValueError('Invalid reference counts')
     for c,g in f.groupby('chrom',sort=False):
      if c not in offsets:continue
      if c not in seq:seq[c]=np.frombuffer(fa.fetch(c).upper().encode(),dtype=np.uint8)
      pos=g.pos.to_numpy()-1;safe=np.clip(pos,0,len(seq[c])-2);valid=(pos>=0)&(pos+1<len(seq[c]))&(seq[c][safe]==67)&(seq[c][safe+1]==71)&(pos%1000<999)
      fi=np.array([index.get((c,int(p)//1000),-1) for p in pos],int);valid&=fi>=0
      np.add.at(m,fi[valid],g.m.to_numpy()[valid]);np.add.at(n,fi[valid],g.n.to_numpy()[valid]);qc['accepted_CpG_rows']+=int(valid.sum())
   d=int(r['donor'])-1;j=CLASSES.index(r['cell_type']);B[d,:,j]=np.divide(m,n,out=np.full(len(n),np.nan),where=n>=2);N[d,:,j]=n
   rows.append(dict(profile=r['id'],cell_type=r['cell_type'],study_local_donor=r['donor'],cell_number=1000,reference_regions=int((n>=2).sum()),source_file=str(raw),preparation=mode))
   sources.append(stamp(raw));print('Reference prepared',r['id'],mode,flush=True)
 np.savez_compressed(OUT/'reference_profiles.npz',B=B,N=N,classes=np.array(CLASSES));write_tsv(OUT/'reference_profiles.tsv',rows)
 return sources

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline',action='store_true')
    parser.add_argument('--verify-assets-only',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    shutil.copy2(BASE/'raw_data/download_manifest.json',OUT/'download_manifest.json')
    download_assets(args.offline)
    if args.verify_assets_only:return
    features=read_tsv(PAPER/'Supp3/inputs/menet_regions.tsv')
    sources=prepare_references(features)
    rebuilt=np.load(OUT/'reference_profiles.npz')
    expected=np.load(BASE/'inputs/blood_reference_profiles.npz')
    for key in ['B','N','classes']:
        a,b=rebuilt[key],expected[key]
        if a.dtype.kind in 'fc':same=np.array_equal(a,b,equal_nan=True)
        else:same=np.array_equal(a,b)
        if not same:raise ValueError('Rebuilt reference differs: '+key)
    write_json(OUT/'validation.json',dict(status='passed',reference_sources=sources,original_numerical_input_unchanged=True,model_fits=0))
    print('Published blood-reference counts and classes reproduced exactly')


if __name__=='__main__':main()
