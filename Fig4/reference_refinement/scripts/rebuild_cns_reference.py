"""Map measured common Tian/Lee CpGs to MEnet regions; no model fitting."""
from pathlib import Path
import collections
import csv
import gzip
import importlib.util
import json
import sys
import numpy as np
import pysam
from pyliftover import LiftOver

BASE=Path(__file__).resolve().parents[1]
OUT=BASE/'cache/cns_reference_rebuild'
ROOT=BASE.parent
PAPER=ROOT.parent
sys.path.insert(0,str(ROOT/'scripts'))
from common import read_tsv,write_tsv,write_json,stamp,REFERENCE
spec=importlib.util.spec_from_file_location('original_brain_coordinates',ROOT/'scripts/01_prepare.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
CLASSES=['Astro','Micro','Endo','Oligo','OPC','Inh','Exc']


def main():
 OUT.mkdir(parents=True,exist_ok=True)
 features=read_tsv(PAPER/'Supp3/inputs/menet_regions.tsv')
 feature_index={(r['chrom'],int(r['start'])//1000):i for i,r in enumerate(features)}
 lo=LiftOver(str(ROOT/'inputs/references/hg19ToHg38.over.chain.gz'))
 back=LiftOver(str(ROOT/'inputs/references/hg38ToHg19.over.chain.gz'))
 sums=np.zeros((2,len(features),7));sites=np.zeros(len(features),np.int32)
 coords=[];feature_ids=[];seen=set();audit=collections.Counter()
 with pysam.FastaFile(str(REFERENCE)) as ref,gzip.open(BASE/'raw_data/common_atlas_CpGs.hg19.tsv.gz','rt') as f:
  chroms={c:i for i,c in enumerate(ref.references)}
  for row in csv.DictReader(f,delimiter='\t'):
   chrom,pos=row['source_CpG'].split(':');chrom='chr'+chrom.removeprefix('chr')
   if chrom not in ['chr'+str(i) for i in range(1,23)]:audit['non_autosomal']+=1;continue
   mapped,reason=module.brain_coordinate(lo,back,ref,chrom,int(pos));audit[reason]+=1
   if mapped is None:continue
   c,start,end=mapped;fi=feature_index.get((c,start//1000))
   if fi is None:audit['outside_MEnet_features']+=1;continue
   code=(chroms[c]<<32)|start
   if code in seen:raise ValueError('Duplicated lifted CpG')
   seen.add(code);coords.append(code);feature_ids.append(fi);sites[fi]+=1
   for a,name in enumerate(['Tian','Lee']):sums[a,fi]+=[float(row[name+'_'+ct]) for ct in CLASSES]
   audit['CpGs_in_MEnet_regions']+=1
 B=np.divide(sums,sites[None,:,None],out=np.full(sums.shape,np.nan),where=sites[None,:,None]>0)
 np.savez_compressed(OUT/'atlas_regional_means.npz',B=B,measured_reference_CpGs_per_region=sites,classes=np.array(CLASSES),atlases=np.array(['Tian','Lee']))
 coordinates=np.array(coords,np.uint64);np.savez_compressed(OUT/'common_CpG_coordinates.npz',coordinates=coordinates,feature_index=np.array(feature_ids,np.int32))
 expected=np.load(BASE/'inputs/cns_atlas_regional_means.npz')
 if not np.array_equal(B,expected['B'],equal_nan=True):raise ValueError('Rebuilt CNS reference differs from preserved input')
 write_json(OUT/'validation.json',dict(status='passed',coordinate_counts=dict(audit),numerical_reference_unchanged=True,clinical_truth=False,model_fits=0))
 print('Shared Tian/Lee reference coordinates and regional means reproduced exactly',flush=True)



if __name__=='__main__':main()
