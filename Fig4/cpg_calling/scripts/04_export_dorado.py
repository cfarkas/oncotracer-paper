#!/usr/bin/env python3
"""Export explicit and implicitly canonical CpG calls without conflating missing MM entries.

Uses modkit's SAM-spec-aware decoder. Canonical calls implied by MM '.' remain
marked inferred; they are not claimed as newly recovered by rebasecalling.
"""
import argparse
import collections
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import pandas as pd
import numpy as np
import pysam

BASE=Path(__file__).resolve().parents[1]
REF=BASE.parents[1]/'oncotracer_outputs/Illumina_Fresh/reference/references/samurai_hg38/genome.fa'


def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()


def export(sample,arm):
 folder=BASE/'pilot'/sample; bam=folder/('standard.bam' if arm=='standard' else 'dorado_moves.bam')
 if not bam.exists():return
 dest=folder/arm;dest.mkdir(exist_ok=True)
 # Only chr20/21 are in the matched pilot; scan that exact reference slice.
 motif_ref=BASE/'inputs/pilot_chr20_chr21.fa'
 if not motif_ref.exists():raise FileNotFoundError('Prepare pilot reference first')
 selected=dest/'chr20_chr21.bam'
 with pysam.AlignmentFile(bam) as reader, pysam.AlignmentFile(selected,'wb',header=reader.header) as writer:
  for r in reader:
   if not r.is_unmapped and r.reference_name in {'chr20','chr21'}:writer.write(r)
 receipt=dest/'export.json'; fp=dict(bam=str(bam),bam_sha256=sha(bam),script_sha256=sha(__file__),mapq=20,baseq=20,confidence=.8,excluded_flags=3844,reference=str(REF))
 if receipt.exists():
  old=json.loads(receipt.read_text())
  if old['fingerprint']==fp and all(sha(x['path'])==x['sha256'] for x in old['outputs']):print(sample,arm,'verified export cache',flush=True);return
  raise RuntimeError('Changed completed export '+str(dest))
 decoded=dest/'modkit_extract.tsv'
 cmd=['modkit','extract','full',str(selected),str(decoded),'--cpg','--reference',str(motif_ref),'--mapped-only','--threads','4','--force','--suppress-progress','--ignore-index']
 with (dest/'modkit_extract.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
 frame=pd.read_csv(decoded,sep='\t');frame=frame[(frame.canonical_base=='C') & (frame.modified_primary_base=='C') & frame.mod_code.isin(['m','h'])].copy()
 columns=['read_id','forward_read_position','ref_position','chrom','ref_mod_strand','base_qual','flag']
 prob=frame.pivot(index=columns,columns='mod_code',values='mod_qual').reset_index()
 inferred=frame.groupby(columns,observed=True)['inferred'].any().reset_index(name='contains_implicit_canonical')
 prob=prob.merge(inferred,on=columns,validate='one_to_one')
 # Both original models have m+h channels. Missing channel values are an error,
 # not zeros (zeros would wrongly convert unknown evidence to canonical).
 if not {'m','h'}<=set(prob) or prob[['m','h']].isna().any().any():raise ValueError('Incomplete m/h probability pair')
 meta={}
 with pysam.AlignmentFile(bam) as reader:
  for r in reader:
   if r.is_secondary or r.is_supplementary:continue
   if r.query_name in meta:raise ValueError('Duplicate primary read')
   seq=r.get_forward_sequence() or ''
   meta[r.query_name]=(r.mapping_quality,r.flag,seq)
 prob['mapq']=[meta[r][0] for r in prob.read_id]
 prob['read_CG']=[meta[r][2][int(p):int(p)+2].upper()=='CG' for r,p in zip(prob.read_id,prob.forward_read_position)]
 prob['cpg_start_0based']=prob.ref_position-(prob.ref_mod_strand=='-').astype(int)
 prob['reference_CG']=False
 with pysam.FastaFile(str(REF)) as ref:
  prob['reference_CG']=[p>=0 and ref.fetch(c,int(p),int(p)+2).upper()=='CG' for c,p in zip(prob.chrom,prob.cpg_start_0based)]
 prob['prob_5mC']=prob.m;prob['prob_5hmC']=prob.h
 prob['prob_methylated']=(prob.m+prob.h).clip(0,1)
 prob['prob_unmodified']=1-prob.prob_methylated
 prob['confidence']=np.maximum(prob.prob_methylated,prob.prob_unmodified)
 prob['passes_core_qc']=((prob.flag.astype(int)&3844)==0)&(prob.mapq>=20)&(prob.base_qual>=20)&prob.read_CG&prob.reference_CG
 prob['high_confidence']=prob.confidence>=.8
 prob['methylated_at_0_5']=prob.prob_methylated>=.5
 prob['sample']=sample;prob['method']='Original Dorado' if arm=='standard' else 'Dorado SUP CpG'
 prob['parent_read_id']=prob.read_id
 prob=prob.rename(columns={'chrom':'contig','cpg_start_0based':'canonical_cpg_start_0based','ref_mod_strand':'strand','ref_position':'position_0based','forward_read_position':'read_position_0based','base_qual':'baseq'})
 prob.to_csv(dest/'per_read_calls.tsv.gz',sep='\t',index=False,compression='gzip')
 good=prob[prob.passes_core_qc].copy();good['hc_methyl']=good.high_confidence & good.methylated_at_0_5
 sites=good.groupby(['sample','method','contig','canonical_cpg_start_0based'],observed=True).agg(n_read_calls=('read_id','size'),n_high_confidence_calls=('high_confidence','sum'),n_methylated_high_confidence=('hc_methyl','sum'),mean_probability=('prob_methylated','mean'),mean_5hmC_probability=('prob_5hmC','mean'),n_implicit_canonical=('contains_implicit_canonical','sum')).reset_index().rename(columns={'canonical_cpg_start_0based':'cpg_start_0based'})
 sites['methylation_fraction_high_confidence']=sites.n_methylated_high_confidence/sites.n_high_confidence_calls.replace(0,np.nan)
 sites.to_csv(dest/'cpg_sites.tsv.gz',sep='\t',index=False,compression='gzip')
 counts=dict(decoded_read_CpG_calls=len(prob),qualified_read_CpG_calls=len(good),confident_read_CpG_calls=int(good.high_confidence.sum()),distinct_qualified_CpGs=len(sites),distinct_confident_CpGs=int((sites.n_high_confidence_calls>0).sum()),implicit_canonical_qualified=int(good.contains_implicit_canonical.sum()),mean_5hmC_probability=float(good.prob_5hmC.mean()) if len(good) else None)
 outputs=[dict(path=str(p.resolve()),sha256=sha(p)) for p in [dest/'per_read_calls.tsv.gz',dest/'cpg_sites.tsv.gz']]
 receipt.write_text(json.dumps(dict(fingerprint=fp,command=cmd,counts=counts,outputs=outputs,implicit_policy='MM dot interpreted as canonical by modkit; inferred calls flagged, not considered unobserved',probability_target='5mC + 5hmC, with separate channels preserved',scope='Matched-read pilot'),indent=2)+'\n')
 print(sample,arm,counts,flush=True)


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--samples',nargs='+',required=True);p.add_argument('--arms',nargs='+',choices=['standard','dorado_sup'],default=['standard','dorado_sup']);args=p.parse_args()
 for sid in args.samples:
  for arm in args.arms:export(sid,arm)

if __name__=='__main__':main()
