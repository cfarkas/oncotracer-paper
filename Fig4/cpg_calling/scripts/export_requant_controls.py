#!/usr/bin/env python3
"""Expand f5c group calls with common alignment/base QC, preserving group likelihoods.

A group LLR is never converted to a calibrated single-CpG probability. Genomic
coordinates within one group carry the same group decision and are dependent.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pysam

BASE=Path(__file__).resolve().parents[1]


def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(8388608),b''):h.update(block)
 return h.hexdigest()


def run(sid,arm,folder,bam_path,reference,sequence_model):
 raw=folder/'requant'/(arm+'.read_groups.tsv')
 if not raw.exists():raise FileNotFoundError(raw)
 dest=folder/arm;dest.mkdir(exist_ok=True)
 receipt=dest/'export.json';fp=dict(source=sha(raw),bam=sha(bam_path),reference=sha(reference),script=sha(__file__),sequence_model=sequence_model,LLR_threshold=2.5,mapq=20,baseq=20,excluded_flags=3844)
 if receipt.exists():
  old=json.loads(receipt.read_text())
  if old['fingerprint']==fp and all(sha(f['path'])==f['sha256'] for f in old['outputs']):print(sid,arm,'verified export',flush=True);return
  raise RuntimeError('Changed export '+str(dest))
 reads={}
 with pysam.AlignmentFile(bam_path) as bam:
  for read in bam:
   if read.is_secondary or read.is_supplementary:continue
   mapping={r:q for q,r in read.get_aligned_pairs(matches_only=True)}
   reads[read.query_name]=(read,mapping,read.get_forward_sequence())
 groups=pd.read_csv(raw,sep='\t');rows=[]
 with pysam.FastaFile(str(reference)) as ref:
  for idx,g in enumerate(groups.itertuples(index=False)):
   seq=ref.fetch(g.chromosome,g.start,g.end+2).upper()
   positions=[g.start+i for i in range(len(seq)-1) if seq[i:i+2]=='CG']
   if len(positions)!=g.num_motifs:raise ValueError('f5c group/reference CpG count mismatch')
   if g.read_name not in reads:raise ValueError('Unmatched f5c read')
   read,mapping,forward=reads[g.read_name]
   if read.reference_name != g.chromosome:raise ValueError('Read/group contig mismatch')
   for cpg in positions:
    rpos=cpg+int(read.is_reverse);q=mapping.get(rpos)
    pos=len(forward)-1-q if q is not None and read.is_reverse else q
    qual=read.query_qualities[q] if q is not None and read.query_qualities is not None else -1
    readcg=pos is not None and forward[pos:pos+2].upper()=='CG'
    good=(read.flag&3844)==0 and read.mapping_quality>=20 and qual>=20 and readcg
    rows.append(dict(sample=sid,method='f5c native' if arm=='native_f5c' else 'f5c ReQuant',read_id=g.read_name,parent_read_id=g.read_name,contig=g.chromosome,position_0based=rpos,canonical_cpg_start_0based=cpg,strand='-' if read.is_reverse else '+',group_id=idx,group_uid=f'{g.read_name}:{g.chromosome}:{g.start}:{g.end}',sequence_model=sequence_model,group_start=g.start,group_end=g.end,group_CpGs=g.num_motifs,group_LLR=g.log_lik_ratio,mapq=read.mapping_quality,baseq=int(qual),read_CG=readcg,passes_core_qc=good,high_confidence=abs(g.log_lik_ratio)>=2.5,methylated_at_0_5=g.log_lik_ratio>0))
 frame=pd.DataFrame(rows)
 if not len(frame):
  frame=pd.DataFrame(columns=['sample','method','read_id','parent_read_id','contig','position_0based','canonical_cpg_start_0based','strand','group_id','group_uid','sequence_model','group_start','group_end','group_CpGs','group_LLR','mapq','baseq','read_CG','passes_core_qc','high_confidence','methylated_at_0_5'])
 if frame.duplicated(['read_id','contig','canonical_cpg_start_0based']).any():raise ValueError('Duplicated CpG/read')
 frame.to_csv(dest/'per_read_calls.tsv.gz',sep='\t',index=False,compression='gzip')
 good=frame[frame.passes_core_qc.astype(bool)].copy();good['hc_methyl']=good.high_confidence.astype(bool)&good.methylated_at_0_5.astype(bool)
 sites=good.groupby(['sample','method','contig','canonical_cpg_start_0based'],observed=True).agg(n_read_calls=('read_id','size'),n_high_confidence_calls=('high_confidence','sum'),n_methylated_high_confidence=('hc_methyl','sum')).reset_index().rename(columns={'canonical_cpg_start_0based':'cpg_start_0based'})
 sites['methylation_fraction_high_confidence']=sites.n_methylated_high_confidence/sites.n_high_confidence_calls.replace(0,np.nan)
 sites.to_csv(dest/'cpg_sites.tsv.gz',sep='\t',index=False,compression='gzip')
 counts=dict(read_groups=len(groups),expanded_read_CpG_calls=len(frame),qualified_read_CpG_calls=len(good),confident_read_CpG_calls=int(good.high_confidence.sum()),distinct_qualified_CpGs=len(sites),distinct_confident_CpGs=int((sites.n_high_confidence_calls>0).sum()))
 outputs=[dict(path=str(p.resolve()),sha256=sha(p)) for p in [dest/'per_read_calls.tsv.gz',dest/'cpg_sites.tsv.gz']]
 receipt.write_text(json.dumps(dict(fingerprint=fp,counts=counts,outputs=outputs,interpretation='Expanded group likelihoods are dependent; |LLR|>=2.5 is not a calibrated posterior threshold',scope='Public independent methylation-control selected reads',input_sequence_model=sequence_model,source_bam=str(bam_path.resolve()),reference=str(reference.resolve())),indent=2)+'\n')
 print(sid,arm,counts,flush=True)


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--sample',required=True)
 p.add_argument('--folder',required=True,type=Path,help='Control folder containing requant raw group outputs')
 p.add_argument('--bam',required=True,type=Path)
 p.add_argument('--reference',required=True,type=Path)
 p.add_argument('--sequence-model',default='dna_r10.4.1_e8.2_400bps_sup@v5.2.0')
 args=p.parse_args()
 for arm in ['native_f5c','requant_replaced']:run(args.sample,arm,args.folder,args.bam,args.reference,args.sequence_model)

if __name__=='__main__':main()
