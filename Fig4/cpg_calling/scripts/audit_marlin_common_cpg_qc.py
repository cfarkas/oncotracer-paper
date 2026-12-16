#!/usr/bin/env python3
"""Compare existing strict-CpG arrays at regular autosomal MARLIN probe dyads."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import pandas as pd
import pysam
PAPER=Path(__file__).resolve().parents[3];BASE=PAPER/'Fig4/cpg_calling';LABEL='dorado_sup52_cpg_v2'
REF=PAPER/'oncotracer_outputs/Illumina_Fresh/reference/references/samurai_hg38/genome.fa'

def stamp(path):
 path=Path(path).resolve();h=hashlib.sha256()
 with path.open('rb') as handle:
  for data in iter(lambda:handle.read(8388608),b''):h.update(data)
 return dict(path=str(path),bytes=path.stat().st_size,sha256=h.hexdigest())

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sample',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 if not a.out.resolve().is_relative_to((BASE/'classifier_coverage_audit').resolve()):raise ValueError('Output must remain in audit namespace')
 source=BASE/'classifiers'/LABEL/a.sample/'resources/marlin_v1.probes_hg38.bed'
 d=pd.read_csv(source,sep='\t',header=None,names=['chrom','start','end','probe','score','strand']);d.chrom=d.chrom.astype(str)
 grouped=d.groupby('probe',sort=False).agg(chrom=('chrom','first'),chrom_count=('chrom','nunique'),start=('start','min'),end=('end','max'),rows=('start','size'))
 regular=grouped[(grouped.chrom_count==1)&(grouped.rows==2)&(grouped.end-grouped.start==2)&grouped.chrom.isin(['chr'+str(i) for i in range(1,23)])].copy()
 with pysam.FastaFile(str(REF)) as reference:
  motif=pd.Series(False,index=regular.index)
  for chrom,g in regular.groupby('chrom'):
   sequence=reference.fetch(chrom).upper();motif.loc[g.index]=[sequence[x:x+2]=='CG' for x in g.start]
 probes=regular.loc[motif].copy();identities=[stamp(__file__),stamp(source),stamp(REF),stamp(str(REF)+'.fai')];columns={}
 for arm in ['original','candidate']:
  folder=BASE/'full'/LABEL/a.sample/'full_cpg_counts'/arm;receipt=json.loads((folder/'counting.json').read_text());identities.append(stamp(folder/'counting.json'))
  policy=receipt['inputs'];assert policy['mapq']==20 and policy['baseq']==20 and policy['confidence']==.8 and policy['probability_target']=='5mC+5hmC'
  expected={item['path']:item for item in receipt['outputs']};present=pd.Series(False,index=probes.index)
  for chrom,g in probes.groupby('chrom'):
   path=folder/(chrom+'.npz');actual=stamp(path);assert actual==expected[actual['path']];identities.append(actual)
   pos=np.load(path)['position_0based'];ix=np.searchsorted(pos,g.start.to_numpy());good=ix<len(pos)
   found=np.zeros(len(g),dtype=bool);found[good]=pos[ix[good]]==g.start.to_numpy()[good];present.loc[g.index]=found
  columns[arm]=present.to_numpy();probes[arm+'_strict_confident_CpG']=present
 old,new=columns['original'],columns['candidate'];lost=(old&~new).sum();gained=(new&~old).sum()
 result=dict(status='passed',sample=a.sample,model_total_features=len(grouped),regular_autosomal_probe_pairs=len(regular),regular_autosomal_reference_CpG_probes=len(probes),
  original_common_QC_covered_probes=int(old.sum()),candidate_common_QC_covered_probes=int(new.sum()),shared_common_QC_covered_probes=int((old&new).sum()),gained_common_QC_probes=int(gained),lost_common_QC_probes=int(lost),
  common_QC_probe_change_percent=100*(new.sum()/old.sum()-1),
  definition='At least one whole-autosome strict confidence>=0.8 query-and-reference CpG call at the exact contiguous MARLIN CpG dyad; MAPQ/baseQ20 and excluded flags3844. This is an audit endpoint, not a rerun MARLIN feature vector.',
  not_classifier_feature_count=True,no_inference=True,no_raw_calling=True,inputs=identities)
 a.out.mkdir(parents=True,exist_ok=True);table=a.out/(a.sample+'_common_qc_probes.tsv.gz');probes.to_csv(table,sep='\t',compression='gzip');result['output']=stamp(table)
 path=a.out/(a.sample+'_common_qc.json');path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['inputs','output']},indent=2))
if __name__=='__main__':main()
