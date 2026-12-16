#!/usr/bin/env python3
"""Validate matched-input provenance and independently decode representative MM/ML calls."""
import hashlib
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
import pysam
BASE=Path(__file__).resolve().parents[1]
REF=BASE.parents[1]/'oncotracer_outputs/Illumina_Fresh/reference/references/samurai_hg38/genome.fa'


def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()


def independent_decode(sid):
 folder=BASE/'pilot'/sid;rows=[]
 with pysam.AlignmentFile(folder/'standard.bam') as bam,pysam.FastaFile(str(REF)) as ref:
  for r in bam:
   if r.flag&3844 or r.mapping_quality<20:continue
   mm=r.get_tag('MM') if r.has_tag('MM') else ''
   groups={}
   for block in mm.split(';'):
    head=block.split(',')[0]
    mat=re.fullmatch(r'C\+([a-z]+)([.?]?)',head)
    if mat:
     for mod in mat[1]:groups[mod]=mat[2] or '.'
   if not {'m','h'}<=set(groups):continue
   mb=r.modified_bases_forward or {};probs={m:dict(mb.get(('C',0,m),[])) for m in ['m','h']}
   forward=r.get_forward_sequence();mapping=r.get_reference_positions(full_length=True)
   for pos in range(len(forward)-1):
    if forward[pos:pos+2].upper()!='CG':continue
    q=len(forward)-1-pos if r.is_reverse else pos
    if r.query_qualities[q]<20:continue
    rp=mapping[q]
    if rp is None:continue
    cpg=rp-int(r.is_reverse)
    if cpg<0 or ref.fetch(r.reference_name,cpg,cpg+2).upper()!='CG':continue
    ps=[]
    for m in ['m','h']:
     value=probs[m].get(pos)
     if value is not None:ps.append((value+.5)/256 if value>=0 else np.nan)
     else:ps.append(0. if groups[m]=='.' else np.nan)
    if not np.isfinite(ps).all():continue
    rows.append((r.query_name,r.reference_name,cpg,*ps))
 keys=['read_id','contig','canonical_cpg_start_0based']
 expected=pd.DataFrame(rows,columns=keys+['expected_m','expected_h'])
 observed=pd.read_csv(folder/'standard/per_read_calls.tsv.gz',sep='\t');observed=observed[observed.passes_core_qc]
 joined=expected.merge(observed,on=keys,how='outer',indicator=True,validate='one_to_one')
 if not (joined['_merge']=='both').all():raise AssertionError((sid,'independent call-coordinate mismatch',joined['_merge'].value_counts().to_dict()))
 dm=float(abs(joined.expected_m-joined.prob_5mC).max());dh=float(abs(joined.expected_h-joined.prob_5hmC).max())
 if max(dm,dh)>1e-6:raise AssertionError('Independent probability decoding mismatch')
 return dict(sample=sid,compared_read_CpG_calls=len(joined),maximum_5mC_difference=dm,maximum_5hmC_difference=dh,implicit_canonical_calls=int(observed.contains_implicit_canonical.sum()))


def main():
 checks=[]
 def check(name,val):
  checks.append(dict(check=name,passed=bool(val)))
  if not val:raise AssertionError(name)
 report=json.loads((BASE/'source_data/caller_comparison.json').read_text())
 check('All nineteen matched pilots complete',report['status']=='complete' and not report['missing'])
 for f in report['inputs']:check('Source checksum '+f['path'],sha(f['path'])==f['sha256'])
 yields=pd.read_csv(BASE/'source_data/caller_site_yield.tsv',sep='\t')
 check('Exactly five caller arms for nineteen libraries',len(yields)==95 and (yields.groupby('sample').size()==5).all())
 check('Unique sites cannot exceed measured read calls',(yields.confident_CpGs<=yields.confident_read_calls).all())
 check('Confident sites are observed sites',(yields.confident_CpGs<=yields.qualified_CpGs).all())
 check('Gain and loss reconcile with net site count',np.array_equal(yields.gained_CpGs-yields.lost_CpGs,yields.net_CpGs))
 check('Native original has no invented gain or loss',(yields[yields.arm=='standard'][['gained_CpGs','lost_CpGs','net_CpGs']]==0).all().all())
 check('Marker CpGs are subsets of measured sites',(yields.menet_marker_CpGs<=yields.confident_CpGs).all() and (yields.nanomix_marker_CpGs<=yields.confident_CpGs).all())
 for sid,g in yields.groupby('sample'):
  a=g.set_index('arm');check(sid+' native/ReQuant identical preconfidence CpG scope',a.loc['native_f5c','qualified_CpGs']==a.loc['requant_replaced','qualified_CpGs'] and a.loc['native_f5c','qualified_read_calls']==a.loc['requant_replaced','qualified_read_calls'])
 stats=pd.read_csv(BASE/'source_data/caller_site_yield_statistics.tsv',sep='\t')
 check('Very sparse pilot not used for inferential comparisons',not yields[yields['sample']=='LocalStudy82fd026e552a04d5'].eligible_for_inference.any())
 check('Duplicate LocalStudye2299b7353a8ef39 libraries grouped',int(stats[(stats.domain=='HAC all-context')&(stats.arm=='dorado_sup')].iloc[0].patient_groups)==6)
 check('Finite descriptive p values in unit interval',stats.p_two_sided_exact_signflip.between(0,1).all())
 decoding=[independent_decode(s) for s in ['LocalLocal2a9e7f04d339fba9','LocalStudy83a15a5ff7b6633c']]
 check('Implicit MM-dot canonical calls tested',decoding[1]['implicit_canonical_calls']>0)
 for s in yields['sample'].unique():
  p=BASE/'raw_data/rockfish/pilot'/s/'rockfish_run_provenance.json';r=json.loads(p.read_text())
  check(s+' Rockfish successful and no unexplained native exceptions',r['status']=='complete' and r['upstream_feature_error_messages']==0)
 replay=pd.read_csv(BASE/'source_data/classifier_native_replay_all.tsv',sep='\t')
 check('All19 whole-library classifier results freshly reproduced',len(replay)==19 and (replay.status=='reproduced').all())
 result=dict(status='passed',checks=checks,independent_MM_ML_decoding=decoding,script_sha256=sha(__file__),caller_comparison_sha256=sha(BASE/'source_data/caller_comparison.json'),clinical_accuracy_validated=False,scope='Coordinate/count/provenance and native-classifier reproducibility; independent controls evaluated separately')
 (BASE/'source_data/caller_validation.json').write_text(json.dumps(result,indent=2)+'\n')
 print('PASS:',len(checks),'caller checks; independent MM/ML decoding',decoding,flush=True)

if __name__=='__main__':main()
