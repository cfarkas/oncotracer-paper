#!/usr/bin/env python3
"""Matched-read CpG yield, threshold sensitivity and agreement (not patient accuracy)."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[1]
ARMS=['standard','dorado_sup','native_f5c','requant_replaced','rockfish']
LABELS=dict(zip(ARMS,['Original Dorado','Dorado SUP CpG','f5c native','f5c ReQuant','Rockfish']))
PATIENT={'LocalStudy64b2f616913a1491':'LocalStudy2b1655ada856ede9','LocalStudyedcb7f25ddedac4a':'LocalStudy2b1655ada856ede9'}
KEY=['read_id','contig','canonical_cpg_start_0based']


def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()


def callpath(sid,arm):
 return BASE/'raw_data/rockfish/pilot'/sid/'rockfish_per_read_calls.tsv.gz' if arm=='rockfish' else BASE/'pilot'/sid/arm/'per_read_calls.tsv.gz'


def ready(sid,arm):
 path=callpath(sid,arm)
 receipt=path.parent/('rockfish_run_provenance.json' if arm=='rockfish' else 'export.json')
 if not path.exists() or not receipt.exists():return False
 record=json.loads(receipt.read_text())
 return record.get('status')=='complete' if arm=='rockfish' else 'outputs' in record


def overlap_count(site_set,table):
 kept=0;features=set()
 for chrom in ['chr20','chr21']:
  part=table[table.chrom==chrom].sort_values('start');starts=part.start.to_numpy();ends=part.end.to_numpy();ids=part.index.to_numpy()
  if not len(starts):continue
  pos=np.array(sorted(p for c,p in site_set if c==chrom),dtype=np.int64)
  if not len(pos):continue
  j=np.searchsorted(starts,pos,side='right')-1;good=j>=0
  good[good]&=pos[good]+2<=ends[j[good]]
  kept+=int(good.sum());features.update(ids[j[good]].tolist())
 return kept,len(features)


def boolean(s):
 if s.dtype==bool:return s
 return s.astype(str).str.lower().isin(['true','1'])


def load(sid,arm):
 f=pd.read_csv(callpath(sid,arm),sep='\t')
 for k in ['passes_core_qc','high_confidence','methylated_at_0_5']:f[k]=boolean(f[k])
 off=int((~f.contig.isin(['chr20','chr21'])).sum())
 f=f[f.passes_core_qc&f.contig.isin(['chr20','chr21'])].copy()
 if f.duplicated(KEY).any():raise ValueError('Duplicate read/site '+sid+' '+arm)
 return f,off


def sites(f):
 return set(zip(f.contig,f.canonical_cpg_start_0based.astype(int)))


def exact_p(v):
 v=np.asarray(v);n=len(v)
 if not n:return None
 if np.all(v==0):return 1.
 extreme=0;obs=abs(v.mean())
 for start in range(0,2**n,4096):
  bits=np.arange(start,min(start+4096,2**n),dtype=np.uint32)[:,None]
  signs=1-2*((bits>>np.arange(n))&1).astype(float)
  extreme+=int((abs(signs@v/n)>=obs-1e-12).sum())
 return extreme/(2**n)


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--allow-partial',action='store_true');p.add_argument('--include-v4r1',action='store_true');args=p.parse_args()
 if args.include_v4r1:
  ARMS.append('dorado_v4r1');LABELS['dorado_v4r1']='Dorado v4r1'
 manifest=pd.read_csv(BASE/'source_data/pilot_manifest.tsv',sep='\t');channel=pd.read_csv(BASE.parent/'modifications/source_data/channel_inventory.tsv',sep='\t').set_index('sample')
 counts=[];curves=[];agreement=[];missing=[];inputs=[]
 menet=pd.read_csv(BASE.parents[1]/'Supp3/inputs/menet_regions.tsv',sep='\t')
 lineage={d:pd.read_csv(BASE.parent/'inputs'/f'{a}.tsv',sep='\t') for d,a in [('blood','blood6'),('CNS','brain_tian')]}
 for path in [BASE.parents[1]/'Supp3/inputs/menet_regions.tsv',BASE.parent/'inputs/blood6.tsv',BASE.parent/'inputs/brain_tian.tsv']:inputs.append(dict(path=str(path.resolve()),sha256=sha(path)))
 for rec in manifest.to_dict('records'):
  sid=rec['sample'];available=[a for a in ARMS if ready(sid,a)]
  missing.extend(dict(sample=sid,arm=a) for a in ARMS if a not in available)
  if 'standard' not in available:continue
  original,_=load(sid,'standard');orig=original[original.high_confidence];origsites=sites(orig)
  for arm in available:
   f,off=load(sid,arm);conf=f[f.high_confidence];ss=sites(conf);all_sites=sites(f)
   menet_cpgs,menet_features=overlap_count(ss,menet);lineage_cpgs,lineage_features=overlap_count(ss,lineage[rec['domain']])
   key=dict(sample=sid,patient=PATIENT.get(sid,sid),domain=rec['domain'],method=LABELS[arm],arm=arm,matched_reads=rec['matched_signal_reads'],eligible_for_inference=rec['matched_signal_reads']>=100,original_model='HAC all-context' if 'hac@' in channel.loc[sid,'model_descriptions'] else 'SUP CpG')
   counts.append(dict(**key,menet_marker_CpGs=menet_cpgs,menet_observed_regions=menet_features,nanomix_marker_CpGs=lineage_cpgs,nanomix_observed_markers=lineage_features,qualified_read_calls=len(f),confident_read_calls=len(conf),qualified_CpGs=len(all_sites),confident_CpGs=len(ss),shared_original_CpGs=len(ss&origsites),gained_CpGs=len(ss-origsites),lost_CpGs=len(origsites-ss),net_CpGs=len(ss)-len(origsites),relative_site_change_percent=100*(len(ss)/len(origsites)-1) if origsites else np.nan,off_domain_raw_calls=off,probability_target='5mC+5hmC' if arm in ['standard','dorado_sup','dorado_v4r1'] else '5mC model, no separate5hmC',operating_point='abs(groupLLR)>=2.5' if 'f5c' in arm or arm=='requant_replaced' else 'max(p,1-p)>=0.8'))
   llr=arm in ['native_f5c','requant_replaced'];thresholds=[0,1,2,2.5,3,5] if llr else [.5,.7,.8,.9,.95,.99]
   value=abs(f.group_LLR) if llr else f.confidence
   for cutoff in thresholds:
    retained=f[value>=cutoff];curves.append(dict(**key,threshold_scale='group LLR' if llr else 'model confidence',threshold=cutoff,read_calls=len(retained),distinct_CpGs=len(sites(retained)),retained_read_fraction=len(retained)/len(f) if len(f) else np.nan))
   pair=orig[KEY+['methylated_at_0_5','prob_5hmC']].merge(conf[KEY+['methylated_at_0_5']],on=KEY,suffixes=('_original','_candidate'),validate='one_to_one')
   if arm!='standard':
    same=(pair.methylated_at_0_5_original==pair.methylated_at_0_5_candidate)
    lowh=pair.prob_5hmC<.1
    agreement.append(dict(**key,shared_confident_read_CpG_calls=len(pair),agreement_with_original=float(same.mean()) if len(pair) else np.nan,shared_low_5hmC_calls=int(lowh.sum()),agreement_at_original_5hmC_below_0_1=float(same[lowh].mean()) if lowh.any() else np.nan,interpretation='Agreement with originalDorado is not independent accuracy'))
   inputs.append(dict(path=str(callpath(sid,arm).resolve()),sha256=sha(callpath(sid,arm))))
 if missing and not args.allow_partial:raise RuntimeError('Incomplete pilot outputs: '+str(missing))
 prefix=('extended_' if args.include_v4r1 else '')+('partial_' if missing else '')
 frames={'caller_site_yield':counts,'caller_threshold_sensitivity':curves,'caller_agreement':agreement}
 stats=[];cf=pd.DataFrame(counts)
 for scope in ['all','blood','CNS','HAC all-context','SUP CpG']:
  for arm in ARMS[1:]:
   f=cf[(cf.arm==arm)&cf.eligible_for_inference]
   if scope in ['blood','CNS']:f=f[f.domain==scope]
   elif scope!='all':f=f[f.original_model==scope]
   if not len(f):continue
   v=f.groupby('patient').relative_site_change_percent.mean().dropna().to_numpy()
   rng=np.random.default_rng(20261117);boots=v[rng.integers(len(v),size=(10000,len(v)))].mean(axis=1);lo,hi=np.quantile(boots,[.025,.975])
   stats.append(dict(domain=scope,lower95_conditional=float(lo),upper95_conditional=float(hi),arm=arm,method=LABELS[arm],patient_groups=len(v),libraries=len(f),mean_relative_site_change_percent=float(v.mean()),median_relative_site_change_percent=float(np.median(v)),p_two_sided_exact_signflip=exact_p(v),multiplicity='unadjusted descriptive comparison',endpoint='relative distinct CpG yield at method-specific operating points',repeated_library_policy='LocalStudye21c2d1ff3872391/011.2 averaged withinpatient',clinical_accuracy_test=False))
 frames['caller_site_yield_statistics']=stats
 for name,rows in frames.items():pd.DataFrame(rows).to_csv(BASE/'source_data'/(prefix+name+'.tsv'),sep='\t',index=False)
 report=dict(status='partial' if missing else 'complete',missing=missing,script_sha256=sha(__file__),inputs=inputs,operating_points_calibrated_equally=False,independent_patient_methylation_truth=False,scope='Up to2000 originalMAPQ20 primary reads perlibrary selected onchr20/chr21; no whole-library recovery claim',common_QC=dict(MAPQ=20,baseQ=20,excluded_flags=3844,reference_CpG=True,forward_read_CG=True),implicit_canonical_calls_preserved=True)
 (BASE/'source_data'/(prefix+'caller_comparison.json')).write_text(json.dumps(report,indent=2)+'\n')
 print(cf[['sample','method','confident_CpGs','net_CpGs','relative_site_change_percent']].to_string(index=False),flush=True)

if __name__=='__main__':main()
