"""Audit available modification chemistry without calling unmeasured bases zero.

This is a deterministic, genome-distributed audit, not a whole-genome frequency
estimate. It records MM/ML evidence and read-group model descriptions. No
additional modifications are inferred from an existing BAM or from sequence.
"""
import argparse,collections,concurrent.futures,re
import numpy as np
import pysam
from benchmark_common import *
OUT=ROOT/'modifications'
def one(job):
 s,limit=job;dest=OUT/'cache'/(s['sample']+'.json');inputs=dict(script=stamp(__file__),bam=stamp(s['bam'],False),reads_per_autosomal_window=limit,windows_at=[.1,.5,.9],window_bp=100000)
 if dest.exists():
  old=load_json(dest)
  if old['fingerprint']==digest(inputs):return old
 b=pysam.AlignmentFile(s['bam'],'rb');header=b.header.to_dict();models=[]
 for r in header.get('RG',[]):
  ds=r.get('DS','');models+=re.findall(r'(?:basecall_model|modbase_models|modified_bases_models)=[^ ]+',ds)
 for r in header.get('PG',[]):models += re.findall(r'\S*(?:5mCG_5hmCG|5mC_5hmC|6mA)[^\s]*',r.get('CL',''))
 counts=collections.Counter();tags=collections.Counter();n=0;seen=set();decode_errors=0
 for c,length in zip(b.references,b.lengths):
  if c not in ['chr'+str(k) for k in range(1,23)]:continue
  for f in [.1,.5,.9]:
   start=int(length*f);got=0
   for r in b.fetch(c,start,min(length,start+100000)):
    if r.is_unmapped or r.is_secondary or r.is_supplementary or r.is_duplicate or r.is_qcfail or r.mapping_quality<20 or r.query_name in seen:continue
    seen.add(r.query_name);n+=1;got+=1
    if r.has_tag('MM'):
     tags.update(t.split(',')[0] for t in r.get_tag('MM').split(';') if t)
     seq=r.get_forward_sequence();mods=r.modified_bases_forward
     if mods is None:decode_errors+=1
     else:
      for (base,strand,code),calls in mods.items():
       for pos,qual in calls:
        if qual<0:continue
        if strand!=0:context='opposite_strand_unresolved'
        elif base=='C':
         trip=seq[pos:pos+3].upper()
         context='CG' if len(trip)>=2 and trip[:2]=='CG' else 'CHG' if len(trip)==3 and trip[0]=='C' and trip[1] in 'ACT' and trip[2]=='G' else 'CHH' if len(trip)==3 and trip[0]=='C' and trip[1] in 'ACT' and trip[2] in 'ACT' else 'sequence_end_or_ambiguous'
        else:context='A_all_context' if base=='A' else base
        counts[str(base),str(code),context,'listed']+=1
        if (qual+.5)/256>=.8:counts[str(base),str(code),context,'probability_ge_0.8']+=1
    if got>=limit:break
 b.close();r=dict(sample=s['sample'],domain=s['domain'],fingerprint=digest(inputs),inputs=inputs,qualifying_reads=n,decode_errors=decode_errors,MM_groups=dict(tags),model_descriptions=sorted(set(models)),channels=[dict(base=k[0],code=k[1],sequence_context=k[2],measure=k[3],calls=v) for k,v in sorted(counts.items())]);write_json(dest,r);return r

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--reads-per-window',type=int,default=30);ap.add_argument('--workers',type=int,default=4);args=ap.parse_args();samples=read_tsv(ROOT/'source_data/library_inventory.tsv')
 with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:results=list(pool.map(one,[(s,args.reads_per_window) for s in samples]))
 rows=[];inventory=[]
 for r in results:
  rows += [dict(sample=r['sample'],domain=r['domain'],**c) for c in r['channels']]
  codes={c['code'] for c in r['channels']};noncg=sum(c['calls'] for c in r['channels'] if c['base']=='C' and c['sequence_context'] in ['CHG','CHH'] and c['measure']=='listed');cg=sum(c['calls'] for c in r['channels'] if c['base']=='C' and c['sequence_context']=='CG' and c['measure']=='listed')
  inventory.append(dict(sample=r['sample'],domain=r['domain'],audited_reads=r['qualifying_reads'],decode_errors=r['decode_errors'],has_5mC='m' in codes,has_5hmC='h' in codes,has_6mA='a' in codes,listed_CG_calls=cg,listed_nonCG_calls=noncg,MM_groups=';'.join(r['MM_groups']),model_descriptions=';'.join(r['model_descriptions']),scope='Deterministic window audit; listed calls are not a genome-wide methylation fraction',absent_channel_interpretation='not observed in audit; inspect caller model before interpreting absence'))
 write_tsv(OUT/'source_data/channel_inventory.tsv',inventory);write_tsv(OUT/'source_data/audited_calls.tsv',rows);write_json(OUT/'provenance/audit.json',dict(completed_at=now(),script=stamp(__file__),scope=__doc__,receipts=[stamp(OUT/'cache'/(s['sample']+'.json')) for s in samples],outputs=[stamp(OUT/'source_data'/f) for f in ['channel_inventory.tsv','audited_calls.tsv']]))
 for r in inventory:print(r['sample'],'5mC',r['has_5mC'],'5hmC',r['has_5hmC'],'6mA',r['has_6mA'],'nonCG listed',r['listed_nonCG_calls'],flush=True)
if __name__=='__main__':main()
