#!/usr/bin/env python3
"""Measure autosomal read-base depth; prefer exactly linked Illumina libraries."""
import argparse, concurrent.futures, datetime as dt, hashlib, json, math, os, time
from pathlib import Path
import pysam
from paper_data import PAPER, DATA, PROV, HG38, read_table, table, write_json, sha, stamp, root_for

POLICY={
 'schema':1, 'reference':'GRCh38 chr1-22, complete chromosome lengths including zero-depth positions',
 'min_mapq':20, 'excluded_flags':3844,
 'excluded_flags_description':'unmapped, secondary, QC-failed, duplicate, supplementary',
 'counted_cigar_operations':['M','=','X'], 'base_quality_filter':'none',
 'paired_overlap_policy':'Both primary mates contribute their aligned bases; overlaps are not collapsed',
 'depth_definition':'sum of retained aligned read bases divided by the total autosomal reference length',
}

def select_library(row):
 links=[x for x in row['linked_illumina_libraries'].split(';') if x]
 if len(set(links))!=len(links) or len(links)>1:
  raise ValueError('Multiple linked Illumina libraries require an explicit choice: '+row['library_id'])
 if links:
  if links[0].partition(':')[0] not in ('FFPE','Illumina_fresh'):
   raise ValueError('Invalid Illumina library link')
  return links[0]
 if row['collection']!='ONT':raise ValueError('Figure rows must belong to the ONT cohort')
 return row['library_id']

def bam_for(source,key):
 col,sep,sample=key.partition(':')
 if not sep or not sample or '/' in sample:raise ValueError('Invalid library ID')
 root=root_for(source,col)
 return root/('01_samurai_ont/bam/'+sample+'.sorted.bam' if col=='ONT' else '01_samurai_illumina/markduplicates/'+sample+'_markdup.bam')

def identity(path):
 p=Path(path).resolve();s=p.stat()
 return {'path':str(p),'bytes':s.st_size,'mtime_ns':s.st_mtime_ns,'ctime_ns':s.st_ctime_ns,'device':s.st_dev,'inode':s.st_ino}

def depth_label(value):
 value=float(value)
 if not math.isfinite(value) or value<0:raise ValueError('Invalid depth')
 return '<0.01×' if 0<value<.005 else f'{value:.2f}×'

def measure_bam(path, lengths=None, threads=1, progress=None):
 """CIGAR-based integral of depth, without allocating a genome-sized array."""
 lengths=lengths or {str(c):length for c,length in enumerate(HG38,1)}
 stats={c:{'chrom':'chr'+c,'reference_bp':n,'aligned_bases':0,'retained_reads':0} for c,n in lengths.items()}
 processed=0;last=time.monotonic()
 with pysam.AlignmentFile(str(path),'rb',threads=threads) as bam:
  tids={};seen=set()
  for tid,(name,n) in enumerate(zip(bam.references,bam.lengths)):
   c=name.removeprefix('chr')
   if c not in lengths:continue
   if c in seen or n!=lengths[c]:raise ValueError('BAM reference disagrees with requested assembly: '+name)
   seen.add(c);tids[tid]=c
  if seen!=set(lengths):raise ValueError('Missing required autosomes in BAM header')
  for r in bam.fetch(until_eof=True):
   processed+=1
   if not (r.flag & POLICY['excluded_flags']) and r.mapping_quality>=POLICY['min_mapq'] and r.reference_id in tids:
    c=tids[r.reference_id]
    if r.reference_start<0 or r.reference_end is None or r.reference_end>lengths[c]:
     raise ValueError('Alignment outside chromosome bounds')
    bases=sum(n for op,n in (r.cigartuples or []) if op in (0,7,8))
    stats[c]['aligned_bases']+=bases;stats[c]['retained_reads']+=1
   if progress and processed%1000000==0 and time.monotonic()-last>=30:
    progress(processed);last=time.monotonic()
 aligned=sum(x['aligned_bases'] for x in stats.values());denominator=sum(lengths.values())
 return {'processed_alignment_records':processed,'retained_reads':sum(x['retained_reads'] for x in stats.values()),
  'aligned_bases':aligned,'autosomal_reference_bp':denominator,'mean_depth_x':aligned/denominator,
  'chromosomes':list(stats.values())}

def cached_measure(task):
 key,path,source,helper_sha,threads=task
 before=identity(path)
 payload={'bam_identity':before,'policy':POLICY,'helper_sha256':helper_sha,'pysam_version':pysam.__version__}
 fingerprint=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
 cache=PAPER/'analyses/Fig1/coverage'/source/fingerprint/'depth.json'
 if cache.exists():
  result=json.loads(cache.read_text())
  if result.get('fingerprint')!=fingerprint or result['bam_identity']!=before:
   raise ValueError('Coverage cache identity mismatch')
  print('Verified depth cache:',key,depth_label(result['mean_depth_x']),flush=True)
 else:
  print('Measuring aligned-base depth:',key,flush=True)
  result=measure_bam(path,threads=threads,progress=lambda n:print(f'  {key}: {n:,} alignment records scanned',flush=True))
  if identity(path)!=before:raise ValueError('BAM changed during coverage scan: '+key)
  result.update(payload,library_id=key,source_mode=source,fingerprint=fingerprint,completed_utc=dt.datetime.now(dt.timezone.utc).isoformat())
  write_json(cache,result)
  print('Measured:',key,depth_label(result['mean_depth_x']),f"({result['aligned_bases']:,} aligned bases)",flush=True)
 return key,result,cache

def prepare(source,workers=4):
 meta=read_table(DATA/'library_metadata.tsv')
 if {r['source_mode'] for r in meta}!={source}:raise ValueError('Run metadata with the same source first')
 selected={select_library(r) for r in meta};helper_sha=sha(Path(__file__))
 tasks=[(key,bam_for(source,key),source,helper_sha,1) for key in sorted(selected)]
 results={};receipts={}
 with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
  for future in concurrent.futures.as_completed([pool.submit(cached_measure,t) for t in tasks]):
   key,result,cache=future.result();results[key]=result;receipts[key]=cache
 rows=[]
 for r in meta:
  key=select_library(r);v=results[key]
  rows.append({'library_id':r['library_id'],'sample':r['sample'],'selected_library_id':key,
   'sequencing_technology':'ONT' if key.startswith('ONT:') else 'Illumina',
   'mean_depth_x':v['mean_depth_x'],'coverage_label':depth_label(v['mean_depth_x']),
   'aligned_bases':v['aligned_bases'],'autosomal_reference_bp':v['autosomal_reference_bp'],
   'retained_reads':v['retained_reads'],'bam':v['bam_identity']['path'],'depth_receipt':str(receipts[key]),
   'source_mode':source})
 table(DATA/'selected_coverage.tsv',rows)
 write_json(PROV/'coverage.json',{'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'policy':POLICY,
  'selection':'Exact registry-linked Illumina library preferred; ONT otherwise. No pooling of technologies.',
  'source_mode':source,'input_identity_method':'Resolved BAM path, inode, size, nanosecond mtime and ctime checked before and after scanning; helper and policy fingerprint; full BAM hashes are not claimed.',
  'script':stamp(Path(__file__)),'inputs':[stamp(receipts[key]) for key in sorted(receipts)],
  'output':stamp(DATA/'selected_coverage.tsv'),'selected_illumina':sum(r['sequencing_technology']=='Illumina' for r in rows),'selected_ont':sum(r['sequencing_technology']=='ONT' for r in rows)})
 print('Prepared measured fold coverage for',len(rows),'figure rows.',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',choices=['current','benchmark'],default='current');p.add_argument('--workers',type=int,default=4);a=p.parse_args()
 if not 1<=a.workers<=8:p.error('--workers must be 1-8')
 prepare(a.source,a.workers)
