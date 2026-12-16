#!/usr/bin/env python3
"""Measure all displayed libraries with the unchanged, fingerprinted depth scanner."""
import argparse,concurrent.futures,datetime as dt
from pathlib import Path
import coverage_data as scanner
from paper_data import DATA,PROV,read_table,table,write_json,sha,stamp

def prepare(source,workers=8):
 rows=read_table(DATA/'figure_row_metadata.tsv')
 if {r['source_mode'] for r in rows}!={source}:raise ValueError('Metadata source mismatch')
 selected=sorted({r['selected_library_id'] for r in rows});scanner_sha=sha(Path(scanner.__file__))
 tasks=[(k,scanner.bam_for(source,k),source,scanner_sha,1) for k in selected]
 results={};receipts={}
 with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
  for future in concurrent.futures.as_completed([pool.submit(scanner.cached_measure,t) for t in tasks]):
   key,result,receipt=future.result();results[key]=result;receipts[key]=receipt
 output=[]
 for r in rows:
  key=r['selected_library_id'];v=results[key]
  output.append({'library_id':r['library_id'],'sample':r['sample'],'selected_library_id':key,
   'sequencing_technology':'ONT' if key.startswith('ONT:') else 'Illumina','mean_depth_x':v['mean_depth_x'],
   'coverage_label':scanner.depth_label(v['mean_depth_x']),'aligned_bases':v['aligned_bases'],
   'autosomal_reference_bp':v['autosomal_reference_bp'],'retained_reads':v['retained_reads'],
   'bam':v['bam_identity']['path'],'depth_receipt':str(receipts[key]),'source_mode':source})
 table(DATA/'selected_coverage.tsv',output)
 write_json(PROV/'coverage.json',{'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'policy':scanner.POLICY,'source_mode':source,
  'selection':'Each FFPE and unpaired Illumina library uses its own BAM; exact paired rows use Illumina; remaining ONT rows use ONT. No pooling.',
  'script':stamp(Path(__file__)),'scanner':stamp(Path(scanner.__file__)),
  'input_identity_method':'Resolved BAM path, inode, size, nanosecond mtime and ctime checked before and after scanning; unchanged scanner and policy fingerprint; full BAM hashes are not claimed.',
  'inputs':[stamp(DATA/'figure_row_metadata.tsv')]+[stamp(receipts[k]) for k in selected],
  'output':stamp(DATA/'selected_coverage.tsv'),'selected_illumina':sum(r['sequencing_technology']=='Illumina' for r in output),
  'selected_ont':sum(r['sequencing_technology']=='ONT' for r in output)})
 print('Prepared measured fold coverage for',len(output),'figure rows.',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',choices=['current','benchmark'],default='current');p.add_argument('--workers',type=int,default=8);a=p.parse_args()
 if not 1<=a.workers<=8:p.error('--workers must be 1–8')
 prepare(a.source,a.workers)
