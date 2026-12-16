"""Select a deterministic, matched-read raw-signal pilot without altering sources."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pysam
import pod5

BASE=Path(__file__).resolve().parents[1]
FIG4=BASE.parent
PAPER=FIG4.parent
SEED='20261117-cpg-pilot'
REGIONS=['chr20','chr21']
MAX_READS=2000

def identity(path,full=False):
 p=Path(path).resolve();s=p.stat();out=dict(path=str(p),bytes=s.st_size,mtime_ns=s.st_mtime_ns)
 if full:
  h=hashlib.sha256()
  with p.open('rb') as f:
   for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
  out['sha256']=h.hexdigest()
 return out

def write_tsv(path,rows):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)

def main():
 with (FIG4/'source_data/library_inventory.tsv').open() as f:samples=list(csv.DictReader(f,delimiter='\t'))
 reports=[];files=[]
 for row in samples:
  sid=row['sample'];bam=Path(row['bam']);directory=bam.parents[1]/'pod5_pass';sources=sorted(directory.rglob('*.pod5'));out=BASE/'pilot'/sid;out.mkdir(exist_ok=True)
  receipt=out/'preparation.json';manifest=dict(bam=identity(bam),pod5=[identity(p) for p in sources],regions=REGIONS,maximum_reads=MAX_READS,seed=SEED,script=identity(__file__,True))
  fp=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
  if receipt.exists():
   old=json.loads(receipt.read_text())
   if old['fingerprint']==fp and all(identity(p['path'],True)==p for p in old['outputs']):reports.append(old['summary']);files.extend(old['used_sources']);print(sid,'verified pilot cache',flush=True);continue
  candidates={}
  with pysam.AlignmentFile(str(bam)) as reader:
   header=reader.header
   for chrom in REGIONS:
    for read in reader.fetch(chrom):
     if read.flag&3844 or read.mapping_quality<20:continue
     candidates[read.query_name]=read
  names=sorted(candidates,key=lambda name:hashlib.sha256((SEED+sid+name).encode()).digest())[:MAX_READS]
  requested=set(names);found={};used=[];run_rows=[]
  for source in sources:
   if not requested:break
   with pod5.Reader(source) as reader:
    present=requested.intersection(reader.read_ids)
    if not present:continue
    used.append(dict(sample=sid,**identity(source),selected_reads=len(present)))
    for record in reader.reads(selection=sorted(present)):
     sid_read=str(record.read_id);found[sid_read]=record.to_read()
     info=record.run_info
     run_rows.append(dict(sample=sid,read_id=sid_read,source=str(source.resolve()),sample_rate=info.sample_rate,flow_cell_product_code=info.flow_cell_product_code,sequencing_kit=info.sequencing_kit,acquisition_id=info.acquisition_id,signal_samples=record.num_samples))
   requested.difference_update(present)
  retained=[name for name in names if name in found]
  if not retained:raise RuntimeError('No matching raw signals for '+sid)
  pod=out/'matched.pod5'
  if pod.exists():pod.unlink()
  with pod5.Writer(pod) as writer:writer.add_reads([found[n] for n in retained])
  pilot_bam=out/'standard.bam'
  with pysam.AlignmentFile(str(pilot_bam),'wb',header=header) as writer:
   for name in sorted(retained,key=lambda n:(candidates[n].reference_id,candidates[n].reference_start)):writer.write(candidates[name])
  pysam.index(str(pilot_bam))
  with (out/'reads.fastq').open('w') as f:
   for name in retained:
    read=candidates[name];seq=read.get_forward_sequence();quals=read.get_forward_qualities();q=''.join(chr(int(v)+33) for v in quals)
    f.write('@'+name+'\n'+seq+'\n+\n'+q+'\n')
  (out/'read_ids.txt').write_text('\n'.join(retained)+'\n')
  write_tsv(out/'signals.tsv',run_rows)
  if requested:(out/'missing_signal_read_ids.txt').write_text('\n'.join(sorted(requested))+'\n')
  summary=dict(sample=sid,domain=row['domain'],candidate_primary_reads=len(candidates),requested_reads=len(names),matched_signal_reads=len(retained),missing_signal_reads=len(requested),regions=';'.join(REGIONS),read_sampling='deterministic SHA256 rank, at most 2000 MAPQ20 primary reads per library',pilot_bam=str(pilot_bam.resolve()),pilot_pod5=str(pod.resolve()),fastq=str((out/'reads.fastq').resolve()),sample_rates=';'.join(map(str,sorted({r['sample_rate'] for r in run_rows}))),original_modBAM=str(bam))
  outputs=[identity(p,True) for p in [pilot_bam,Path(str(pilot_bam)+'.bai'),pod,out/'reads.fastq',out/'read_ids.txt',out/'signals.tsv']]
  receipt.write_text(json.dumps(dict(fingerprint=fp,inputs=manifest,outputs=outputs,summary=summary,used_sources=used,raw_sources_modified=False),indent=2)+'\n');reports.append(summary);files.extend(used);print(sid,'matched',len(retained),'of',len(names),'selected reads',flush=True)
 write_tsv(BASE/'source_data/pilot_manifest.tsv',reports);write_tsv(BASE/'source_data/pilot_raw_signal_files.tsv',files)
 (BASE/'inputs/pilot_policy.json').write_text(json.dumps(dict(regions=REGIONS,max_reads_per_library=MAX_READS,seed=SEED,minimum_MAPQ=20,excluded_flags=3844,scope='Matched-read pilot; site counts concern selected reads, not whole-library recovery',raw_sources_modified=False),indent=2)+'\n')
 print('Prepared',len(reports),'matched library pilots',flush=True)

if __name__=='__main__':main()
