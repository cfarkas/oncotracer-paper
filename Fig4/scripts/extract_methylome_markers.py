"""Extract native ONT read/CpG evidence once for all normalized array panels."""
import collections,concurrent.futures,csv,subprocess
import numpy as np
from benchmark_common import *
POLICY=load_json(BENCH/'inputs/policy.json')
def flags(p):return sum(int(v)<<i for i,v in enumerate(v for t in [.7,.8,.9] for v in [p>=t or p<=round(1-t,10),p>=t]))
def extract(sample,coords):
 sid=sample['sample'];folder=BENCH/'cache'/sid;folder.mkdir(exist_ok=True)
 dest=folder/'array_calls.npz';receipt=folder/'array_extraction.json';bed=BENCH/'inputs/array_markers.bed'
 inputs=dict(bam=stamp(sample['bam'],False),bai=stamp(sample['bam']+'.bai'),bed_sha256=sha(bed),script_sha256=sha(__file__),policy=POLICY,reference=stamp(REFERENCE,False))
 fingerprint=digest(inputs)
 if receipt.exists() and dest.exists():
  old=load_json(receipt)
  if old['fingerprint']==fingerprint and old['output']['sha256']==sha(dest):print(sid,'array evidence cache verified',flush=True);return old
 commands=[['samtools','view','-b','-q','20','-F','3844','-M','-L',str(bed),sample['bam']],
 ['modkit','adjust-mods','--convert','h','m','--threads','2','--suppress-progress','-','-'],
 ['modkit','extract','full','--reference',str(REFERENCE),'--cpg','--include-bed',str(bed),'--mapped-only','--threads','2','--suppress-progress','-','-']]
 logs=[(BENCH/'logs'/f'{sid}.extract.{i}.log').open('w') for i in range(3)];procs=[];ids={};seen=set();rows=[];qc=collections.Counter()
 print(sid,'extracting',len(coords),'candidate CpGs',flush=True)
 try:
  procs.append(subprocess.Popen(commands[0],stdout=subprocess.PIPE,stderr=logs[0]))
  procs.append(subprocess.Popen(commands[1],stdin=procs[0].stdout,stdout=subprocess.PIPE,stderr=logs[1]));procs[0].stdout.close()
  procs.append(subprocess.Popen(commands[2],stdin=procs[1].stdout,stdout=subprocess.PIPE,stderr=logs[2],text=True));procs[1].stdout.close()
  for row in csv.DictReader(procs[2].stdout,delimiter='\t'):
   qc['extracted_rows']+=1
   if row['mod_code']!='m' or row['canonical_base']!='C' or row['modified_primary_base']!='C' or row['ref_mod_strand'] not in ('+','-') or int(row['base_qual'])<20:continue
   loc=(row['chrom'],int(row['ref_position'])-(row['ref_mod_strand']=='-'));j=coords.get(loc)
   if j is None:continue
   key=row['read_id'],j
   if key in seen:qc['duplicate_read_CpG_removed']+=1;continue
   seen.add(key);f=flags(float(row['mod_qual']))
   if not(f&1):continue
   rid=ids.setdefault(row['read_id'],len(ids));rows.append((rid,j,f))
  codes=[p.wait() for p in procs]
  if any(codes):raise RuntimeError((sid,codes))
 finally:
  for p in procs:
   if p.poll() is None:p.terminate()
  for p in procs:p.wait()
  for f in logs:f.close()
 a=np.array(rows,dtype=np.int32).reshape(-1,3);remap=np.empty(len(ids),dtype=np.int32)
 for i,name in enumerate(sorted(ids)):remap[ids[name]]=i
 a[:,0]=remap[a[:,0]];a=a[np.lexsort((a[:,1],a[:,0]))]
 np.savez_compressed(dest,read_idx=a[:,0],cpg_idx=a[:,1],flags=a[:,2].astype(np.uint8))
 good=(a[:,2]&4)>0
 result=dict(completed_at=now(),sample=sid,domain=sample['domain'],fingerprint=fingerprint,inputs=inputs,commands=commands,qc=dict(qc),output=stamp(dest),
  covered_CpGs=int(len(np.unique(a[good,1]))),informative_reads=int(len(np.unique(a[good,0]))),confident_calls=int(good.sum()))
 write_json(receipt,result);print(sid,result['covered_CpGs'],'covered CpGs;',result['informative_reads'],'reads',flush=True);return result

def main():
 rows=[line.split() for line in (BENCH/'inputs/array_markers.bed').read_text().splitlines()];coords={(c,int(s)):i for i,(c,s,e) in enumerate(rows)}
 samples=read_tsv(ROOT/'source_data/library_inventory.tsv');ordered=sorted(samples,key=lambda s:int(s['bam_bytes']))
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:receipts=list(pool.map(lambda s:extract(s,coords),ordered))
 write_json(BENCH/'provenance/array_extraction.json',dict(completed_at=now(),script=stamp(__file__),policy=POLICY,receipts=[stamp(BENCH/'cache'/r['sample']/'array_extraction.json') for r in receipts]))
 write_tsv(BENCH/'source_data/array_evidence.tsv',receipts,['sample','domain','covered_CpGs','informative_reads','confident_calls'])
 print('Array-marker extraction complete for all 19 libraries',flush=True)
if __name__=='__main__':main()
