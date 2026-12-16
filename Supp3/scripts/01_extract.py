"""Extract original ONT molecules at published MEnet features and pan39 regions."""
import bisect,collections,concurrent.futures,csv,subprocess
import numpy as np,pysam
from support import *
class IntervalIndex:
 def __init__(self,rows):
  self.rows={}
  for i,r in enumerate(rows):self.rows.setdefault(r['chrom'],[]).append((int(r['start']),int(r['end']),i))
  for c in self.rows:self.rows[c].sort()
  self.starts={c:[r[0] for r in a] for c,a in self.rows.items()}
 def hit(self,c,p):
  if c not in self.rows:return -1
  j=bisect.bisect_right(self.starts[c],p)-1
  if j<0:return -1
  s,e,i=self.rows[c][j]
  return i if s<=p and p+2<=e else -1

def prepare():
 rows=[];bed=ROOT/'raw_data/MEnet/ref_1000bp_2000regions_0.4diff.sort.bed'
 for line in bed.read_text().splitlines():
  c,s,e=line.split()[:3];s=int(s);e=int(e);assert e-s==1000 and s%1000==0
  rows.append(dict(feature_id=f'{c}:{s}-{e}',chrom=c,start=s,end=e))
 assert len(rows)==len({r['feature_id'] for r in rows})==87726
 # Native trained feature order may differ from the public sorted BED.
 feature_order=(ROOT/'inputs/menet_feature_order.txt').read_text().splitlines()
 assert set(feature_order).issubset({r['feature_id'] for r in rows}) and len(feature_order)==70339
 by={r['feature_id']:r for r in rows};rows=[by[x] for x in feature_order]
 write_tsv(ROOT/'inputs/menet_regions.tsv',rows)
 pan=read_tsv(FIG4/'inputs/pan39.tsv');intervals=collections.defaultdict(list)
 with pysam.FastaFile(str(REFERENCE)) as fa:
  lengths=dict(zip(fa.references,fa.lengths))
  for r in rows+pan:
   c=r['chrom'];s=int(r['start']);e=int(r['end']);assert 0<=s<e<=lengths[c]
   # Include the reverse-strand G at a window boundary; assign calls by C anchor.
   intervals[c].append((s,min(e+1,lengths[c])))
 merged=[]
 for c in sorted(intervals):
  for s,e in sorted(intervals[c]):
   if merged and merged[-1][0]==c and s<=merged[-1][2]:merged[-1][2]=max(e,merged[-1][2])
   else:merged.append([c,s,e])
 target=ROOT/'inputs/extract_regions.bed';target.write_text(''.join(f'{c}\t{s}\t{e}\n' for c,s,e in merged))
 return rows,pan,target

def extract(sample,features,pan,bed):
 sid=sample['sample'];folder=ROOT/'cache'/sid;folder.mkdir(exist_ok=True)
 out=folder/'molecule_CpG_counts.npz';receipt=folder/'extraction.json'
 identity=dict(bam=stamp(sample['bam'],False),bai=stamp(sample['bam']+'.bai'),targets=stamp(bed),features=stamp(ROOT/'inputs/menet_regions.tsv'),
  pan39=stamp(FIG4/'inputs/pan39.tsv'),policy=POLICY,script=stamp(__file__),support=stamp(ROOT/'scripts/support.py'),reference=stamp(REFERENCE,False))
 fingerprint=digest(identity)
 if receipt.exists() and out.exists():
  old=load_json(receipt)
  if old['fingerprint']==fingerprint and old['output']['sha256']==sha(out):print(sid,'verified cache reused',flush=True);return old['summary']
 fi={(r['chrom'],int(r['start'])//1000):i for i,r in enumerate(features)};pi=IntervalIndex(pan)
 read_ids={};cpg_ids={};cp_feature=[];cp_pan=[];cp_code=[];records=[];seen=set();qc=collections.Counter()
 fa=pysam.FastaFile(str(REFERENCE));chroms={c:i for i,c in enumerate(fa.references)}
 commands=[['samtools','view','-b','-q','20','-F','3844','-M','-L',str(bed),sample['bam']],
  ['modkit','adjust-mods','--convert','h','m','--threads','4','--suppress-progress','-','-'],
  ['modkit','extract','full','--reference',str(REFERENCE),'--cpg','--include-bed',str(bed),'--mapped-only','--threads','4','--suppress-progress','-','-']]
 logs=[(ROOT/'logs'/f'{sid}.extract.{i}.log').open('w') for i in range(3)];procs=[]
 print(sid,'extracting original ONT reads',flush=True)
 try:
  procs.append(subprocess.Popen(commands[0],stdout=subprocess.PIPE,stderr=logs[0]))
  procs.append(subprocess.Popen(commands[1],stdin=procs[0].stdout,stdout=subprocess.PIPE,stderr=logs[1]));procs[0].stdout.close()
  procs.append(subprocess.Popen(commands[2],stdin=procs[1].stdout,stdout=subprocess.PIPE,stderr=logs[2],text=True));procs[1].stdout.close()
  for r in csv.DictReader(procs[2].stdout,delimiter='\t'):
   qc['extracted_rows']+=1
   if r['mod_code']!='m' or r['canonical_base']!='C' or r['modified_primary_base']!='C':continue
   if r['ref_mod_strand'] not in ('+','-') or int(r['base_qual'])<20:continue
   c=r['chrom'];p=int(r['ref_position'])-(r['ref_mod_strand']=='-')
   f=fi.get((c,p//1000),-1);pan_i=pi.hit(c,p)
   if p<0 or (f<0 and pan_i<0):continue
   cp=(chroms[c]<<32)|p
   key=(r['read_id'],cp)
   if key in seen:qc['duplicate_read_CpG_removed']+=1;continue
   seen.add(key);prob=float(r['mod_qual']);assert 0<=prob<=1;flag=flags(prob)
   if not(flag&1):qc['ambiguous_at_all_thresholds']+=1;continue
   if cp not in cpg_ids:
    assert fa.fetch(c,p,p+2).upper()=='CG',(c,p)
    cpg_ids[cp]=len(cpg_ids);cp_feature.append(f);cp_pan.append(pan_i);cp_code.append(cp)
   rid=read_ids.setdefault(r['read_id'],len(read_ids));records.append((rid,cpg_ids[cp],flag))
  codes=[p.wait() for p in procs]
  if any(codes):raise RuntimeError((sid,codes))
 finally:
  for p in procs:
   if p.poll() is None:p.terminate()
  for p in procs:p.wait()
  for f in logs:f.close()
  fa.close()
 a=np.array(records,dtype=np.int32).reshape((-1,3))
 # Stable read/CpG indices make whole-read resampling reproducible across thread order.
 rmap=np.empty(len(read_ids),dtype=np.int32)
 for i,name in enumerate(sorted(read_ids)):rmap[read_ids[name]]=i
 cp_order=np.argsort(cp_code);cmap=np.empty(len(cp_order),dtype=np.int32);cmap[cp_order]=np.arange(len(cp_order))
 a[:,0]=rmap[a[:,0]];a[:,1]=cmap[a[:,1]];a=a[np.lexsort((a[:,1],a[:,0]))]
 z=dict(read_idx=a[:,0],cpg_idx=a[:,1],flags=a[:,2].astype(np.uint8),cpg_feature=np.array(cp_feature,dtype=np.int32)[cp_order],
  cpg_pan39=np.array(cp_pan,dtype=np.int32)[cp_order],cpg_coordinate=np.array(cp_code,dtype=np.uint64)[cp_order])
 np.savez_compressed(out,**z)
 x,summary=feature_vector(z,len(features));summary=dict(sample=sid,domain=sample['domain'],**summary,
  informative_reads=len(informative_reads(z)),total_features=len(features),observed_feature_fraction=float(np.isfinite(x).mean()),
  mean_CpGs_per_observed_feature=summary['covered_CpGs']/max(1,summary['covered_regions']))
 write_json(receipt,dict(completed_at=now(),fingerprint=fingerprint,inputs=identity,commands=commands,qc=dict(qc),output=stamp(out),summary=summary))
 print(sid,summary,flush=True);return summary

def main():
 features,pan,bed=prepare();samples=read_tsv(ROOT/'inputs/library_inventory.tsv')
 # Start with small libraries; two workers avoid saturating shared storage.
 ordered=sorted(samples,key=lambda x:int(x['bam_bytes']))
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(lambda s:extract(s,features,pan,bed),ordered))
 order={r['sample']:i for i,r in enumerate(samples)};rows.sort(key=lambda r:order[r['sample']])
 write_tsv(ROOT/'source_data/menet_coverage.tsv',rows)
 write_json(ROOT/'provenance/extraction.json',dict(completed_at=now(),script=stamp(__file__),support=stamp(ROOT/'scripts/support.py'),
  policy=POLICY,receipts=[stamp(ROOT/'cache'/r['sample']/'extraction.json') for r in rows],output=stamp(ROOT/'source_data/menet_coverage.tsv')))
if __name__=='__main__':main()
