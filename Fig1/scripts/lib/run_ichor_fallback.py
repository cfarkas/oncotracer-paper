#!/usr/bin/env python3
"""Try locked hg38 500-kb ichorCNA on failed CNS libraries, with explicit input QC."""
import argparse,concurrent.futures,csv,datetime as dt,hashlib,json,os,subprocess,time,fcntl
from pathlib import Path
import numpy as np,pysam
from paper_data import PAPER,read_table,sha,stamp
from model_scope import sturgeon_eligible
from coverage_data import bam_for,identity as coverage_identity,POLICY as COVERAGE_POLICY
HERE=Path(__file__).resolve().parent
OUT=PAPER/'analyses/Fig1/ichorcna_fallback'
ENV=Path(os.environ.get('ICHORCNA_ENV','LocalDisk66e19dbc80814b23/.local/share/oncotracer/2.1.0/envs/ichorcna'))
REF=PAPER.parent/'references/samurai_ichorcna_hg38_500kb'
CHRS=['chr'+str(i) for i in range(1,23)]
POLICY={'bin_size_bp':500000,'minimum_usable_autosomal_reads':5000,'minimum_median_reads_per_valid_bin':5,'maximum_zero_fraction':0.5,'mapq':20,'excluded_flags':3844,'minimum_mappability':0.75,'normal_panel':'None; no unmatched Illumina normal panel used for ONT','fit_does_not_imply_assessability':True}
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n')
def identity(p):
 p=Path(p).resolve();s=p.stat();return {'path':str(p),'size':s.st_size,'mtime_ns':s.st_mtime_ns}
def wig(path):
 rows=[];chrom=None;start=1;step=1
 for line in Path(path).open():
  if line.startswith('fixedStep'):
   k=dict(x.split('=',1) for x in line.split()[1:]);chrom=k['chrom'];start=int(k['start']);step=int(k['step'])
  elif chrom and line.strip() and not line.startswith(('track','#')):
   rows.append((chrom,start,float(line.strip())));start+=step
 return rows
def asset_identity(ref,bin_kb):
 files=[HERE/'runners/ichorcna/native_ichorcna.R',HERE/'runners/ichorcna/ichorcna_plot_compat.R',ENV/'bin/readCounter',ENV/'lib/R/library/ichorCNA/DESCRIPTION']
 files += [ref/name for name in [f'gc_hg38_{bin_kb}kb.wig',f'map_hg38_{bin_kb}kb.wig','GRCh38.GCA_000001405.2_centromere_acen.txt',f'Koren_repTiming_hg38_{bin_kb}kb.wig']]
 return {p.name:sha(p) for p in files}

def main():
 global OUT,REF,POLICY
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--collection',choices=['ONT','FFPE'],default='ONT');ap.add_argument('--samples',nargs='+',default=None);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--with-method-checks',action='store_true',help='Also evaluate LocalStudy64b2f616913a1491 and LocalStudyba5a4ba21eee0c65 without replacing their primary figure calls');ap.add_argument('--reuse-only',action='store_true',help='Require verified completed outputs; never launch an HMM');ap.add_argument('--bin-size',type=int,choices=[500000,1000000],default=500000);a=ap.parse_args()
 if not 1<=a.workers<=4:ap.error('--workers must be 1 through 4')
 meta=read_table(PAPER/'Fig1/source_data/library_metadata.tsv');included={r['sample'] for r in meta if r['collection']==a.collection}
 cna={r['library_id']:r for r in read_table(PAPER/'Fig1/source_data/cna_summary.tsv')}
 if a.samples is None:
  if a.collection=='ONT':a.samples=[r['sample'] for r in meta if sturgeon_eligible(r) and cna[r['library_id']]['assessment']!='assessable']
  else:a.samples=[r['sample'] for r in meta if r['collection']=='FFPE' and cna[r['library_id']]['accepted_events']=='0']
 if a.collection=='FFPE' and a.with_method_checks:ap.error('ONT method comparators are not FFPE inputs')
 if a.with_method_checks:a.samples=list(dict.fromkeys(a.samples+['LocalStudy64b2f616913a1491','LocalStudyba5a4ba21eee0c65']))
 if not set(a.samples)<=included:ap.error('Every input must be an exact included '+a.collection+' library code')
 bin_kb=a.bin_size//1000
 if a.collection=='FFPE':
  OUT=PAPER/'analyses/Fig1/ichorcna_ffpe';POLICY=dict(POLICY,normal_panel='None; unpaired FFPE method comparison',collection='FFPE')
 if a.bin_size==1000000:
  OUT=OUT.with_name(OUT.name+'_1000kb');REF=ENV/'lib/R/library/ichorCNA/extdata'
 POLICY=dict(POLICY,bin_size_bp=a.bin_size)
 OUT.mkdir(parents=True,exist_ok=True)
 lock=(OUT/'.run.lock').open('a')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:ap.error('An ichorCNA job at this resolution is already active')
 assets=asset_identity(REF,bin_kb)
 gc={(c,s):v for c,s,v in wig(REF/f'gc_hg38_{bin_kb}kb.wig')};maps={(c,s):v for c,s,v in wig(REF/f'map_hg38_{bin_kb}kb.wig')}
 env=dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
 def process(s):
  d=OUT/s;d.mkdir(exist_ok=True);b=bam_for('current',a.collection+':'+s);fp={'bam':identity(b),'policy':POLICY};p=d/'status.json'
  if p.exists():
   old=json.loads(p.read_text())
   if old.get('fingerprint')==fp:
    if old['status']=='not_assessable_input_QC':print(s,'verified input QC skip reused',flush=True);return old
    proof=d/'execution_receipt.json'
    if old['status']=='fit_complete_requires_output_QC' and proof.exists():
     v=json.loads(proof.read_text())
     if v['fingerprint']==fp and v['assets']==assets and all(Path(x['path']).is_file() and sha(x['path'])==x['sha256'] for x in v['outputs']):
      print(s,'verified ichorCNA fit reused',flush=True);return old
  if a.reuse_only:raise ValueError('Verified reusable fit unavailable: '+s)
  counts={c:0 for c in CHRS};bases=0;depth_receipt=None
  if a.collection=='FFPE':
   coverage=next(r for r in read_table(PAPER/'Fig1/source_data/selected_coverage.tsv') if r['library_id']=='FFPE:'+s)
   depth_receipt=Path(coverage['depth_receipt']);depth=json.loads(depth_receipt.read_text())
   if depth['bam_identity']!=coverage_identity(b) or depth['policy']!=COVERAGE_POLICY or depth['helper_sha256']!=sha(HERE/'coverage_data.py'):raise ValueError('Changed coverage input or scanner: '+s)
   counts={r['chrom']:r['retained_reads'] for r in depth['chromosomes']};lengths={r['chrom']:r['reference_bp'] for r in depth['chromosomes']};bases=depth['aligned_bases']
   print(s,'verified autosomal read-count/depth receipt reused',flush=True)
  else:
   print(s,'counting usable primary autosomal alignments',flush=True)
   with pysam.AlignmentFile(str(b),'rb') as h:
    lengths={c:h.get_reference_length(c) for c in CHRS}
    for r in h.fetch(until_eof=True):
     if r.flag&POLICY['excluded_flags'] or r.mapping_quality<POLICY['mapq'] or r.reference_name not in counts:continue
     counts[r.reference_name]+=1;bases+=sum(n for op,n in r.cigartuples if op in (0,7,8))
  n=sum(counts.values());result={'sample':s,'collection':a.collection,'role':'FFPE_method_comparison' if a.collection=='FFPE' else 'positive_method_check' if s=='LocalStudy64b2f616913a1491' else 'negative_method_check' if s=='LocalStudyba5a4ba21eee0c65' else 'CNS_fallback','fingerprint':fp,'usable_reads':n,'mean_autosomal_depth':bases/sum(lengths.values()),'status':'input_QC_pending'}
  if depth_receipt:result['depth_receipt']=stamp(depth_receipt)
  if n<POLICY['minimum_usable_autosomal_reads']:
   result.update(status='not_assessable_input_QC',reason='Fewer than 5000 usable autosomal reads; ichorCNA fit skipped, not a negative result');dump(p,result);print(s,'NOT ASSESSABLE',n,'usable reads',flush=True);return result
  def run(cmd,log,stdout_file=None):
   print(s,log.stem,'starting',flush=True)
   with log.open('w') as f:
    f.write('COMMAND '+json.dumps([str(x) for x in cmd])+'\n');f.flush()
    if stdout_file:
     with stdout_file.open('w') as out:subprocess.run([str(x) for x in cmd],stdout=out,stderr=f,env=env,cwd=d,check=True)
    else:subprocess.run([str(x) for x in cmd],stdout=f,stderr=subprocess.STDOUT,env=env,cwd=d,check=True)
  try:
   qb=d/(s+'.primary_mapq20.bam');w=d/(s+f'.{bin_kb}kb.wig')
   prepared=PAPER/'analyses/Fig1/ichorcna_ffpe'/s/(s+'.primary_mapq20.bam');prep_receipt=prepared.parent/'filtered_bam_receipt.json'
   if a.collection=='FFPE' and a.bin_size==1000000 and prep_receipt.exists():
    proof=json.loads(prep_receipt.read_text())
    if proof['source_bam']!=identity(b) or proof['filtered_bam']!=identity(prepared):raise ValueError('Changed filtered FFPE BAM: '+s)
    qb=prepared
   else:
    run(['LocalDisk66e19dbc80814b23/anaconda3/bin/samtools','view','-@','2','-b','-q','20','-F','3844','-o',qb,b,*CHRS],d/'filter.log')
    run(['LocalDisk66e19dbc80814b23/anaconda3/bin/samtools','index','-@','2',qb],d/'index.log')
    if a.collection=='FFPE':dump(d/'filtered_bam_receipt.json',{'source_bam':identity(b),'filtered_bam':identity(qb),'mapq':20,'excluded_flags':3844})
   run([ENV/'bin/readCounter','--window',str(a.bin_size),'--quality','20','--chromosome',','.join(CHRS),qb],d/'readCounter.log',w)
   values=[v for c,start,v in wig(w) if gc.get((c,start),-1)>=0 and maps.get((c,start),-1)>=.75]
   assert len(values)>1000 and np.isfinite(values).all()
   result.update(valid_bins=len(values),median_reads_per_valid_bin=float(np.median(values)),zero_bin_fraction=float(np.mean(np.array(values)==0)))
   if result['median_reads_per_valid_bin']<5 or result['zero_bin_fraction']>.5:
    result.update(status='not_assessable_input_QC',reason=f'Insufficient read support even at {bin_kb}-kb resolution');dump(p,result);return result
   fit=d/'fit';fit.mkdir(exist_ok=True)
   cmd=[ENV/'bin/Rscript',HERE/'runners/ichorcna/native_ichorcna.R','--wig',w,'--sample',s,'--outdir',fit,'--gc-wig',REF/f'gc_hg38_{bin_kb}kb.wig','--map-wig',REF/f'map_hg38_{bin_kb}kb.wig','--centromere',REF/'GRCh38.GCA_000001405.2_centromere_acen.txt','--reptime',REF/f'Koren_repTiming_hg38_{bin_kb}kb.wig','--cores','4']
   result.update(status='running_ichorCNA');dump(p,result);run(cmd,d/'ichorCNA.log')
   required=[fit/(s+x) for x in ['.RData','.seg.txt','.cna.seg','.correctedDepth.txt','.params.txt']];assert all(x.is_file() and x.stat().st_size for x in required)
   result.update(status='fit_complete_requires_output_QC',reason='Completed HMM fit; normalized-depth noise and segment support must be checked before figure inclusion',outputs=[str(x) for x in required])
   dump(d/'execution_receipt.json',{'fingerprint':fp,'assets':assets,'outputs':[stamp(x) for x in required],'native_command':[str(x) for x in cmd]})
   print(s,'ICHOR FIT COMPLETE; output QC pending',flush=True)
  except Exception as exc:result.update(status='failed',reason=str(exc));print(s,'FAILED',str(exc),flush=True)
  result['completed_utc']=dt.datetime.now(dt.timezone.utc).isoformat();dump(p,result);return result
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:r=list(pool.map(process,a.samples))
 dump(OUT/'run_summary.json',{'policy':POLICY,'samples':r})
 print('IchorCNA fallback finished:',{x['sample']:x['status'] for x in r},flush=True)
 return 2 if any(x['status']=='failed' for x in r) else 0
if __name__=='__main__':raise SystemExit(main())
