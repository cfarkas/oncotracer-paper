"""One entry point for every public input required by Figure 4 / Supplement 3.

The manifests define scope and immutable checksums where available. GEO entries
use explicitly labelled first-retrieval hashes. Patient modBAMs, their indices,
the original alignment FASTA and study metadata are local study prerequisites.
"""
import argparse,concurrent.futures,subprocess,sys
from benchmark_common import *
from gather_methylome_data import Gather,validate_catalog

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--offline',action='store_true');ap.add_argument('--plan',action='store_true');ap.add_argument('--workers',type=int,default=4);ap.add_argument('--bootstrap-only',action='store_true');args=ap.parse_args()
 if args.workers<1:ap.error('workers must be positive')
 boot=load_json(ROOT/'inputs/bootstrap_downloads.json');validate_catalog(boot)
 stages=[('original_references_and_MEnet',None),('normal_atlases',['gather_methylome_data.py']),('single_cell_tracks',['gather_single_cell_methylomes.py']),('large_GEO',['download_geo_large_files.py','--only','amethyst_pbmc_object','--only','simple_pbmc_wig']),('GEO_profiles',['gather_single_cell_geo.py','--only','farlik2016','--only','hui2018']),('verify_single_cell',['verify_single_cell_resources.py'])]
 if args.bootstrap_only:stages=stages[:1]
 if args.plan:
  print('Download/verify stages:',', '.join(x[0] for x in stages));print('Bootstrap artifacts:',len(boot['artifacts']));print('Single-cell tracks:',len(load_json(ROOT/'single_cell/inputs/resource_catalog.json')['artifacts']));print('GEO catalogue entries:',len(load_json(ROOT/'single_cell/inputs/geo_resource_catalog.json')['resources']));print('Study modBAMs + indices, alignment FASTA + index, and Fig1 metadata must already be local. No patient data are uploaded.');return
 logs=ROOT/'logs/downloads';logs.mkdir(parents=True,exist_ok=True);results=[]
 for name,cmd in stages:
  print('Gathering / verifying:',name,flush=True)
  if cmd is None:
   gather=Gather(PAPER,2**31,5*2**30,args.offline,120)
   with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:rr=list(pool.map(gather.one,boot['artifacts']))
   write_json(ROOT/'provenance/bootstrap_downloads.json',dict(completed_at=now(),manifest=stamp(ROOT/'inputs/bootstrap_downloads.json'),artifacts=rr))
   bad=[r for r in rr if r['status'] not in ['verified_cache','downloaded_verified','verified_local']]
   if bad:raise RuntimeError('Bootstrap downloads failed: '+str(bad))
   results.append(dict(stage=name,status='verified',artifacts=len(rr)));continue
  if args.offline and name=='large_GEO':continue # full integrity verification below
  if args.offline and name in ['normal_atlases','single_cell_tracks','GEO_profiles','additional_method_sources','CelFiE_ISH']:cmd=cmd+['--offline']
  with (logs/(name+'.log')).open('w') as log:r=subprocess.run([sys.executable,str(ROOT/'scripts'/cmd[0])]+cmd[1:],stdout=log,stderr=subprocess.STDOUT)
  results.append(dict(stage=name,status='verified' if r.returncode==0 else 'failed',log=stamp(logs/(name+'.log'))))
  if r.returncode:
   write_json(ROOT/'provenance/all_methylome_downloads.json',dict(completed_at=now(),script=stamp(__file__),stages=results,status='failed'));raise RuntimeError(name+' failed; see '+str(logs/(name+'.log')))
 prerequisites=[]
 for p in [REFERENCE,Path(str(REFERENCE)+'.fai'),PAPER/'Fig1/source_data/library_metadata.tsv',PAPER/'Fig1/source_data/methylation_status.tsv']:
  prerequisites.append(dict(stamp(p,False) if p.exists() else {'path':str(p)},exists=p.exists(),role='local_study_prerequisite'))
 inventory=ROOT/'source_data/library_inventory.tsv'
 if inventory.exists():
  for s in read_tsv(inventory):
   for p in [Path(s['bam']),Path(s['bam']+'.bai')]:prerequisites.append(dict(stamp(p,False) if p.exists() else {'path':str(p)},exists=p.exists(),role='local_study_prerequisite'))
 missing=[r['path'] for r in prerequisites if not r['exists']]
 write_json(ROOT/'provenance/all_methylome_downloads.json',dict(completed_at=now(),script=stamp(__file__),scope=__doc__,offline=args.offline,stages=results,local_prerequisites=prerequisites,status='passed' if not missing else 'missing_study_inputs'))
 if missing:raise FileNotFoundError('Missing local study inputs: '+str(missing))
 print('All selected public inputs verified; local study prerequisites present.',flush=True)
if __name__=='__main__':main()
