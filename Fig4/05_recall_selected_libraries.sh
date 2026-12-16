#!/usr/bin/env bash
set -Eeuo pipefail
FIG4_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$FIG4_ROOT/cpg_calling/full"
exec 8>"$FIG4_ROOT/cpg_calling/full/.selected_pipeline.lock"
flock 8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$FIG4_ROOT/env/bin/python" - "$FIG4_ROOT" <<'PY'
from pathlib import Path
import csv,fcntl,hashlib,importlib.metadata,importlib.util,json,math,subprocess,sys,time
root=Path(sys.argv[1]);base=root/'cpg_calling'
plan=json.loads((base/'inputs/full_candidate_plan.json').read_text())
if plan['status']!='eligible_for_full_evaluation_not_promoted':raise ValueError('No complete full-calling candidate plan')
for source in plan['sources']:
 if hashlib.sha256(Path(source['path']).read_bytes()).hexdigest()!=source['sha256']:raise ValueError('Candidate selection evidence changed')
spec=importlib.util.spec_from_file_location('locked_models',base/'scripts/gather_dorado_sup52_models.py')
resolver=importlib.util.module_from_spec(spec);spec.loader.exec_module(resolver)
selected=resolver.resolve_models(verify_only=True,write_receipt=False)
if Path(selected['base_model']).name!=plan['base_model'] or Path(selected['modified_model']).name!=plan['modification_model']:raise ValueError('Model resolver differs from the frozen candidate plan')
# Direct full-call jobs started earlier in this session may not hold this
# wrapper's lock. Wait for those exact drivers before opening any output BAM.
while True:
 active=[]
 for process in Path('/proc').glob('[0-9]*/cmdline'):
  try:argv=process.read_bytes().decode().split('\0')
  except (OSError,UnicodeError):continue
  candidates=[arg for arg in argv if arg.endswith('/03_recall_full_libraries.py')]
  try:matching=any((Path(arg) if Path(arg).is_absolute() else process.parent/'cwd'/arg).resolve()==(base/'scripts/03_recall_full_libraries.py').resolve() for arg in candidates)
  except OSError:matching=False
  if matching and plan['caller_label'] in argv:active.append(process.parent.name)
 if not active:break
 print('Waiting for existing full-calling driver(s): '+', '.join(active),flush=True)
 time.sleep(30)
for sample in plan['samples']:
 folder=base/'full'/plan['caller_label']/sample
 target=folder/(sample+'.candidate.mod.sorted.bam');log=folder/'dorado.log'
 if not (folder/'completed.json').exists() and target.exists() and log.exists() and log.read_text().rstrip().endswith('[info] > Finished'):
  subprocess.run([str(base/'tools/pod5_env/bin/python'),str(base/'scripts/03_finalize_full_library.py'),'--sample',sample,'--label',plan['caller_label']],check=True)
 command=[sys.executable,str(base/'scripts/03_recall_full_libraries.py'),'--samples',sample,'--label',plan['caller_label'],'--model',selected['base_model'],'--modified-model',selected['modified_model'],'--batchsize',str(plan['batchsize'])]
 result=subprocess.run(command)
 if result.returncode:
  # Recovery is restricted to a successful Dorado output with repeated,
  # byte-identical raw molecules and identical alignment/call sets. The
  # helper rejects every other failure and preserves the pre-collapse BAMs.
  subprocess.run([str(base/'tools/pod5_env/bin/python'),str(base/'scripts/03_finalize_full_library.py'),'--sample',sample,'--label',plan['caller_label']],check=True)
  subprocess.run(command,check=True)
def pending_classifier_work(base,label,samples):
 pending=[]
 for sample in samples:
  receipt=base/'classifiers'/label/sample/'classification.json'
  if not receipt.exists():pending.append(sample);continue
  comparison=json.loads(receipt.read_text()).get('comparison',{})
  if comparison.get('sample')!=sample or comparison.get('caller')!=label:raise ValueError('Completed classifier receipt identity mismatch: '+sample)
 # The independent model-asset/command audit below verifies every completed
 # input, derived BED and full score vector before downstream publication work.
 return pending

with (base/'full'/plan['caller_label']/'classification.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 pending_classifiers=pending_classifier_work(base,plan['caller_label'],plan['samples'])
 if pending_classifiers:subprocess.run([sys.executable,str(base/'scripts/06_classify_candidate.py'),'--label',plan['caller_label'],'--samples',*pending_classifiers,'--workers','2'],check=True)
 else:print('All classifier receipts complete; preserving aggregates for independent validation',flush=True)
def count_identity(path,cache):
 path=Path(path).resolve();key=str(path);stat=path.stat()
 if key in cache:
  prior=cache[key]
  if (stat.st_size,stat.st_mtime_ns)!=prior['stat']:raise ValueError('Count-cache input changed during verification: '+key)
  return prior['identity']
 digest=hashlib.sha256()
 with path.open('rb') as handle:
  for chunk in iter(lambda:handle.read(8388608),b''):digest.update(chunk)
 after=path.stat()
 if (stat.st_size,stat.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('Count-cache input changed while hashing: '+key)
 value=dict(path=key,bytes=stat.st_size,sha256=digest.hexdigest())
 cache[key]=dict(stat=(stat.st_size,stat.st_mtime_ns),identity=value)
 return value

def verified_decoder_cache(base,cache):
 receipt=base/'source_data/full_decoder_validation.json'
 if not receipt.exists():return False
 record=json.loads(receipt.read_text())
 expected={('LocalLocal2a9e7f04d339fba9','standard'),('LocalStudy83a15a5ff7b6633c','standard'),('LocalStudy83a15a5ff7b6633c','dorado_sup'),('LocalStudy83a15a5ff7b6633c','dorado_v4r1')}
 checks=record.get('checks',[])
 if record.get('status')!='passed' or record.get('script')!=count_identity(base/'scripts/04_count_full_cpg.py',cache):raise ValueError('Existing decoder validation does not certify the frozen counting source')
 if len(checks)!=4 or {(row.get('sample'),row.get('arm')) for row in checks}!=expected:raise ValueError('Decoder validation case set is incomplete')
 if any(not isinstance(row.get('read_CpG_calls'),int) or row['read_CpG_calls']<=0 or not 0<=row.get('maximum_probability_difference',float('nan'))<=1e-6 for row in checks):raise ValueError('Decoder validation has invalid counts or probability agreement')
 return True

def verified_count_cache(base,sid,label,original_bam,cache):
 folder=base/'full'/label/sid
 chromosomes=['chr'+str(i) for i in range(1,23)]
 arms={'original':Path(original_bam),'candidate':folder/(sid+'.candidate.mod.sorted.bam')}
 summaries={};missing_receipt=False
 for arm,bam in arms.items():
  target=folder/'full_cpg_counts'/arm;receipt=target/'counting.json'
  if not receipt.exists():missing_receipt=True;continue
  record=json.loads(receipt.read_text())
  expected=dict(bam=count_identity(bam,cache),bai=count_identity(str(bam)+'.bai',cache),
   script=count_identity(base/'scripts/04_count_full_cpg.py',cache),
   reference_index=count_identity(base.parents[1]/'oncotracer_outputs/Illumina_Fresh/reference/references/samurai_hg38/genome.fa.fai',cache),
   chromosomes=chromosomes,mapq=20,baseq=20,excluded_flags=3844,probability_target='5mC+5hmC',confidence=.8)
  if record.get('inputs')!=expected:raise ValueError('Completed count-cache input or policy mismatch: '+sid+' '+arm)
  outputs=record.get('outputs',[]);expected_paths={str((target/(chrom+'.npz')).resolve()) for chrom in chromosomes}
  if len(outputs)!=22 or {item.get('path') for item in outputs}!=expected_paths:raise ValueError('Completed count cache lacks the exact chromosome-output set: '+sid+' '+arm)
  for item in outputs:
   if not Path(item['path']).exists():raise ValueError('Completed count cache has a missing declared artifact: '+item['path'])
   if count_identity(item['path'],cache)!=item:raise ValueError('Changed completed count artifact: '+item['path'])
  summary=record.get('summary',{})
  if summary.get('sample')!=sid or summary.get('arm')!=arm:raise ValueError('Completed count-cache sample identity mismatch: '+sid+' '+arm)
  summaries[arm]=summary
 comparison=folder/'full_cpg_counts/comparison.json'
 if missing_receipt or not comparison.exists():return False
 row=json.loads(comparison.read_text());old=summaries['original']['distinct_confident_CpGs'];new=summaries['candidate']['distinct_confident_CpGs']
 shared=row.get('shared_CpGs',-1)
 if row.get('sample')!=sid or row.get('caller')!=label or not 0<=shared<=min(old,new):raise ValueError('Completed count comparison identity/shared-count mismatch: '+sid)
 expected_counts=dict(original_confident_CpGs=old,candidate_confident_CpGs=new,gained_CpGs=new-shared,lost_CpGs=old-shared,net_CpGs=new-old)
 percent=row.get('percent_change',float('nan'))
 if any(row.get(key)!=value for key,value in expected_counts.items()) or old<=0 or not math.isfinite(percent) or abs(percent-100*(new/old-1))>1e-9:raise ValueError('Completed count comparison arithmetic mismatch: '+sid)
 return True

with (base/'full'/plan['caller_label']/'counting.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 count_cache={}
 if verified_decoder_cache(base,count_cache):print('Frozen full-decoder validation verified and reused',flush=True)
 else:
  subprocess.run([sys.executable,str(base/'scripts/04_count_full_cpg.py'),'--validate-decoder'],check=True)
  if not verified_decoder_cache(base,count_cache):raise ValueError('Missing decoder validation after successful validation command')
 with (root/'source_data/library_inventory.tsv').open() as handle:original_bams={row['sample']:row['bam'] for row in csv.DictReader(handle,delimiter='\t')}
 pending_counts=[]
 for sample in plan['samples']:
  if verified_count_cache(base,sample,plan['caller_label'],original_bams[sample],count_cache):print(sample+' verified complete count cache and comparison; no rewrite',flush=True)
  else:pending_counts.append(sample)
 if pending_counts:subprocess.run([sys.executable,str(base/'scripts/04_count_full_cpg.py'),'--label',plan['caller_label'],'--samples',*pending_counts],check=True)
def complete_projection_cache(folder,samples,package_version):
 if any(not (folder/'samples'/sample/'completed.json').exists() for sample in samples):return False
 identity=json.loads((folder/'analysis_identity.json').read_text())
 expected_overrides={'common.ROOT':str(folder/'nanomix'),'support.ROOT':str(folder/'menet'),'support.FIG4':str(folder/'nanomix'),
  'MEnet_device':'cpu','MEnet_scenarios':['full_native_threshold_80'],'resampling':'not run; native full projection only','Nanomix_error_rate':0.}
 if identity.get('overrides')!=expected_overrides:raise ValueError('Completed projection path or method overrides changed')
 expected_packages={'numpy','pandas','scipy','pysam','torch','nanomix'}
 if set(identity.get('packages',{}))!=expected_packages or any(package_version(name)!=version for name,version in identity['packages'].items()):raise ValueError('Completed projection package versions changed')
 if any(identity.get(key) is not value for key,value in {'raw_references_read_only':True,'original_outputs_modified':False,'training':False,'adaptation':False,'gating':False,'voting':False,'promotion':False}.items()):raise ValueError('Unexpected completed native projection scope')
 # Stage09 always invokes the independent projection validator: it verifies
 # live source/model/reference identities and every per-case receipt/array.
 return True

projection_folder=base/'projections'/plan['caller_label'];projection_folder.mkdir(parents=True,exist_ok=True)
with (projection_folder/'.projection.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if complete_projection_cache(projection_folder,plan['samples'],importlib.metadata.version):print('All native projection receipts complete; preserving numerical and aggregate outputs for independent validation',flush=True)
 else:subprocess.run([sys.executable,str(base/'scripts/08_project_candidates.py')],check=True)
subprocess.run([sys.executable,str(base/'scripts/06_audit_classifier_identity.py'),'--require-complete'],check=True)
subprocess.run([sys.executable,str(base/'scripts/09_validate_full_candidates.py')],check=True)
subprocess.run([sys.executable,str(base/'scripts/run_classifier_coverage_audit.py'),'--require-complete','--out',str(base/'classifier_coverage_audit/all_eight')],check=True)
subprocess.run([sys.executable,str(base/'scripts/10_build_publication_overlay.py')],check=True)

subprocess.run([sys.executable,str(base/'scripts/10_validate_publication_overlay.py')],check=True)

PY
