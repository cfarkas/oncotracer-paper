#!/usr/bin/env python3
"""Exercise only the future wrapper's read-only count-cache verifier functions."""
from pathlib import Path
import argparse,ast,hashlib,json,math,tempfile
BASE=Path(__file__).resolve().parents[1];WRAPPER=BASE.parent/'05_recall_selected_libraries.sh'

def stamp(path):
 path=Path(path).resolve();digest=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):digest.update(b)
 return dict(path=str(path),bytes=path.stat().st_size,sha256=digest.hexdigest())

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--real-samples',nargs='*',default=[]);args=parser.parse_args()
 source=WRAPPER.read_text().split("<<'PY'\n",1)[1].rsplit('\nPY\n',1)[0];tree=ast.parse(source)
 wanted={'count_identity','verified_decoder_cache','verified_count_cache','pending_classifier_work','complete_projection_cache'}
 definitions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in wanted]
 assert {node.name for node in definitions}==wanted
 ns=dict(Path=Path,hashlib=hashlib,json=json,math=math);exec(compile(ast.Module(body=definitions,type_ignores=[]),str(WRAPPER),'exec'),ns)
 info,decoder,complete=[ns[name] for name in ['count_identity','verified_decoder_cache','verified_count_cache']];checks=[]
 def check(label,condition):
  if not condition:raise AssertionError(label)
  checks.append(label)
 def rejected(label,callback):
  try:callback()
  except (ValueError,FileNotFoundError,KeyError):checks.append(label)
  else:raise AssertionError('Expected rejection: '+label)
 with tempfile.TemporaryDirectory(prefix='fig4_count_cache_') as tmp:
  base=Path(tmp)/'Paper/Fig4/cpg_calling';base.mkdir(parents=True);label='dorado_sup52_cpg_v2';sid='MOCK'
  script=base/'scripts/04_count_full_cpg.py';script.parent.mkdir();script.write_text('# pinned counting fixture\n')
  fai=base.parents[1]/'oncotracer_outputs/Illumina_Fresh/reference/references/samurai_hg38/genome.fa.fai';fai.parent.mkdir(parents=True);fai.write_text('fixture\n')
  folder=base/'full'/label/sid;folder.mkdir(parents=True);original=base/'original.bam';candidate=folder/(sid+'.candidate.mod.sorted.bam')
  for path in [original,candidate]:path.write_bytes(b'fixture BAM identity');Path(str(path)+'.bai').write_bytes(b'fixture index')
  chroms=['chr'+str(i) for i in range(1,23)];receipts={}
  for arm,bam,n in [('original',original,10),('candidate',candidate,12)]:
   dest=folder/'full_cpg_counts'/arm;dest.mkdir(parents=True)
   outputs=[]
   for chrom in chroms:
    path=dest/(chrom+'.npz');path.write_bytes(('fixture '+arm+chrom).encode());outputs.append(info(path,{}))
   identity=dict(bam=info(bam,{}),bai=info(str(bam)+'.bai',{}),script=info(script,{}),reference_index=info(fai,{}),chromosomes=chroms,mapq=20,baseq=20,excluded_flags=3844,probability_target='5mC+5hmC',confidence=.8)
   record=dict(inputs=identity,outputs=outputs,summary=dict(sample=sid,arm=arm,distinct_confident_CpGs=n));path=dest/'counting.json';path.write_text(json.dumps(record));receipts[arm]=(path,record)
  comparison=folder/'full_cpg_counts/comparison.json';good_comparison=dict(sample=sid,caller=label,original_confident_CpGs=10,candidate_confident_CpGs=12,gained_CpGs=3,lost_CpGs=1,shared_CpGs=9,net_CpGs=2,percent_change=20.0);comparison.write_text(json.dumps(good_comparison))
  valid_decoder=base/'source_data/full_decoder_validation.json';valid_decoder.parent.mkdir()
  cases=[('LocalLocal2a9e7f04d339fba9','standard'),('LocalStudy83a15a5ff7b6633c','standard'),('LocalStudy83a15a5ff7b6633c','dorado_sup'),('LocalStudy83a15a5ff7b6633c','dorado_v4r1')]
  evidence=dict(status='passed',script=info(script,{}),checks=[dict(sample=s,arm=a,read_CpG_calls=100,maximum_probability_difference=0.) for s,a in cases]);valid_decoder.write_text(json.dumps(evidence))
  observed=[comparison,valid_decoder]+[v[0] for v in receipts.values()];before={str(p):(p.read_bytes(),p.stat().st_mtime_ns) for p in observed}
  check('Complete cache and decoder accepted',complete(base,sid,label,original,{}) and decoder(base,{}))
  check('Unchanged repeat accepted',complete(base,sid,label,original,{}) and decoder(base,{}))
  check('Completed receipts retain exact bytes and mtimes',before=={str(p):(p.read_bytes(),p.stat().st_mtime_ns) for p in observed})
  comparison.unlink();check('Missing comparison requests only necessary completion',not complete(base,sid,label,original,{}));comparison.write_text(json.dumps(good_comparison))
  path,record=receipts['candidate'];path.unlink();check('Missing count completion receipt requests counting',not complete(base,sid,label,original,{}));path.write_text(json.dumps(record))
  artifact=folder/'full_cpg_counts/candidate/chr1.npz';data=artifact.read_bytes();artifact.unlink();rejected('Missing declared completed artifact fails closed',lambda:complete(base,sid,label,original,{}));artifact.write_bytes(data)
  artifact.write_bytes(b'corrupt');rejected('Changed completed artifact fails closed',lambda:complete(base,sid,label,original,{}));artifact.write_bytes(data)
  changed=json.loads(json.dumps(record));changed['inputs']['baseq']=19;path.write_text(json.dumps(changed));rejected('Changed count policy fails closed',lambda:complete(base,sid,label,original,{}));path.write_text(json.dumps(record))
  changed=dict(good_comparison,net_CpGs=999);comparison.write_text(json.dumps(changed));rejected('Inconsistent comparison arithmetic fails closed',lambda:complete(base,sid,label,original,{}));comparison.write_text(json.dumps(good_comparison))
  changed=dict(good_comparison,percent_change=float('nan'));comparison.write_text(json.dumps(changed));rejected('Nonfinite comparison change fails closed',lambda:complete(base,sid,label,original,{}));comparison.write_text(json.dumps(good_comparison))
  valid_decoder.unlink();check('Absent decoder proof requests validation',not decoder(base,{}));valid_decoder.write_text(json.dumps(evidence))
  changed=json.loads(json.dumps(evidence));changed['checks'][0]['maximum_probability_difference']=.1;valid_decoder.write_text(json.dumps(changed));rejected('Failed decoder agreement is rejected',lambda:decoder(base,{}))
  changed=json.loads(json.dumps(evidence));changed['checks']=changed['checks'][:-1];valid_decoder.write_text(json.dumps(changed));rejected('Incomplete decoder case set is rejected',lambda:decoder(base,{}));valid_decoder.write_text(json.dumps(evidence))
  script.write_text('# altered code\n');rejected('Changed frozen decoder source is rejected',lambda:decoder(base,{}))
  classifier=base/'classifiers'/label/sid/'classification.json';classifier.parent.mkdir(parents=True)
  check('Missing classifier receipt is scheduled',ns['pending_classifier_work'](base,label,[sid])==[sid])
  classifier.write_text(json.dumps(dict(comparison=dict(sample=sid,caller=label))))
  check('Complete classifier receipt avoids producer rerun',ns['pending_classifier_work'](base,label,[sid])==[])
  classifier.write_text(json.dumps(dict(comparison=dict(sample='other',caller=label))))
  rejected('Classifier sample identity mismatch rejected',lambda:ns['pending_classifier_work'](base,label,[sid]))
  projection=base/'projections'/label;projection.mkdir(parents=True)
  version=lambda name:'fixture-version'
  check('Missing projection receipts schedule producer',not ns['complete_projection_cache'](projection,[sid],version))
  case=projection/'samples'/sid/'completed.json';case.parent.mkdir(parents=True);case.write_text('{}')
  overrides={'common.ROOT':str(projection/'nanomix'),'support.ROOT':str(projection/'menet'),'support.FIG4':str(projection/'nanomix'),'MEnet_device':'cpu','MEnet_scenarios':['full_native_threshold_80'],'resampling':'not run; native full projection only','Nanomix_error_rate':0.}
  identity=dict(overrides=overrides,packages={name:'fixture-version' for name in ['numpy','pandas','scipy','pysam','torch','nanomix']},raw_references_read_only=True,original_outputs_modified=False,training=False,adaptation=False,gating=False,voting=False,promotion=False)
  identity_path=projection/'analysis_identity.json';identity_path.write_text(json.dumps(identity));before=identity_path.stat().st_mtime_ns
  check('Complete projection receipts preserve verified scope',ns['complete_projection_cache'](projection,[sid],version))
  check('Projection discovery is read-only',identity_path.stat().st_mtime_ns==before)
  rejected('Changed projection environment rejected',lambda:ns['complete_projection_cache'](projection,[sid],lambda name:'different'))
  changed=json.loads(json.dumps(identity));changed['overrides']['MEnet_device']='cuda';identity_path.write_text(json.dumps(changed));rejected('Changed projection method rejected',lambda:ns['complete_projection_cache'](projection,[sid],version))
 real=[]
 if args.real_samples:
  import csv
  plan=json.loads((BASE/'inputs/full_candidate_plan.json').read_text())
  with (BASE.parent/'source_data/library_inventory.tsv').open() as f:inventory={r['sample']:r['bam'] for r in csv.DictReader(f,delimiter='\t')}
  check('Real decoder proof matches frozen source',decoder(BASE,{}))
  import importlib.metadata
  check('Real classifier receipt set avoids numerical rerun',ns['pending_classifier_work'](BASE,plan['caller_label'],plan['samples'])==[])
  check('Real projection receipt/package/path scope preserved',ns['complete_projection_cache'](BASE/'projections'/plan['caller_label'],plan['samples'],importlib.metadata.version))
  for sample in args.real_samples:
   check('Real completed count cache '+sample,complete(BASE,sample,plan['caller_label'],inventory[sample],{}));real.append(sample)
 result=dict(status='passed',checks=checks,real_samples_verified=real,wrapper=stamp(WRAPPER),frozen_count_source=stamp(BASE/'scripts/04_count_full_cpg.py'),test_script=stamp(__file__),scope='Only extracted cache-verifier functions; no full wrapper, counting, classifier inference or active workflow invoked',source_inputs_modified=False)
 dest=BASE/'source_data/count_cache_reuse_validation.json';dest.write_text(json.dumps(result,indent=2)+'\n');print('PASS',len(checks),'cache-reuse checks;',dest)
if __name__=='__main__':main()
