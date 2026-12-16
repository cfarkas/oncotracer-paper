"""Audit the expanded benchmark without altering original Nanomix evidence."""
import collections, subprocess, sys
import numpy as np
import pysam
from benchmark_common import *
from summarize_methylome_benchmark import POLICY, LINEAGES
from single_cell_integration import combined_atlases

def main():
 checks=[]
 def check(label,value):
  checks.append(dict(check=label,passed=bool(value)))
  if not value:raise AssertionError(label)
 receipt=load_json(BENCH/'provenance/summary.json')
 check('No biological accuracy or patient-label training claim',not receipt['biological_accuracy_validated'] and not receipt['patient_label_training'])
 for item in [receipt[k] for k in ['script','reference_manifest','reference_dependencies','original_baseline','R_versions','method_registry']]+receipt['receipts']+receipt['outputs']+receipt.get('single_cell_manifests',[]):
  check('Current result '+item['path'],sha(item['path'])==item['sha256'])
 resources=load_json(ROOT/'inputs/methylome_resources.json')
 from gather_methylome_data import verify
 for a in resources['artifacts']:
  h=verify(ROOT/'raw_data/methylome_atlases'/a['path'],a);check('Verified resource '+a['id'],bool(h['sha256']))
 atlases=combined_atlases();samples=read_tsv(ROOT/'source_data/library_inventory.tsv')
 expected={(s['sample'],a['id']) for s in samples for a in atlases if a['domain'] in (s['domain'],'pan_tissue')}
 check('Every compatible reference/sample pair attempted',len(expected)==receipt['sample_reference_jobs'])
 with pysam.FastaFile(str(REFERENCE)) as fa:
  for a in atlases:
   rows=read_tsv(a['path']);A=np.array([[float(r[c]) for c in a['cells']] for r in rows]);coords=[(r['chrom'],int(r['start'])) for r in rows]
   check(a['id']+' bounded finite methylation matrix',np.isfinite(A).all() and ((A>=0)&(A<=1)).all())
   check(a['id']+' nonduplicated genomic markers',len(set(coords))==len(coords))
   check(a['id']+' hg38 reference CpGs',all(fa.fetch(c,p,p+2).upper()=='CG' for c,p in coords))
 for s in samples:
  ar=load_json(BENCH/'cache'/s['sample']/'array_extraction.json')
  check(s['sample']+' original ONT BAM identity unchanged',stamp(s['bam'],False)==ar['inputs']['bam'])
  check(s['sample']+' extraction code current',sha(ROOT/'scripts/extract_methylome_markers.py')==ar['inputs']['script_sha256'])
  check(s['sample']+' extraction targets current',sha(BENCH/'inputs/array_markers.bed')==ar['inputs']['bed_sha256'])
  check(s['sample']+' array count checksum',sha(ar['output']['path'])==ar['output']['sha256'])
 for sid,aid in sorted(expected):
  d=BENCH/'cache'/sid/aid;r=load_json(d/'fits.json');z=np.load(d/'predictions.npz');P=z['fractions']
  check(sid+' '+aid+' finite complete fits or wholly missing fits',np.all(np.isfinite(P).all(axis=-1)|np.isnan(P).all(axis=-1)))
  good=np.isfinite(P).all(axis=-1);Q=P[good]
  check(sid+' '+aid+' nonnegative unit-sum mixtures',np.all(Q>=-1e-9) and np.allclose(Q.sum(axis=-1),1,atol=1e-7))
  counts=np.load(d/'scenario_counts.npz');M,N=counts['methylated'],counts['total']
  check(sid+' '+aid+' valid native methylated and total counts',np.all(M>=0) and np.all(M<=N) and np.equal(M,np.round(M)).all() and np.equal(N,np.round(N)).all())
  check(sid+' '+aid+' current runner and adapters',r['inputs']['script_sha256']==sha(ROOT/'scripts/benchmark_methylomes.py') and r['inputs']['models_sha256']==sha(ROOT/'scripts/benchmark_models.py') and r['inputs']['R_adapter_sha256']==sha(ROOT/'scripts/benchmark_r_methods.R'))
  check(sid+' '+aid+' predictions and counts unchanged',r['output']['sha256']==sha(d/'predictions.npz') and r['counts']['sha256']==sha(d/'scenario_counts.npz'))
  check(sid+' '+aid+' current policy',all(r['inputs']['policy'].get(k)==v for k,v in POLICY.items() if k!='voting_enabled'))
  if 'execution_runner' in r:
   check(sid+' '+aid+' parallel executor identity',sha(r['execution_runner']['path'])==r['execution_runner']['sha256'])
   batches=[]
   for shard in r['R_batches']:
    check(sid+' '+aid+' R batch receipt',sha(shard['path'])==shard['sha256'])
    sr=load_json(shard['path']);batches.extend(range(sr['start'],sr['stop']))
    for key in ['job','output','native_adapter']:check(sid+' '+aid+' R batch '+key,sha(sr[key]['path'])==sr[key]['sha256'])
    check(sid+' '+aid+' original serial R seed preserved',load_json(sr['job']['path'])['seed']==POLICY['seed']+sr['start'])
   check(sid+' '+aid+' every R scenario exactly once',sorted(batches)==list(range(r['scenarios'])))
  if r['qc']['evidence_gate_passed']:
   check(sid+' '+aid+' full uncertainty and recovery scenarios',P.shape[1]==168 and counts['truth'].shape[0]==40 and np.allclose(counts['truth'].sum(axis=-1),1))
  else:check(sid+' '+aid+' sparse diagnostic not assigned bootstrap support',P.shape[1]==3)
 lineages=read_tsv(BENCH/'source_data/nanomix_lineages.tsv');display=read_tsv(BENCH/'source_data/reportable_cell_types.tsv')
 parent={(r['sample'],r['lineage']):float(r['fraction']) for r in lineages if r['display']=='True'}
 byparent=collections.defaultdict(float)
 for r in display:
  if r['display']=='True':byparent[r['sample'],r['parent']]+=float(r['fraction'])
 check('Every lineage accounted for',set(parent)==set(byparent))
 for k in parent:check(str(k)+' subtype contributions exactly conserve Nanomix lineage',abs(parent[k]-byparent[k])<1e-9)
 check('No sparse LocalStudyf765fb1f1cd3b797 composition displayed',all(r['display']=='False' and r['fraction']=='' for r in display if r['sample']=='LocalStudy82fd026e552a04d5'))
 candidates=read_tsv(BENCH/'source_data/candidate_partitions.tsv')
 check('Voting removed from active inference',receipt['voting_enabled'] is False and not (BENCH/'source_data/consensus_votes.tsv').exists() and not (BENCH/'source_data/consensus_partitions.tsv').exists())
 check('Method candidates do not supply accepted labels',all(r['accepted_cell_type']=='False' for r in candidates) and all(r['resolution']=='lineage_only' for r in display))
 check('No MEnet fine labels silently promoted',all(r['menet_detail_display_eligible']=='False' for r in read_tsv(ROOT/'source_data/menet_comparison.tsv')))
 for p in (PAPER/'Supp3/raw_data/nanomix_baseline').glob('*.tsv'):
  check('Frozen Nanomix baseline unchanged '+p.name,sha(p)==sha(ROOT/'source_data'/p.name))
 parity=load_json(BENCH/'provenance/parallel_parity.json')
 check('Serial and parallel native fit parity',parity['status']=='passed' and parity['native_fits']==10 and parity['maximum_fraction_difference']<1e-10)
 check('Validated parallel code current',sha(parity['execution_runner']['path'])==parity['execution_runner']['sha256'])
 with (BENCH/'logs/tests.log').open('w') as log:
  run=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(BENCH/'tests'),'-v'],stdout=log,stderr=subprocess.STDOUT)
 check('Resource, evidence and native adapter tests pass',run.returncode==0)
 write_json(BENCH/'provenance/validation.json',dict(status='passed',completed_at=now(),checks=len(checks),results=checks,script=stamp(__file__),biological_accuracy_validated=False,summary=stamp(BENCH/'provenance/summary.json'),voting_enabled=False))
 print('PASS:',len(checks),'expanded benchmark checks;',len(expected),'reference/sample pairs; all 19 ONT libraries',flush=True)
if __name__=='__main__':main()
