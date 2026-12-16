#!/usr/bin/env python3
"""Register the audited CpG-only runs while retaining verified non-CNS MARLIN jobs."""
import json
from pathlib import Path
from paper_data import PAPER,DATA,read_table,write_json,sha,paper_cohort
from model_scope import marlin_eligible,sturgeon_eligible

def main():
 root=PAPER/'analyses/Fig1/methylation';p=root/'run_plan.json'
 old=json.loads(p.read_text());cns=json.loads((PAPER/'analyses/Fig1/cns_corrected/run_plan.json').read_text())
 meta=[r for r in read_table(DATA/'library_metadata.tsv') if r['sample'] not in paper_cohort.completed(PAPER)];marlin_ids={r['library_id'] for r in meta if marlin_eligible(r)};cns_ids={r['library_id'] for r in meta if sturgeon_eligible(r)}
 marlin=[j for j in old['commands'] if j['model']=='MARLIN' and j['library_id'] in marlin_ids]
 new=[j for j in cns['commands'] if j['library_id'] in cns_ids]
 if {j['library_id'] for j in marlin}!=marlin_ids or {j['library_id'] for j in new}!=cns_ids:raise ValueError('The combined plan must account for every included model-eligible library')
 for j in marlin+new:
  dest=Path(j['output']);p=dest/'completed.json'
  if not p.exists():p=dest/'qc_skipped.json'
  receipt=json.loads(p.read_text())
  if receipt['fingerprint']!=j['fingerprint']:raise ValueError('Changed run identity: '+j['library_id'])
  for item in receipt.get('prediction_files',[]):
   if sha(item['path'])!=item['sha256']:raise ValueError('Changed model output: '+j['library_id'])
  if j['model']=='Sturgeon' and j['fingerprint'].get('preprocessing_policy')!='hg38_reference_CpG_only_modkit_h_plus_m_v1':raise ValueError('Unsafe unrestricted CNS run')
 old.update(commands=marlin+new,CNS_preprocessing_policy=cns['policy'],CNS_correction_source=str(PAPER/'analyses/Fig1/cns_corrected/run_plan.json'))
 write_json(root/'run_plan.json',old)
 print(f'Combined verified runs: {len(marlin)} non-CNS MARLIN and {len(new)} CpG-only CNS Sturgeon assessments.')
if __name__=='__main__':main()
