#!/usr/bin/env python3
"""Export dataset availability and candidate labels without promoting them to training truth."""
import collections,json,importlib
prepare=importlib.import_module("01_prepare_malignant_collection")
from pathlib import Path
from malignant_common import *

def main():
 manifest=json.loads((BASE/'download_manifest.json').read_text())
 reuse=json.loads((BASE/'reuse_manifest.json').read_text())['files']
 state={};archives={};runtime_reuse={}
 db=BASE/'collection.sqlite'
 if db.exists():
  with readonly(db) as c:
   state={r['url']:dict(r) for r in c.execute('SELECT * FROM files')}
   archives={r['url']:dict(r) for r in c.execute('SELECT * FROM archives')}
   runtime_reuse={r['url']:json.loads(r['identity_json']) for r in c.execute('SELECT * FROM reuse_sources')}
 # Existing files may have been compacted by their own collector since planning.
 old_state={};old_archives={}
 if OLD_DB.exists():
  with readonly(OLD_DB) as c:
   old_state={r['url']:dict(r) for r in c.execute("SELECT * FROM files WHERE status IN ('downloaded','archived','reused_existing')")}
   old_archives={r['url']:dict(r) for r in c.execute('SELECT * FROM archives')}
 rows=[]
 for f in reuse+manifest['files']:
  old=f.get('source_status');s=state.get(f['url'],{})
  status='reused_original' if old else s.get('status','planned')
  identity=f if old else runtime_reuse.get(f['url'],{})
  if status=='reused_original' and f['url'] in old_state:
   refreshed=prepare.existing_identity(old_state[f['url']],old_archives)
   if refreshed:identity=refreshed
  archive=archives.get(f['url'],{})
  label=f['annotations']['label']
  path=identity.get('archive_path') or identity.get('source_path') or archive.get('archive_path') or s.get('destination','')
  available=status in ['reused_original','downloaded','archived'] and bool(path) and Path(path).is_file()
  rows.append(dict(accession=f['accession'],sample=f['sample'],kind=f['kind'],bundle=f['bundle'],disease_candidate=label['disease'],
   role=label['role'],label_evidence=label['label_evidence'],model_system=label['model_system'],single_cell=label['single_cell'],
   donor=label['donor'],validation_group=label.get('validation_group',''),treatment_evidence=label['treatment_evidence'],
   purity_evidence=label['purity_evidence'],malignant_fraction_ground_truth=False,training_approved=False,
   status=status,available=available,source_bytes=identity.get('source_bytes') or s.get('bytes') or f['expected_bytes'],
   new_budget_charge=0 if status=='reused_original' else (s.get('bytes') or 0),
   url=f['url'],path=path,archive_member=identity.get('archive_member') or archive.get('member',''),
   source_sha256=identity.get('source_sha256') or s.get('sha256',''),publisher_md5=f['publisher_md5']))
 write_tsv(BASE/'dataset_availability.tsv',rows)
 bundles=collections.defaultdict(list)
 for r in rows:
  if r['kind']=='ENA_FASTQ':bundles[r['bundle']].append(r)
 summary=dict(updated_at=now(),additional_byte_ceiling=manifest['additional_byte_ceiling'],
  selected_new_payload_bytes=manifest['selected_new_payload_bytes'],planned_new_files=manifest['selected_new_files'],planned_new_studies=manifest['selected_new_studies'],
  initially_reused_files=len(reuse),initially_reused_studies=len({r['accession'] for r in reuse}),initially_reused_source_bytes=sum(r['source_bytes'] for r in reuse),
  completed_new_payload_bytes=sum(r['new_budget_charge'] for r in rows),new_file_states=dict(collections.Counter(r['status'] for r in rows if r['url'] in state)),
  raw_runs_planned=len(bundles),raw_runs_all_files_available=sum(all(f['available'] for f in files) for files in bundles.values()),
  selected_sample_labels=dict(collections.Counter({(r['accession'],r['sample']):r['disease_candidate'] for r in rows if r['status']!='reused_original'}.values())),
  malignant_fraction_ground_truth_available=False,training_approval='Requires sample, donor, treatment, genome-build and malignant-purity audit; neither study diagnosis nor a bulk tumor sample supplies a pure cell-fraction label')
 write_json(BASE/'availability_summary.json',summary)
 print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
