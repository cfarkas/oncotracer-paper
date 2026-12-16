#!/usr/bin/env python3
"""Validate complete whole-library candidate evidence without promoting it."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[1]


def write_stable(path, payload):
    """Atomically replace changed bytes; preserve timestamps for identical data."""
    path = Path(path)
    if isinstance(payload, str): payload = payload.encode('utf-8')
    if path.exists() and path.read_bytes() == payload: return False
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_bytes(payload); temporary.replace(path)
    return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    plan=json.loads((BASE/'inputs/full_candidate_plan.json').read_text())
    label=plan['caller_label'];checks=[];identities={}
    def check(name,value):
        if not bool(value):raise AssertionError(name)
        checks.append(name)
    def verify(value):
        if isinstance(value,dict):
            if 'path' in value and ('sha256' in value or 'mtime_ns' in value or 'bytes' in value):
                path=Path(value['path']);key=str(path.resolve());st=path.stat()
                for field,observed in [('bytes',st.st_size),('mtime_ns',st.st_mtime_ns)]:
                    if field in value:check(field+' '+key,observed==value[field])
                if 'sha256' in value:
                    if key not in identities or 'sha256' not in identities[key]:
                        h=hashlib.sha256()
                        with path.open('rb') as f:
                            for b in iter(lambda:f.read(8388608),b''):h.update(b)
                        identities[key]=dict(path=key,bytes=st.st_size,sha256=h.hexdigest())
                    check('sha256 '+key,identities[key]['sha256']==value['sha256'])
                else:identities.setdefault(key,dict(path=key,bytes=st.st_size,mtime_ns=st.st_mtime_ns))
            for item in value.values():verify(item)
        elif isinstance(value,list):
            for item in value:verify(item)
    subprocess.run([sys.executable,str(BASE/'scripts/09_summarize_full_candidates.py'),'--require-complete'],check=True)
    summary=json.loads((BASE/'source_data/whole_library_comparison.json').read_text())
    verify(summary)
    check('All planned whole-library evaluations complete',summary['status']=='complete' and not summary['pending'] and set(summary['completed_samples'])==set(plan['samples']))
    replay=pd.read_csv(BASE/'source_data/classifier_native_replay_all.tsv',sep='\t')
    check('Native Sturgeon and MARLIN reproduced for all19 libraries',len(replay)==19 and replay['sample'].nunique()==19 and replay.status.eq('reproduced').all() and (replay.maximum_score_difference<1e-6).all())
    check('Seven CNS and twelve blood classifier replays',replay.model.value_counts().to_dict()=={'MARLIN':12,'Sturgeon':7})
    audit_path=BASE/'classifier_identity_audit/audit.json'
    audit=json.loads(audit_path.read_text())
    # Historical absent command artifacts are disclosures, never live inputs.
    for section in ['inputs','outputs','model_assets']:verify(audit[section])
    check('Complete locked classifier identity audit',audit['status']=='passed' and audit['all_planned_candidates_complete'] and set(audit['planned_candidates'])==set(plan['samples']) and set(audit['audited_candidates'])==set(plan['samples']) and audit['native_replay_libraries']==19 and audit['all_new_candidate_commands_verified'] and audit['all_model_asset_identities_verified'])
    comparisons=pd.read_csv(BASE/'source_data/whole_library_comparison.tsv',sep='\t').set_index('sample')
    for sid in plan['samples']:
        folder=BASE/'full'/label/sid
        receipt=json.loads((folder/'completed.json').read_text());verify(receipt)
        check(sid+' unique emitted molecule subset',receipt['molecule_identity_subset_verified'] and receipt['requested_raw_molecules']==receipt['emitted_primary_records']+receipt['requested_molecules_not_emitted'])
        requested=[line for line in (folder/'original_parent_read_ids.txt').read_text().splitlines() if line]
        missing=[line for line in (folder/'requested_molecules_not_emitted.txt').read_text().splitlines() if line]
        check(sid+' original molecule identifiers reconcile',len(requested)==len(set(requested))==receipt['requested_raw_molecules'] and len(missing)==receipt['requested_molecules_not_emitted'] and set(missing)<=set(requested))
        if 'recovery' in receipt:
            audit=receipt['recovery']
            check(sid+' raw duplicate audit complete',audit['status']=='verified_identical_raw_molecules_collapsed' and audit['primary_before']-audit['primary_after']==audit['duplicates_removed'] and audit['primary_after']==receipt['emitted_primary_records'])
            for rid,copies in audit['raw_signals'].items():
                check(sid+' identical duplicate raw signal '+rid,len(copies)>=2 and all(copy['identity']==copies[0]['identity'] for copy in copies))
        totals={};chrom_arrays={}
        for arm in ['original','candidate']:
            counted=json.loads((folder/'full_cpg_counts'/arm/'counting.json').read_text());verify(counted)
            n_sites=n_calls=n_methylated=0;chrom_arrays[arm]={}
            for chrom in ['chr'+str(i) for i in range(1,23)]:
                with np.load(folder/'full_cpg_counts'/arm/(chrom+'.npz')) as data:
                    pos=data['position_0based'];n=data['n80'];m=data['m80']
                    check(sid+' '+arm+' '+chrom+' unique sorted positions',len(pos)==len(n)==len(m) and (np.diff(pos)>0).all() and (pos>=0).all())
                    check(sid+' '+arm+' '+chrom+' observed counts',((n>0)&(m>=0)&(m<=n)).all())
                    n_sites+=len(pos);n_calls+=int(n.sum());n_methylated+=int(m.sum());chrom_arrays[arm][chrom]=pos.copy()
            check(sid+' '+arm+' CpG/call totals reconcile',n_sites==counted['summary']['distinct_confident_CpGs'] and n_calls==counted['summary']['confident_read_CpG_calls'])
            totals[arm]=n_sites
        shared=sum(len(np.intersect1d(chrom_arrays['original'][c],chrom_arrays['candidate'][c],assume_unique=True)) for c in chrom_arrays['original'])
        row=comparisons.loc[sid]
        check(sid+' complete shared/gained/lost CpGs',shared==row.shared_CpGs and totals['candidate']-shared==row.gained_CpGs and totals['original']-shared==row.lost_CpGs and totals['candidate']-totals['original']==row.net_CpGs)
        classification=json.loads((BASE/'classifiers'/label/sid/'classification.json').read_text());verify(classification)
        check(sid+' classifier source agrees with original replay',classification['comparison']['original_top_class']==replay.set_index('sample').loc[sid,'top_class'] and classification['comparison']['original_covered_probes']==replay.set_index('sample').loc[sid,'covered_probes'])
        check(sid+' no unsupported improvement claim',not classification['comparison']['independent_diagnostic_accuracy_established'] and not classification['comparison']['promoted'])
    validator=BASE/'projections'/label/'validate_projection_outputs.py'
    subprocess.run([sys.executable,str(validator),'--require-complete'],check=True)
    projection=json.loads((validator.parent/'validation.json').read_text())
    check('All full-library native projections validated',projection['status']=='passed' and projection['all_planned_samples_complete'])
    report=dict(status='passed',checks=len(checks),results=checks,verified_unique_files=len(identities),
        samples=plan['samples'],diagnostic_accuracy_validated=False,cell_fraction_accuracy_validated=False,
        classifier_identity_audit=str(audit_path),original_outputs_modified=False,scope='Whole-library source identities, observed counts, classifier replays and isolated native reference projections')
    write_stable(BASE/'source_data/full_candidate_validation.json',json.dumps(report,indent=2)+'\n')
    print('PASS:',len(checks),'full-candidate checks;',len(identities),'unique file identities')

if __name__=='__main__':main()
