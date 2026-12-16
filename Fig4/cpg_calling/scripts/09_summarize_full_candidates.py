#!/usr/bin/env python3
"""Consolidate audited full-caller, classifier and reference-projection comparisons.

No publication source is changed. Counts are obtained from completed per-sample
receipts, never from a partially written watcher-level aggregate table.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
FIG4 = BASE.parent


def stamp(path):
    path = Path(path).resolve(); h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8388608), b''): h.update(b)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=h.hexdigest())


def write_stable(path, payload):
    """Atomically replace changed bytes; preserve timestamps for identical data."""
    path = Path(path)
    if isinstance(payload, str): payload = payload.encode('utf-8')
    if path.exists() and path.read_bytes() == payload: return False
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_bytes(payload); temporary.replace(path)
    return True


def write_table(frame, path, sep='\t', encoding='utf-8'):
    return write_stable(path, frame.to_csv(sep=sep, index=False).encode(encoding))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--require-complete', action='store_true')
    args = p.parse_args()
    plan_path = BASE/'inputs/full_candidate_plan.json'
    plan = json.loads(plan_path.read_text()); label = plan['caller_label']
    inventory = pd.read_csv(FIG4/'source_data/library_inventory.tsv',sep='\t').set_index('sample')
    sources = [plan_path]; rows = []; pending = []; coverage = []; classifiers = []
    for sid in plan['samples']:
        full = BASE/'full'/label/sid
        calls = full/'completed.json'
        counts = full/'full_cpg_counts/comparison.json'
        classifier = BASE/'classifiers'/label/sid/'classification.json'
        projection = BASE/'projections'/label/'samples'/sid/'completed.json'
        required = [calls,counts,classifier,projection]
        missing = [str(path.relative_to(BASE)) for path in required if not path.exists()]
        if missing:
            pending.append(dict(sample=sid,missing=missing)); continue
        sources.extend(required)
        call = json.loads(calls.read_text()); count = json.loads(counts.read_text())
        classification = json.loads(classifier.read_text())['comparison']
        projected = json.loads(projection.read_text())
        if call['status']!='completed_candidate_not_promoted' or projected['status']!='complete_exploratory_native_projections_not_promoted':
            raise ValueError('Unexpected completion status: '+sid)
        if count['sample']!=sid or classification['sample']!=sid:
            raise ValueError('Sample linkage mismatch: '+sid)
        if count['gained_CpGs']+count['shared_CpGs']!=count['candidate_confident_CpGs'] or count['lost_CpGs']+count['shared_CpGs']!=count['original_confident_CpGs']:
            raise ValueError('Whole-genome CpG gain/loss mismatch: '+sid)
        fraction_path=projection.parent/'fractions_comparison.tsv'
        projection_path=projection.parent/'projection_comparison.tsv'
        sources.extend([fraction_path,projection_path])
        fractions=pd.read_csv(fraction_path,sep='\t')
        changes=pd.read_csv(projection_path,sep='\t')
        primary_atlas=fractions[(fractions.method=='Nanomix_LLSE') & fractions.primary_atlas.astype(str).str.lower().eq('true')].atlas.unique()
        if len(primary_atlas)!=1:raise ValueError('Ambiguous native primary atlas: '+sid)
        nm=changes[(changes.method=='Nanomix_LLSE')&(changes.atlas==primary_atlas[0])].iloc[0]
        me=changes[changes.method=='MEnet'].iloc[0]
        def change(prefix, record):
            a=int(record.original_observed_features); b=int(record.candidate_observed_features)
            return {prefix+'_original_features':a,prefix+'_candidate_features':b,
                    prefix+'_feature_change_percent':100*(b/a-1) if a else np.nan,
                    prefix+'_largest_fraction_change_pp':float(record.largest_fraction_change_pp),
                    prefix+'_total_variation':float(record.total_variation)}
        row=dict(**count,domain=inventory.loc[sid,'domain'],
            requested_original_parent_molecules=call['requested_raw_molecules'],
            candidate_unique_molecules=call['emitted_primary_records'],
            requested_molecules_not_emitted=call['requested_molecules_not_emitted'],
            identical_raw_molecule_copies_removed=call.get('recovery',{}).get('duplicates_removed',0),
            **{key:value for key,value in classification.items() if key not in ['sample','caller','scope']},
            nanomix_primary_atlas=primary_atlas[0],**change('nanomix',nm),**change('MEnet',me),
            MEnet_original_CpGs=int(me.original_observed_CpGs),MEnet_candidate_CpGs=int(me.candidate_observed_CpGs),
            independent_cell_fraction_accuracy_established=False)
        rows.append(row);coverage.append(count);classifiers.append(classification)
    if args.require_complete and pending:
        raise RuntimeError('Incomplete planned full evaluations: '+', '.join(r['sample'] for r in pending))
    if not rows:raise RuntimeError('No complete whole-library evaluation')
    frame=pd.DataFrame(rows)
    source_data=BASE/'source_data';source_data.mkdir(exist_ok=True)
    target=source_data/'whole_library_comparison.tsv';write_table(frame,target)
    csv_path=FIG4/'Supplementary_Table_Figure_4_calling.csv';write_table(frame,csv_path,sep=',',encoding='utf-8-sig')
    write_table(pd.DataFrame(coverage),BASE/'full'/label/'full_cpg_comparison.tsv')
    write_table(pd.DataFrame(classifiers),BASE/'classifiers'/label/'classifier_comparison.tsv')
    patient=frame.copy();patient['patient']=patient['sample'].replace({'LocalStudy64b2f616913a1491':'LocalStudy2b1655ada856ede9','LocalStudyedcb7f25ddedac4a':'LocalStudy2b1655ada856ede9'})
    metrics=['percent_change','probe_change_percent','nanomix_feature_change_percent','MEnet_feature_change_percent']
    patient=patient.groupby('patient')[metrics].mean()
    summary=dict(status='complete' if not pending else 'partial',caller=label,
        completed_samples=frame['sample'].tolist(),pending=pending,
        n_original_HAC_libraries=len(frame),n_patient_groups=len(patient),
        patient_weighted_median_changes_percent={key:float(patient[key].median()) for key in metrics},
        n_changed_classifier_top_labels=int(frame.top_class_changed.sum()),
        n_gaining_whole_genome_CpGs=int(frame.net_CpGs.gt(0).sum()),
        n_gaining_classifier_probes=int(frame.additional_covered_probes.gt(0).sum()),
        n_gaining_primary_Nanomix_markers=int(frame.nanomix_feature_change_percent.gt(0).sum()),
        n_gaining_MEnet_regions=int(frame.MEnet_feature_change_percent.gt(0).sum()),
        diagnostic_accuracy_validated=False,cell_fraction_accuracy_validated=False,
        no_automated_promotion=True,original_BAMs_modified=False,
        missing_molecules_interpretation='Requested original parent IDs not emitted include quality-filtered or unavailable raw signals; not all are missing POD5.',
        duplicate_policy='Only audited identical ADC molecules and call/alignment sets may be collapsed; original and pre-collapse candidate files preserved.',
        script=stamp(__file__),inputs=[stamp(path) for path in sorted(set(sources))],
        outputs=[stamp(target),stamp(csv_path)],
        note='Whole-library count, feature breadth and classifier score are separate outcomes. A score increase alone is not evidence of diagnostic improvement.')
    write_stable(source_data/'whole_library_comparison.json',json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['inputs','outputs','script']},indent=2))

if __name__=='__main__':main()
