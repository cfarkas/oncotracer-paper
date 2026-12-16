#!/usr/bin/env python3
"""Assess complete calling evidence; explicitly record an accepted update.

Default execution writes an assessment only. --accept additionally requires a
validated complete overlay and the matched selected-caller reference experiment.
Selection applies to every original HAC library, independent of class scores.
"""
import argparse
import datetime
import importlib.util
import hashlib
import json
from pathlib import Path
import pandas as pd

BASE=Path(__file__).resolve().parents[1]
FIG4=BASE.parent
spec=importlib.util.spec_from_file_location('publication_sources',FIG4/'scripts/publication_sources.py')
sources=importlib.util.module_from_spec(spec);spec.loader.exec_module(sources)


def load(path):return json.loads(Path(path).read_text())


def save(path,value):
    path=Path(path)
    if path.exists():
        previous=load(path)
        if {k:v for k,v in previous.items() if k!='created_utc'}=={k:v for k,v in value.items() if k!='created_utc'}:
            return previous
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)
    return value


def assess():
    paths=dict(candidate_plan=BASE/'inputs/full_candidate_plan.json',
        selection_policy=BASE/'inputs/decision_policy.json',
        full_validation=BASE/'source_data/full_candidate_validation.json',
        whole_library_summary=BASE/'source_data/whole_library_comparison.json',
        whole_library_table=BASE/'source_data/whole_library_comparison.tsv',
        pilot_statistics=BASE/'source_data/extended_caller_site_yield_statistics.tsv',
        public_accuracy=BASE/'raw_data/public_validation/control_accuracy.tsv',
        public_paired=BASE/'raw_data/public_validation/control_paired_bootstrap_total_modified.tsv',
        classifier_identity=BASE/'classifier_identity_audit/audit.json')
    missing=[str(p) for p in paths.values() if not p.is_file()]
    if missing:raise ValueError('Complete technical evidence is required: '+', '.join(missing))
    plan=load(paths['candidate_plan']);policy=load(paths['selection_policy'])
    validation=load(paths['full_validation']);whole=load(paths['whole_library_summary'])
    audit=load(paths['classifier_identity']);expected=set(plan['samples'])
    if len(expected)!=8 or plan['caller_label']!='dorado_sup52_cpg_v2':raise ValueError('Unexpected candidate plan')
    if validation['status']!='passed' or set(validation['samples'])!=expected:raise ValueError('Full validation incomplete')
    if whole['status']!='complete' or whole['pending'] or set(whole['completed_samples'])!=expected:raise ValueError('Whole-library comparison incomplete')
    if audit['status']!='passed' or not audit['all_planned_candidates_complete']:raise ValueError('Classifier identity audit incomplete')
    for item in whole['inputs']+whole['outputs']+[whole['script']]+audit['inputs']+audit['outputs']:sources.verify(item)
    if set(audit['audited_candidates'])!=expected or audit['native_replay_libraries']!=19 or not audit['all_new_candidate_commands_verified'] or not audit['all_model_asset_identities_verified']:
        raise ValueError('Incomplete classifier asset/command evidence')
    if policy['status']!='frozen_before_public_control_results':raise ValueError('Missing frozen caller policy')
    for item in plan['sources']:
        if hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError('Evidence changed from the frozen candidate plan: '+item['path'])
    pilot=pd.read_csv(paths['pilot_statistics'],sep='\t')
    pilot=pilot[(pilot.domain=='HAC all-context')&(pilot.arm=='dorado_sup')]
    if len(pilot)!=1:raise ValueError('Ambiguous original-HAC pilot comparison')
    pilot=pilot.iloc[0]
    accuracy=pd.read_csv(paths['public_accuracy'],sep='\t')
    default=accuracy[(accuracy.target=='total_modified')&(accuracy.comparison=='common_read_CpGs')&(accuracy.policy=='frozen_default_confidence')]
    candidate=default[default.method=='Dorado SUPv5.2 CpGv2']
    if len(candidate)!=1 or len(default)!=5:raise ValueError('Incomplete independent-control endpoint')
    candidate=candidate.iloc[0];best=default.loc[default.balanced_error_rate.idxmin()]
    paired=pd.read_csv(paths['public_paired'],sep='\t')
    row=paired[(paired.method==best.method)&(paired.reference_method==candidate.method)&(paired.policy=='frozen_default_confidence')]
    if len(row)!=1:raise ValueError('Missing paired control difference')
    row=row.iloc[0]
    difference=-float(row.paired_balanced_error_difference)
    ci=[-float(row.read_cluster_bootstrap_CI95_high),-float(row.read_cluster_bootstrap_CI95_low)]
    margin=float(plan['noninferiority_margin_pp'])/100
    whole_gain=float(whole['patient_weighted_median_changes_percent']['percent_change'])
    gates=dict(frozen_pilot_median_gain_at_least_5_percent=float(pilot.median_relative_site_change_percent)>=5,
        frozen_control_default_error_within_1pp=ci[1]<=margin,
        complete_whole_library_evidence=True,locked_classifier_assets_verified=True,
        positive_whole_library_patient_median_gain=whole_gain>0)
    report=dict(status='eligible_for_technical_update' if all(gates.values()) else 'retain_original_calls',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),caller_label=plan['caller_label'],
        samples_recalled=plan['samples'],gates=gates,
        pilot_patient_median_gain_percent=float(pilot.median_relative_site_change_percent),
        pilot_unadjusted_p=float(pilot.p_two_sided_exact_signflip),pilot_patient_groups=int(pilot.patient_groups),
        control_best_default_method=str(best.method),control_candidate_minus_best_BER_pp=100*difference,
        control_difference_read_bootstrap_CI95_pp=[100*x for x in ci],control_margin_pp=100*margin,
        control_candidate_false_positive_percent=100*float(candidate.false_positive_rate),
        control_candidate_false_negative_percent=100*float(candidate.false_negative_rate),
        control_candidate_retained_percent=100*float(candidate.retained_fraction),
        whole_library_patient_median_gain_percent=whole_gain,
        whole_library_classifier_probe_median_change_percent=whole['patient_weighted_median_changes_percent']['probe_change_percent'],
        n_libraries_gaining_CpGs=whole['n_gaining_whole_genome_CpGs'],
        n_libraries_gaining_classifier_probes=whole['n_gaining_classifier_probes'],
        n_changed_classifier_top_labels=whole['n_changed_classifier_top_labels'],
        clinical_diagnoses_or_score_changes_used_for_selection=False,
        diagnostic_accuracy_validated=False,cell_fraction_accuracy_validated=False,
        decision_scope='Technical CpG-calling update for all original HAC libraries; native reference models retained.',
        qualifications=[
            'All eight original HAC libraries follow the recorded candidate plan. No sample is chosen by its resulting label or confidence.',
            'Independent-control bound applies only at the frozen default confidence, to one bacterial preparation per condition. It does not establish human, CNS 5hmC or diagnostic accuracy.',
            'Positive whole-library median yield confirms a technical gain; it is not a preregistered clinical accuracy endpoint. Losses and classifier-probe changes remain reported.',
            'Conditional normal-reference tests do not validate malignant fractions. Joint adaptation adds zero measured CpGs.'],
        source_files={key:sources.identity(path) for key,path in paths.items()},script=sources.identity(__file__))
    report_path=BASE/'source_data/publication_callset_assessment.json'
    if (BASE/'inputs/publication_selection.json').exists():
        sources.resolve_sources(FIG4.parent)
        previous=load(report_path)
        if {k:v for k,v in previous.items() if k!='created_utc'}!={k:v for k,v in report.items() if k!='created_utc'}:
            raise ValueError('An accepted technical assessment changed; create an explicit new version')
    return save(report_path,report)


def accept(report):
    if report['status']!='eligible_for_technical_update':raise ValueError('Technical update did not satisfy its recorded criteria')
    label=report['caller_label'];root=FIG4/'reference_refinement/caller_versions'/label
    api=load(root/'integration.json');complete=load(root/api['completion']['receipt'])
    sources.verify_reference_results(root,api)
    for domain in api['domains'].values():
        table=pd.read_csv(root/domain['heldout_predictions'],sep='\t')
        if len(table)!=domain['expected_all_prediction_rows'] or not table.new_measured_CpGs_added.eq(0).all():
            raise ValueError('Incomplete or invalid selected-caller reference rows')
    overlay=BASE/'publication_overlay'/label/'manifest.json'
    checked=load(BASE/'publication_overlay_checks/validation.json')
    current=sources.identity(overlay)
    if checked['status']!='passed' or any(checked['manifest'][k]!=v for k,v in current.items()):raise ValueError('Overlay validation does not match the current manifest')
    decision=dict(status='accepted_standardized_methylation_calls',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        caller_label=label,samples_recalled=report['samples_recalled'],
        diagnostic_accuracy_validated=False,cell_fraction_accuracy_validated=False,
        scope=report['decision_scope'],selection_independent_of_classifier_scores=True,
        assessment=sources.identity(BASE/'source_data/publication_callset_assessment.json'),
        overlay_manifest=current,overlay_validation=sources.identity(BASE/'publication_overlay_checks/validation.json'),
        reference_benchmark_root=str(root.resolve()),reference_integration=sources.identity(root/'integration.json'),
        reference_validation=sources.identity(root/api['completion']['receipt']),
        classifier_identity=report['source_files']['classifier_identity'],
        **{key:report['source_files'][key] for key in ['full_validation','whole_library_summary','selection_policy','candidate_plan']})
    # Validate every status, cross-link and live output before publishing the pointer.
    sources.resolve_sources(FIG4.parent,proposed_decision=decision)
    path=BASE/'inputs/publication_selection.json'
    if path.exists():
        existing=load(path)
        for key,value in decision.items():
            if key!='created_utc' and existing.get(key)!=value:raise ValueError('Existing accepted callset differs; use a new version')
    else:save(path,decision)
    sources.resolve_sources(FIG4.parent)
    print('Accepted the complete technical callset; no biological accuracy claim or reference-model promotion.')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--accept',action='store_true');args=parser.parse_args()
    report=assess()
    print(json.dumps({k:v for k,v in report.items() if k not in ['source_files','script']},indent=2))
    if args.accept:accept(report)


if __name__=='__main__':main()
