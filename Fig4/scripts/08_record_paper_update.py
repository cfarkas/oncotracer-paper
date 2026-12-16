#!/usr/bin/env python3
"""Record the completed methylation update and the paper figures it affects."""
import datetime
import json
from pathlib import Path
from publication_sources import identity,resolve_sources,resolve_reference_benchmark

PAPER=Path(__file__).resolve().parents[2]


def main():
    _,callset=resolve_sources(PAPER)
    reference,source=resolve_reference_benchmark(PAPER,require_complete=True)
    calling=PAPER/'Fig4/cpg_calling'
    if (calling/'inputs/full_candidate_plan.json').exists():
        completed=json.loads((calling/'source_data/full_candidate_validation.json').read_text())
        assessment=json.loads((calling/'source_data/publication_callset_assessment.json').read_text())
        if completed['status']!='passed':raise ValueError('Whole-library calling validation is incomplete')
        if assessment['status']=='eligible_for_technical_update' and not callset['selected']:
            raise ValueError('The supported calling update has not completed its reference comparison and figure selection')
    validations=[];artifacts=[]
    for folder,stem in [('Fig1','Figure_1'),('Fig4','Figure_4'),('Supp3','Supplementary_Figure_3')]:
        path=PAPER/folder/'provenance/validation.json'
        report=json.loads(path.read_text())
        if report['status']!='passed':raise ValueError('Figure validation incomplete: '+folder)
        validations.append(identity(path))
        for ext in ['pdf','svg','png']:artifacts.append(identity(PAPER/folder/(stem+'.'+ext)))
    supplement4 = PAPER/'Supp4'
    artifacts.extend(identity(supplement4/name) for name in ('Supplementary_Figure_4.pdf','Supplementary_Figure_4.svg',
                     'Supplementary_Figure_4.png','Supplementary_Table_Figure_S4.csv','legends/Supplementary_Figure_4_caption.txt'))
    f1=json.loads((PAPER/'Fig1/provenance/figure.json').read_text())
    f4=json.loads((PAPER/'Fig4/provenance/rendering.json').read_text())
    supp=json.loads((PAPER/'Supp3/provenance/rendering.json').read_text())
    display=json.loads((PAPER/'Fig4/provenance/blood_model_display.json').read_text())
    shown={item['sha256'] for item in display['inputs']
           if item['path'].endswith('/patients.npz')}
    if f1['methylation_callset']!=callset or f4['methylation_callset']!=callset or supp['patient_inputs']['sha256'] not in shown:
        raise ValueError('The paper mixes original and selected methylation inputs')
    independent=[]
    for folder in ['Fig2','Fig3','Supp1','Supp2']:
        files=[];hits=[]
        for path in sorted((PAPER/folder/'scripts').rglob('*')):
            if path.is_file() and path.suffix in {'.py','.sh','.R'} and '__pycache__' not in path.parts:
                content=path.read_text().lower()
                if any(word in content for word in ['methylation','sturgeon','marlin']):hits.append(str(path))
                files.append(identity(path))
        if hits:raise ValueError('Review additional methylation dependencies before reporting completion: '+', '.join(hits))
        independent.append(dict(figure=folder,reviewed_scripts=files,
            reason='These figures use CNA, variant, fusion or histology evidence independently of the methylation estimator.'))
    artifacts += [identity(PAPER/'Fig4/Supplementary_Table_Figure_4.csv'),identity(PAPER/'Supp3/Supplementary_Table_Figure_S3.csv')]
    coverage_audit=calling/'classifier_coverage_audit/all_eight'
    if (calling/'inputs/full_candidate_plan.json').exists():
        plan=json.loads((calling/'inputs/full_candidate_plan.json').read_text())
        audit=json.loads((coverage_audit/'workflow.json').read_text())
        if (audit['status']!='completed_descriptive_audit' or not audit['all_planned_samples_complete']
                or set(audit['audited_samples'])!=set(plan['samples'])):
            raise ValueError('Complete descriptive classifier-coverage audit is missing')
        artifacts.extend(identity(path) for path in [
            PAPER/'Fig4/Supplementary_Table_Figure_4_calling.csv',
            coverage_audit/'report.txt',coverage_audit/'report.json',coverage_audit/'workflow.json'])
    review_label=callset['caller_label'] if callset['selected'] else 'original_caller'
    review_path=reference/'arithmetic_review.json'
    review=json.loads(review_path.read_text())
    if (review['status']!='passed_independent_arithmetic_review'
            or Path(review['benchmark_root']).resolve()!=reference.resolve()
            or review['validation_sha256']!=identity(reference/'validation.json')['sha256']):
        raise ValueError('Independent reference-result arithmetic review is missing or stale')
    artifacts.append(identity(review_path))
    artifacts.extend(identity(PAPER/'Fig4'/p) for p in ['read_attention/cohort_policy.json','read_attention/source_data/decision.json',
        'read_attention/source_data/cohort_assignments.tsv','read_attention/source_data/blood_clinical_consensus.tsv','cns_fine/source_data/nnls_selection.json',
        'constrained_benchmark/method_scores.tsv','constrained_benchmark/comparison.json','constrained_benchmark/protocol.json'])
    report=dict(status='complete',completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        methylation_callset=callset,reference_comparison=str(reference),
        refreshed_figures=['Fig1','Fig4','Supp3','Supp4'],unaffected_figures=independent,
        biological_accuracy_validated=False,diagnostic_improvement_established=False,
        validations=validations,artifacts=artifacts,script=identity(__file__))
    if callset.get('clinical_additions'):
        report['figures_independent_of_methylation_method']=report.pop('unaffected_figures')
        report['new_sequencing_samples']=callset['clinical_additions']
        report['cohort_update_record']=str(PAPER/'run_settings/ont_nov2026_pool/state/paper_complete.json')
    target=PAPER/'Fig4/provenance/paper_methylation_update.json'
    temporary=target.with_suffix('.tmp')
    temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(target)
    if display.get('kind') == 'blood_strategy_benchmark_v1':
        from blood_strategy_publication import record_publication
        record_publication(Path(display['experiment']))
    print('Recorded completed methylation update for Figure1, Figure4 and Supplementary Figures 3 and 4')


if __name__=='__main__':main()
