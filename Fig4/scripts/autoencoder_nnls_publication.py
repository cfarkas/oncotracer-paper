"""Transactional adoption of a measured-data NNLS feature-selection experiment."""
import json
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
from common import ROOT, now, load_json, read_tsv, write_tsv, write_json, stamp
sys.path.insert(0,str(ROOT/'blood_menet/scripts'))
import autoencoder_nnls_experiment as engine
from autoencoder_nnls_training import display_identity
from refined_common import verify
KIND=engine.KIND


def checked_decision(folder):
    import pandas as pd
    config,receipt=engine.verify_completed(folder)
    report=load_json(folder/'report_complete.json')
    for item in report['artifacts']:verify(item)
    saved=load_json(folder/'promotion_decision.json')
    fresh,support=engine.paired_decision(pd.read_csv(folder/'source_data/heldout_mixtures.tsv',sep='\t'),
        pd.read_csv(folder/'source_data/heldout_cell_types.tsv',sep='\t'),
        pd.read_csv(folder/'source_data/patient_projections.tsv',sep='\t'),config['settings']['error'],config['settings']['false_positive'])
    if saved['gates']!=fresh['gates'] or saved['eligible']!=fresh['eligible'] or saved['policy']!=engine.POLICY:
        raise ValueError('Saved promotion decision differs from recalculated evidence')
    expected_support=[r['cell_type'] for r in support if r['method']==engine.METHODS[0] and r['supported_in_reference_benchmark']]
    if saved['supported_states']!=expected_support or saved['support_thresholds']['error_pp']!=config['settings']['error'] or saved['support_thresholds']['false_positive_percent']!=config['settings']['false_positive']:
        raise ValueError('Saved fine-type support differs from configured thresholds and evidence')
    if not saved['eligible']:raise ValueError('Figure retained: relative benchmark gates failed')
    return config,receipt,saved


def prepare_selected(selection,root=ROOT):
    folder=Path(selection['experiment']);verify(selection['decision'])
    config,receipt,decision=checked_decision(folder)
    palette=read_tsv(folder/'inputs/incumbent/cell_palette.tsv');colors={r['cell_type']:r for r in palette}
    previous={(r['sample'],r['cell_type']):r for r in read_tsv(folder/'inputs/incumbent/patient_projections.tsv')}
    source=read_tsv(folder/'source_data/patient_projections.tsv')
    if set((r['sample'],r['cell_type']) for r in source)!=set(previous):raise ValueError('Patient cohort or taxonomy changed')
    if set(receipt['classes'])!=set(colors) or len(source)!=204 or len(receipt['samples'])!=12:
        raise ValueError('Figure 4 requires the same 12 samples and 17 fine states')
    rows=[];fits=[]
    for row in source:
        cell=row['cell_type'];sid=row['sample'];old=previous[sid,cell]
        if row['assessable']!='True':raise ValueError('Unassessable patient allocation')
        value=float(row['fraction']);point=float(old['nnls_fraction'])
        rows.append(dict(sample=sid,cell_type=cell,broad_lineage=colors[cell]['broad_lineage'],training_parent=row['parent'],
            nnls_fraction=value,comparison_fraction=point,nnls_reference_fit_min=value,nnls_reference_fit_max=value,
            comparison_fit_min=float(old['nnls_reference_fit_min']),comparison_fit_max=float(old['nnls_reference_fit_max']),
            observed_regions_min=int(row['observed_regions']),observed_CpGs_min=int(row['observed_CpGs']),
            nnls_supported=cell in decision['supported_states'],comparison_supported=old['nnls_supported']=='True',
            denominator='Conditional allocation among 17 normal blood/marrow references',
            status='development_benchmark_promoted; clinical_cell_percentages_unvalidated'))
        fits.append(dict(sample=sid,cell_type=cell,reference_seed='one_final_NNLS_fit',fraction=value,method='AE_selected_NNLS'))
    out=root/'source_data/blood_model_update';out.mkdir(parents=True,exist_ok=True)
    write_tsv(out/'patient_projections.tsv',rows);write_tsv(out/'nnls_per_reference_fit.tsv',fits);write_tsv(out/'cell_palette.tsv',palette)
    summary={r['method']:r for r in decision['summary']}
    write_json(root/'provenance/blood_model_display.json',dict(kind=KIND,completed_at=now(),script=stamp(__file__),experiment=str(folder),
        status='benchmark_promoted_exploratory',clinical_cell_percentages_validated=False,automatic_acceptance_overridden=False,
        trained_model_accuracy_gate_passed=True,display_method='AE_selected_NNLS',comparison_method='previous_NNLS',
        comparison_export_method='previous_NNLS',comparison_label='Previous NNLS',bar_label='AE-selected NNLS',
        comparison_range_type='previous NNLS reference-fit range, not a confidence interval; not drawn',
        panel_c_description='Autoencoder-selected measured-data NNLS bars and previous NNLS points; conditional normal-blood allocations',
        reference_label='blood_17states_'+str(len(receipt['fitting_studies']))+'studies',reference_fits=1,samples=12,cell_types=17,
        no_nanomix_gating=True,no_synthetic_unknown_component=True,intervals_displayed=False,decoder_used_for_nnls=False,
        acceptance_decision=stamp(folder/'promotion_decision.json'),model_assessment=stamp(folder/'report_complete.json'),
        baseline_implementation=stamp(ROOT/'blood_menet/scripts/11_train_refined_models.py'),
        inputs=config['inputs'],models=[stamp(folder/'models/final_selected_features.npz')],evidence=decision['inputs'],
        outputs=[stamp(out/n) for n in ['patient_projections.tsv','nnls_per_reference_fit.tsv','cell_palette.tsv']],
        fitting_profiles=receipt['fitting_profiles'],fitting_studies=receipt['fitting_studies'],supported_states=decision['supported_states'],
        support_thresholds=decision['support_thresholds'],attempts=summary[engine.METHODS[0]]['attempts'],
        static_median_TV_pp=summary['AE_selected_NNLS']['median_TV_pp'],neural_median_TV_pp=summary['incumbent_NNLS']['median_TV_pp'],
        incumbent_median_TV_pp=summary['incumbent_NNLS']['median_TV_pp'],same_pool_median_TV_pp=summary['same_pool_NNLS']['median_TV_pp']))
    return True


def validate_display(display,predictions):
    folder=Path(display['experiment']);config,receipt,decision=checked_decision(folder)
    current={(r['sample'],r['cell_type']):r for r in read_tsv(folder/'source_data/patient_projections.tsv')}
    old={(r['sample'],r['cell_type']):r for r in read_tsv(folder/'inputs/incumbent/patient_projections.tsv')}
    if set(current)!=set(predictions) or set(current)!=set(old):raise ValueError('Changed displayed cohort')
    for key,r in predictions.items():
        if not np.isclose(float(r['nnls_fraction']),float(current[key]['fraction']),atol=1e-12):raise ValueError('Changed selected NNLS value')
        if not np.isclose(float(r['comparison_fraction']),float(old[key]['nnls_fraction']),atol=1e-12):raise ValueError('Changed previous NNLS value')
        if (r['nnls_supported']=='True')!=(key[1] in decision['supported_states']):raise ValueError('Changed fine-type support')
    return True


def caption_updates(display):
    limits=display['support_thresholds']
    return {
        'C. Colored bars': 'C. Colored bars show coverage-weighted NNLS after supervised denoising-autoencoder feature selection. Black dots preserve the previous Figure 4 NNLS allocations. The autoencoder receives measured methylation, missingness masks and coverage; supervised mixture prediction and masked reconstruction learn sparse regional gates. Region count and stopping epoch are chosen using inner validation only. A shortlist of lineage-discriminating regions is calculated from fitting references only. The decoder is used only during training: NNLS fits the original measured methylation at selected regions. It excludes missing regions, weights squared residuals by min(observed unique CpGs,20), fits nonnegative coefficients and normalizes them after fitting. Reference means give equal weight to studies. One final NNLS reference fit is shown; selector-seed variation is not a confidence interval.',
        'Blood-model evaluation.': f'Blood-model evaluation. The fitting pool contains {display["fitting_profiles"]} fine-labeled profiles from {len(display["fitting_studies"])} studies. On {display["attempts"]:,} matched development attempts, median mixture error is {display["static_median_TV_pp"]:.2f} percentage points for autoencoder-selected NNLS, {display["same_pool_median_TV_pp"]:.2f} for NNLS using the same fitting pool and full shortlist, and {display["incumbent_median_TV_pp"]:.2f} for the previous NNLS recipe. Unassessable attempts count as 100-percentage-point error. The new method improved mean and median error against both controls, improved every outer fold, increased neither paired macro false assignments nor coverage failures, and left all 12 patient projections assessable. Folds use held-out references, but these study partitions have been examined before: this is a developmental comparison, not independent clinical validation. Per-type support uses the run-specified positive-mixture MAE limit of {limits["error_pp"]:g} percentage points and absent-type false-positive limit of {limits["false_positive_percent"]:g}%, with at least 30 positive cases across two folds and 30 absent cases. False calls exceed 5% allocation when true contribution is zero. These configurable criteria are not calibrated confidence probabilities. Supported types: '+(', '.join(display['supported_states']) or 'none')+'. Full errors, epochs, confusion matrices and selected regions are retained with the experiment.'}


def publish(candidate,root=ROOT,runner=subprocess.run):
    import blood_model_selection as selection_api
    candidate=Path(candidate).resolve();active=root/'provenance/active_blood_model.json'
    if active.exists() and Path(load_json(active)['experiment']).resolve()==candidate:
        verify(load_json(active)['decision']);checked_decision(candidate)
        print('This experiment is already displayed. Use 09_update_figure4.sh to rebuild.');return
    config,receipt,decision=checked_decision(candidate)
    if display_identity(root)!=config['incumbent']['display_identity']:
        raise ValueError('Figure 4 changed since this comparison was frozen; start a new comparison against its current NNLS')
    backup=candidate/('figure_update_backup_'+now().replace(':','').replace('.',''))
    backup.mkdir();original={}
    for name in selection_api.FILES:
        path=root/name;original[name]=path.exists()
        if path.exists():
            target=backup/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    write_json(backup/'manifest.json',dict(created_at=now(),files=original))
    try:
        write_json(active,dict(kind=KIND,selected_at=now(),experiment=str(candidate),decision=stamp(candidate/'promotion_decision.json')))
        for name in ['05_prepare_blood_update.py','06_render.py','07_validate.py','08_record_paper_update.py']:
            runner([sys.executable,str(root/'scripts'/name)],check=True,cwd=root.parent)
        write_json(candidate/'figure_update.json',dict(status='published',completed_at=now(),backup=str(backup),
            validation=stamp(root/'provenance/validation.json'),artifacts=[stamp(root/n) for n in selection_api.FILES[:5]]))
    except BaseException:
        for name,existed in original.items():
            path=root/name
            if existed:shutil.copy2(backup/name,path)
            elif path.exists():path.unlink()
        write_json(candidate/'figure_update.json',dict(status='rolled_back',completed_at=now(),backup=str(backup)))
        raise
