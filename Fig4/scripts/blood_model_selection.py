"""Publish a validated developmental candidate with rollback on build failure."""
import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
from common import ROOT, now, load_json, read_tsv, write_tsv, write_json, stamp, sha
sys.path.insert(0, str(ROOT/'blood_menet/scripts'))
import incremental_assessment as assessment
from retraining_common import module, verify, load_npz

ACTIVE = ROOT/'provenance/active_blood_model.json'
FILES = ['Figure_4.pdf','Figure_4.svg','Figure_4.png','Supplementary_Table_Figure_4.csv','index.html',
         'legends/Figure_4_caption.txt','provenance/active_blood_model.json','provenance/blood_model_display.json',
         'provenance/rendering.json','provenance/validation.json','provenance/paper_methylation_update.json',
         'source_data/blood_model_update/patient_projections.tsv','source_data/blood_model_update/nnls_per_reference_fit.tsv',
         'source_data/blood_model_update/cell_palette.tsv','source_data/figure4_displayed_compositions.tsv',
         'source_data/figure4_methylation_landscape.tsv','cache/figure4_text_bbox.html']


def prepare_selected():
    if not ACTIVE.exists():return False
    selection=load_json(ACTIVE);verify(selection['decision'])
    if selection.get('kind')=='cohort_method_selection':
        from cohort_publication import prepare
        return prepare()
    if selection.get('kind')=='blood_strategy_benchmark_v1':
        from blood_strategy_publication import prepare_selected as prepare_benchmark
        return prepare_benchmark(selection)
    if selection.get('kind')=='supervised_autoencoder_selected_nnls_v1':
        from autoencoder_nnls_publication import prepare_selected as prepare_autoencoder
        return prepare_autoencoder(selection)
    decision=load_json(selection['decision']['path'])
    if not decision['eligible'] or not all(decision['gates'].values()):raise ValueError('Unqualified active model')
    for item in decision['inputs']:verify(item)
    folder=Path(selection['experiment']);method=decision['method']
    api=module('24_compare_tape_nnls.py','selected_model_api')
    palette=read_tsv(ROOT/'source_data/blood_model_update/cell_palette.tsv')
    colors={r['cell_type']:r for r in palette}
    stats=load_npz(folder/'models/fine_final_references.npz');stats['classes']=list(map(str,stats['classes']))
    if set(stats['classes'])!=set(colors):raise ValueError('Figure taxonomy differs')
    patient=load_npz(api.SOURCE/'inputs/patients.npz');ix=stats['ix'];n=patient['sites'][:,ix].astype(np.float32)
    data=dict(x=np.where(n>0,patient['X'][:,ix],stats['A'][:,stats['supported']].mean(1)),n=n,
              y=np.zeros((len(n),len(stats['classes'])),np.float32))
    from types import SimpleNamespace
    import torch
    torch.set_num_threads(4)
    model=api.build_model('neural_weighting',stats,'cpu')
    pred,res=api.raw_predict(model,data,stats,SimpleNamespace(device='cpu',batch_size=64),False)
    _,valid,reasons=api.total_errors(pred,data,stats,res)
    if not valid.all():raise ValueError('Static comparator not assessable for every patient')
    neural={(r['sample'],r['cell_type']):r for r in read_tsv(folder/'source_data/fine_patient_projections.tsv')}
    supported=set(decision['supported_states']);rows=[];fits=[]
    for i,sid in enumerate(map(str,patient['samples'])):
        for j,c in enumerate(stats['classes']):
            r=neural[sid,c]
            if r['assessable']!='True':raise ValueError('Unassessable candidate projection')
            point=float(r['fraction']);bar=float(pred[i,j])
            rows.append(dict(sample=sid,cell_type=c,broad_lineage=colors[c]['broad_lineage'],training_parent=colors[c]['broad_lineage'],
                nnls_fraction=bar,neural_fraction=point,nnls_reference_fit_min=bar,nnls_reference_fit_max=bar,
                neural_seed_min=point,neural_seed_max=point,observed_regions_min=int((n[i]>0).sum()),observed_CpGs_min=int(n[i].sum()),
                nnls_supported=False,neural_supported=c in supported,denominator='Conditional allocation among 17 normal blood/marrow references',
                status='development_benchmark_promoted; clinical_cell_percentages_unvalidated'))
            fits.append(dict(sample=sid,cell_type=c,reference_seed='selected_final_fit',fraction=bar,method='static_weighted_QP'))
    out=ROOT/'source_data/blood_model_update'
    write_tsv(out/'patient_projections.tsv',rows);write_tsv(out/'nnls_per_reference_fit.tsv',fits)
    prep=load_json(folder/'provenance/incremental_reference_preparation.json')
    summary=__import__('pandas').read_csv(folder/'source_data/method_comparison.csv').set_index('method')
    write_json(ROOT/'provenance/blood_model_display.json',dict(
        completed_at=now(),script=stamp(__file__),experiment=str(folder),status='benchmark_promoted_exploratory',
        clinical_cell_percentages_validated=False,automatic_acceptance_overridden=False,trained_model_accuracy_gate_passed=True,
        display_method='static_weighted_QP',comparison_method=method,comparison_export_method='neural_weighting_'+method,
        comparison_label='Updated neural NNLS',bar_label='Constrained NNLS',reference_label='blood_17states_'+str(len(prep['fitting_studies']))+'studies',
        reference_fits=1,samples=12,cell_types=17,no_nanomix_gating=True,intervals_displayed=False,
        acceptance_decision=stamp(folder/'promotion_decision.json'),model_assessment=stamp(folder/'report_complete.json'),
        baseline_implementation=stamp(Path(api.__file__)),inputs=[stamp(folder/'inputs/references.npz'),stamp(api.SOURCE/'inputs/patients.npz')],
        models=[stamp(folder/'models/fine_final_references.npz'),stamp(folder/'models'/('fine_final_'+method)/'training.json')],
        evidence=decision['inputs'],outputs=[stamp(out/n) for n in ['patient_projections.tsv','nnls_per_reference_fit.tsv','cell_palette.tsv']],
        fitting_profiles=prep['fitting_profiles'],fitting_studies=prep['fitting_studies'],supported_states=decision['supported_states'],
        static_median_TV_pp=float(summary.loc['updated_static_QP','median_TV_pp']),
        neural_median_TV_pp=decision['candidate_median_TV_pp'],incumbent_median_TV_pp=decision['incumbent_median_TV_pp']))
    return True


def validate_display(display, predictions):
    if display.get('kind')=='cohort_method_selection':
        from cohort_publication import validate_display as validate_cohorts
        return validate_cohorts(display,predictions)
    if display.get('kind')=='blood_strategy_benchmark_v1':
        from blood_strategy_publication import validate_display as validate_benchmark
        return validate_benchmark(display,predictions)
    if display.get('kind')=='supervised_autoencoder_selected_nnls_v1':
        from autoencoder_nnls_publication import validate_display as validate_autoencoder
        return validate_autoencoder(display,predictions)
    decision=load_json(display['acceptance_decision']['path'])
    if not decision['eligible'] or not all(decision['gates'].values()):raise ValueError('Failed promotion gate')
    for item in decision['inputs']:verify(item)
    source={(r['sample'],r['cell_type']):r for r in read_tsv(Path(display['experiment'])/'source_data/fine_patient_projections.tsv')}
    if set(source)!=set(predictions):raise ValueError('Displayed samples or classes differ')
    for key,r in predictions.items():
        if not np.isclose(float(r['neural_fraction']),float(source[key]['fraction']),atol=1e-12):raise ValueError('Changed projection')
        if (r['neural_supported']=='True') != (key[1] in decision['supported_states']):raise ValueError('Changed class support')
    return True


def caption_updates(display):
    if display.get('kind')=='blood_strategy_benchmark_v1':
        from blood_strategy_publication import caption_updates as caption_benchmark
        return caption_benchmark(display)
    if display.get('kind')=='supervised_autoencoder_selected_nnls_v1':
        from autoencoder_nnls_publication import caption_updates as caption_autoencoder
        return caption_autoencoder(display)
    return {
        'C. Colored bars': 'C. Colored bars show constrained, coverage-weighted NNLS using the updated references. Black dots show the selected neural-weighted NNLS ('+display['comparison_method']+'). Both use the same observed regions and reference signatures. The solver constrains fractions to be nonnegative and sum to one. The neural model learns bounded regional weights from sparse simulated mixtures. Recipe and epoch selection use inner validation only. There is one final reference fit; no seed uncertainty interval is claimed.',
        'Blood-model evaluation.': 'Blood-model evaluation. The prepared fitting pool contains '+str(display['fitting_profiles'])+' fine-labeled profiles from '+str(len(display['fitting_studies']))+' studies. On 1,728 matched development attempts, median mixture error is '+str(round(display['static_median_TV_pp'],2))+' percentage points for static constrained NNLS and '+str(round(display['neural_median_TV_pp'],2))+' for the selected neural model. The candidate passed the recorded promotion gates against the incumbent, including subtype support and false-detection checks. Supported states: '+', '.join(display['supported_states'])+'. These are previously examined study/donor folds and repeated donor checks, not independent clinical validation. Patient allocations remain exploratory. The full reference inventory, epochs, errors, confusion matrices and promotion decision are saved with the selected experiment.'}


def publish(candidate):
    candidate=Path(candidate).resolve()
    if (candidate / 'provenance/decision_rule.json').is_file():
        from blood_strategy_publication import publish as publish_benchmark
        return publish_benchmark(candidate)
    config=candidate/'provenance/run_configuration.json'
    if config.exists() and load_json(config).get('kind')=='supervised_autoencoder_selected_nnls_v1':
        from autoencoder_nnls_publication import publish as publish_autoencoder
        return publish_autoencoder(candidate)
    if ACTIVE.exists() and Path(load_json(ACTIVE)['experiment']).resolve()==candidate:
        verify(load_json(ACTIVE)['decision'])
        print('This candidate is already selected; use 09_update_figure4.sh for a rebuild.')
        return
    if not (candidate/'report_complete.json').exists():raise ValueError('Complete incremental report required')
    decision=assessment.promotion_decision(candidate)
    if not decision['eligible']:raise ValueError('Figure retained: promotion gates failed')
    backup=candidate/'figure_update_backup'
    if backup.exists():raise ValueError('Existing figure transaction; inspect before retrying')
    backup.mkdir()
    original={}
    for name in FILES:
        path=ROOT/name;original[name]=path.exists()
        if path.exists():
            target=backup/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    write_json(backup/'manifest.json',dict(created_at=now(),files=original))
    try:
        write_json(ACTIVE,dict(selected_at=now(),experiment=str(candidate),decision=stamp(candidate/'promotion_decision.json')))
        for name in ['05_prepare_blood_update.py','06_render.py','07_validate.py','08_record_paper_update.py']:
            subprocess.run([sys.executable,str(ROOT/'scripts'/name)],check=True,cwd=ROOT.parent)
        write_json(candidate/'figure_update.json',dict(status='published',completed_at=now(),backup=str(backup),
            validation=stamp(ROOT/'provenance/validation.json'),artifacts=[stamp(ROOT/n) for n in FILES[:5]]))
    except BaseException:
        for name,existed in original.items():
            path=ROOT/name
            if existed:shutil.copy2(backup/name,path)
            elif path.exists():path.unlink()
        write_json(candidate/'figure_update.json',dict(status='rolled_back',completed_at=now(),backup=str(backup)))
        raise

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--candidate',type=Path,required=True)
    publish(p.parse_args().candidate)
