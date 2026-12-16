#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Nested development test of reference corrections; repeated external check.

No previous result is overwritten. The external cohort has been inspected in
an earlier experiment and is explicitly not an untouched validation cohort.
"""
import argparse, json, os, resource, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from retraining_common import module, load_npz, write_json, stamp, now, FINE_PARENT
import reference_correction_model as correction
RUN = module('24_compare_tape_nnls.py', 'correction_frozen_api')
DEFAULT = RUN.ROOT / 'blood_menet/reference_correction_20261124'


def save_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, sep='\t', index=False)


def state(out, stage, **kwargs):
    write_json(out/'status.json', dict(updated_at=now(), stage=stage, pid=os.getpid(), **kwargs))


def metrics(pred, data, s):
    error, ok, reason = RUN.total_errors(pred, data, s)
    return dict(attempts=len(error), evaluable=int(ok.sum()), mean_TV=float(error.mean()),
                median_TV=float(np.median(error)), p90_TV=float(np.quantile(error, .9))), error, ok, reason


def record(rows, cells, task, fold, method, pred, data, s, thresholds=None):
    summary, error, valid, reason = metrics(pred, data, s)
    for j in range(len(pred)):
        rows.append(dict(task=task, fold=fold, method=method, sample=str(data['sample'][j]),
                         replicate=int(data['replicate'][j]), total_variation=float(error[j]),
                         evaluable=bool(valid[j]), reason=str(reason[j])))
        for k, label in enumerate(s['classes']):
            cells.append(dict(task=task, fold=fold, method=method, sample=str(data['sample'][j]),
                              replicate=int(data['replicate'][j]), cell_type=str(label),
                              true_fraction=float(data['y'][j,k]), predicted_fraction=float(pred[j,k]),
                              evaluable=bool(valid[j]),
                              detection_threshold=float(thresholds[k]) if thresholds is not None else .05))
    return summary


def calibration(pred, data, s):
    _, _, valid, _ = metrics(pred, data, s)
    return np.array([correction.negative_threshold(pred[valid & (data['y'][:,k] == 0),k])
                     if s['supported'][k] else 1. for k in range(len(s['classes']))])


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output', type=Path, default=DEFAULT)
    ap.add_argument('--threads', type=int, default=4)
    a=ap.parse_args(); out=a.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    if (out/'protocol.json').exists():
        raise SystemExit('Experiment output exists; choose a new --output for a rerun.')
    for name in ['inputs','models','source_data','figures','provenance']:
        (out/name).mkdir(exist_ok=True)
    start=time.monotonic(); cpu=time.process_time(); torch.set_num_threads(a.threads)
    preserved=[stamp(RUN.ROOT/name) for name in ['Figure_4.pdf','Figure_4.png','Figure_4.svg','Supplementary_Table_Figure_4.csv']]
    protocol=dict(started_at=now(), candidates=correction.CANDIDATES,
        selection='Minimum inner-validation mean total-variation error; failures score one. Equal coverage masks.',
        external_role='Repeated external check of GSE166844; previously exposed. Never used for recipe or threshold selection.',
        positive_control='Leave-one-erythroid-profile-out within the single existing study; not independent validation.',
        scope='Normal-reference DNA allocations; not clinical cell fractions or AML blast percentages.',
        gate=dict(minimum_positive_cases=30, minimum_positive_folds=2, minimum_reference_studies=2,
                  positive_MAE_max=.1, calibrated_negative_FPR_max=.1, sensitivity_at_true_10pct_min=.8),
        input_files=[stamp(RUN.SOURCE/'inputs'/n) for n in ['references.npz','patients.npz']],
        scripts=[stamp(__file__),stamp(Path(correction.__file__))], preserved_figure=preserved,
        seed=20261125, inner_mixtures_per_sample=12, cpu_threads=a.threads, GPU_used=False)
    write_json(out/'protocol.json',protocol)
    state(out,'load_inputs')
    ref=load_npz(RUN.SOURCE/'inputs/references.npz'); patient=load_npz(RUN.SOURCE/'inputs/patients.npz')
    inner_rows=[]; outer_rows=[]; outer_cells=[]; selections=[]; coverage_rows=[]; reference_audit=[]
    final_stats={}; final_methods={}
    for task in ['broad','fine']:
        for fold in [0,1,2]:
            state(out,'inner_selection',task=task,fold=fold)
            part=RUN.partition(ref,task,fold,20261122+fold)
            s=correction.build_reference(ref,part['labels'],part['classes'],part['train'],part['ix'])
            data=RUN.simulated(ref,patient,part,s,part['inner'],20261125+fold,12)
            predictions={}; scored=[]
            for method in correction.CANDIDATES:
                pred,diagnostics=correction.predict(s,data,method); predictions[method]=pred
                stat,_,_,_=metrics(pred,data,s)
                row=dict(task=task,fold=fold,method=method,**stat,
                         numerical_failures=sum(v['numerical_failure'] for v in diagnostics))
                inner_rows.append(row); scored.append(row)
            chosen=min(scored,key=lambda r:r['mean_TV'])['method']
            threshold=calibration(predictions[chosen],data,s)
            selections.append(dict(task=task,fold=fold,recipe=chosen,train_ids=part['train'].tolist(),
                inner_ids=part['inner'].tolist(),test_ids=part['test'].tolist(),features=part['ix'].tolist(),
                classes=part['classes'],detection_thresholds=threshold.tolist()))
            print('Selected',task,fold,chosen,flush=True)
            state(out,'outer_evaluation',task=task,fold=fold,recipe=chosen)
            full=correction.build_reference(ref,part['labels'],part['classes'],part['outer'],part['ix'])
            np.savez_compressed(out/'models'/f'{task}_fold{fold}.npz',**full)
            data=load_npz(RUN.DEFAULT/'inputs'/f'{task}_fold{fold}_evaluation.npz')
            for label,method in [('selected_reference_correction',chosen),('study_dictionary','study_dictionary')]:
                pred,diagnostics=correction.predict(full,data,method)
                record(outer_rows,outer_cells,task,fold,label,pred,data,full,threshold if label.startswith('selected') else None)
                for j,d in enumerate(diagnostics):
                    coverage_rows.append(dict(task=task,fold=fold,method=label,sample=str(data['sample'][j]),replicate=int(data['replicate'][j]),**d))
            write_json(out/'provenance/selections_in_progress.json',selections)
        # Final recipe is fixed from all inner scores, before reading the external check.
        table=pd.DataFrame(inner_rows); subset=table[table.task.eq(task)]
        chosen=subset.groupby('method',sort=False).mean_TV.mean().idxmin()
        final_methods[task]=chosen
        part=RUN.partition(ref,task,-1,20261222)
        full=correction.build_reference(ref,part['labels'],part['classes'],part['outer'],part['ix'])
        final_stats[task]=full
        np.savez_compressed(out/'models'/f'{task}_final.npz',**full)
        for k,cell in enumerate(full['classes']):
            ids=part['outer'][part['labels'][part['outer']]==cell]
            reference_audit.append(dict(task=task,cell_type=str(cell),profiles=len(ids),
              studies=len(set(ref['study'][ids])),study_ids=';'.join(sorted(set(ref['study'][ids]))),
              prototype_columns=int((full['prototype_class']==k).sum()),
              borrowed_marker_fraction=float(full['prototype_borrowed'][:,full['prototype_class']==k].mean())))
    save_table(out/'source_data/inner_method_comparison.tsv',inner_rows)
    save_table(out/'source_data/heldout_mixtures.tsv',outer_rows)
    save_table(out/'source_data/heldout_cell_types.tsv',outer_cells)
    save_table(out/'source_data/fit_diagnostics.tsv',coverage_rows)
    save_table(out/'source_data/reference_support.tsv',reference_audit)
    write_json(out/'selection_locked.json',dict(locked_at=now(),final_recipes=final_methods,folds=selections,
                                               external_data_loaded=False))
    # Development screening: evaluate inner-derived thresholds on outer folds.
    cells=pd.DataFrame(outer_cells); support_rows=[]; supports={}; thresholds={}
    for task in ['broad','fine']:
        supports[task]={}; thresholds[task]={}
        for cell in final_stats[task]['classes']:
            z=cells[cells.task.eq(task)&cells.method.eq('selected_reference_correction')&cells.cell_type.eq(cell)&cells.evaluable]
            pos=z.true_fraction>0; neg=z.true_fraction.eq(0); strong=z.true_fraction>=.1
            detected=z.predicted_fraction>z.detection_threshold
            mae=float((z.loc[pos,'predicted_fraction']-z.loc[pos,'true_fraction']).abs().mean()) if pos.any() else None
            fpr=float(detected[neg].mean()) if neg.any() else None
            sensitivity=float(detected[strong].mean()) if strong.any() else None
            folds=int(z.loc[pos,'fold'].nunique())
            nstudies=next(r['studies'] for r in reference_audit if r['task']==task and r['cell_type']==cell)
            qualified=bool(pos.sum()>=30 and folds>=2 and nstudies>=2 and mae is not None and mae<=.1
                           and fpr is not None and fpr<=.1 and sensitivity is not None and sensitivity>=.8)
            final_threshold=correction.negative_threshold(z.loc[neg,'predicted_fraction'])
            row=dict(task=task,cell_type=str(cell),positive_cases=int(pos.sum()),negative_cases=int(neg.sum()),
                     positive_folds=folds,reference_studies=nstudies,positive_MAE=mae,
                     inner_calibrated_FPR=fpr,sensitivity_true_fraction_ge_10pct=sensitivity,
                     final_negative_control_threshold=final_threshold,development_screen_pass=qualified,
                     independent_clinical_validation=False)
            support_rows.append(row);supports[task][str(cell)]=qualified;thresholds[task][str(cell)]=final_threshold
    save_table(out/'source_data/evidence_screen.tsv',support_rows)
    write_json(out/'screen_locked.json',dict(locked_at=now(),supports=supports,thresholds=thresholds,external_data_loaded=False))
    # Same observed values as the earlier neural/NNLS experiment; no re-simulation advantage.
    state(out,'repeated_external_check')
    external_rows=[]; external_cells=[]
    for task in ['broad','fine']:
        s=final_stats[task]; data=load_npz(RUN.DEFAULT/'new_normal_holdout/source_data'/f'{task}_heldout_observations.npz')
        pred,diag=correction.predict(s,data,final_methods[task])
        classes=sorted(set(FINE_PARENT[c] for c in s['classes'])) if task=='fine' else s['classes'].tolist()
        projection=np.zeros((len(s['classes']),len(classes)))
        for i,c in enumerate(s['classes']):projection[i,classes.index(FINE_PARENT[c] if task=='fine' else c)]=1
        broad_pred=pred@projection
        exstats=dict(s,supported=np.ones(len(classes),bool),classes=np.array(classes))
        stat,error,valid,reason=metrics(broad_pred,data,exstats)
        external_rows.append(dict(model_resolution=task,evaluated_resolution='broad',method='selected_reference_correction',**stat))
        for j in range(len(pred)):
            r=dict(model_resolution=task,method='selected_reference_correction',donor=str(data['donor'][j]),
                   sample=str(data['sample'][j]),replicate=int(data['replicate'][j]),evaluable=bool(valid[j]),total_variation=float(error[j]))
            for k,c in enumerate(classes):r['true_'+c]=float(data['y'][j,k]);r['predicted_'+c]=float(broad_pred[j,k])
            external_cells.append(r)
        print('Repeated external check',task,stat,flush=True)
    save_table(out/'source_data/repeated_external_summary.tsv',external_rows)
    save_table(out/'source_data/repeated_external_predictions.tsv',external_cells)
    # Positive controls retain the left-out erythroid profile; no forced-zero rule.
    state(out,'within_study_erythroid_positive_controls')
    control_rows=[]; labels=ref['broad']; classes=final_stats['broad']['classes'].tolist()
    eryth=np.flatnonzero((ref['role']=='train')&(labels=='Erythroid progenitor'))
    ext=np.flatnonzero((ref['role']=='external_sorted_test')&np.isin(labels,classes))
    part=RUN.partition(ref,'broad',-1,20261222)
    for removed in eryth:
        ids=part['outer'][part['outer']!=removed]
        s=correction.build_reference(ref,labels,classes,ids,part['ix'])
        held=np.r_[ext,removed]
        data=RUN.simulated(ref,patient,part,s,held,20261125+int(removed),48)
        for method in ['study_mean_simplex',final_methods['broad']]:
            pred,diagnostics=correction.predict(s,data,method)
            _,err,ok,reason=metrics(pred,data,s);e=classes.index('Erythroid progenitor')
            for j in range(len(pred)):
                control_rows.append(dict(left_out_profile=str(ref['id'][removed]),method=method,
                    coverage_sample=str(data['sample'][j]),replicate=int(data['replicate'][j]),
                    true_erythroid_fraction=float(data['y'][j,e]),predicted_erythroid_fraction=float(pred[j,e]),
                    evaluable=bool(ok[j]),independent_study=False))
    save_table(out/'source_data/within_study_erythroid_controls.tsv',control_rows)
    # Preserve raw native outputs and export a mass-conserving conservative display.
    state(out,'native_projection')
    native=[]; predictions={}; display=[]
    for task in ['broad','fine']:
        s=final_stats[task];ix=s['ix'];data=dict(x=patient['X'][:,ix],n=patient['sites'][:,ix])
        pred,diag=correction.predict(s,data,final_methods[task]);predictions[task]=pred
        for i,sample in enumerate(patient['samples']):
            for k,cell in enumerate(s['classes']):
                native.append(dict(sample=str(sample),task=task,method=final_methods[task],cell_type=str(cell),
                    raw_fraction=float(pred[i,k]),observed_regions=diag[i]['regions'],observed_CpGs=diag[i]['CpGs'],
                    development_screen_pass=supports[task][str(cell)],detection_threshold=thresholds[task][str(cell)],
                    above_threshold=bool(pred[i,k]>thresholds[task][str(cell)]),clinical_fraction_validated=False))
    for i,sample in enumerate(patient['samples']):
        rows=correction.hierarchical_display(predictions['broad'][i],predictions['fine'][i],
            final_stats['broad']['classes'],final_stats['fine']['classes'],FINE_PARENT,supports['fine'],thresholds['fine'])
        for r in rows:display.append(dict(sample=str(sample),**r,clinical_fraction_validated=False))
    save_table(out/'source_data/native_raw_estimates.tsv',native)
    pd.DataFrame(native).to_csv(out/'source_data/native_raw_estimates.csv',index=False)
    save_table(out/'source_data/native_conservative_display.tsv',display)
    pd.DataFrame(display).to_csv(out/'source_data/native_conservative_display.csv',index=False)
    # The same normal-reference dictionary on AML is descriptive, never blast truth.
    challenge=[];s=final_stats['broad'];ids=np.flatnonzero(ref['role']=='leukemia_challenge'); ix=s['ix']
    if len(ids):
        x=ref['beta'][ids][:,ix];n=np.isfinite(x).astype(int)
        pred,diag=correction.predict(s,dict(x=x,n=n),final_methods['broad'])
        for i,index in enumerate(ids):
            for k,c in enumerate(s['classes']):
                challenge.append(dict(profile=str(ref['id'][index]),cell_type=str(c),normal_reference_fraction=float(pred[i,k]),
                                      AML_fraction_truth_available=False))
    if challenge:save_table(out/'source_data/AML_reference_projection.tsv',challenge)
    elapsed=time.monotonic()-start
    write_json(out/'completed.json',dict(completed_at=now(),elapsed_seconds=elapsed,cpu_seconds=time.process_time()-cpu,
       peak_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,CPU_threads=a.threads,GPU_used=False,
       final_recipes=final_methods,figure_modified=False,external_check_reused=True,
       independent_erythroid_studies=1,outputs=[stamp(p) for p in sorted((out/'source_data').glob('*'))]))
    state(out,'completed',elapsed_seconds=elapsed)
    print('Complete:',out,flush=True)

if __name__=='__main__':main()
