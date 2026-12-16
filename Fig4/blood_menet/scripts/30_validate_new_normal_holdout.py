#!/usr/bin/env python3
"""Independently verify cohort separation, matched denominators and exported errors."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from refined_common import verify,write_json,stamp,now
METHODS={'tuned_NNLS','static_weighted_QP','TAPE_frozen','TAPE_adapted','neural_weighting_NNLS'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output/'new_normal_holdout';receipt=json.loads((out/'assessment.json').read_text())
    prep=json.loads((out/'prepared.json').read_text());checks=[]
    def check(name,ok):
        checks.append(dict(check=name,passed=bool(ok)))
        if not ok:raise ValueError(name)
    for item in [receipt['training_completion'],receipt['preparation'],receipt['script'],*receipt['models'],*receipt.get('reference_signatures',[]),*receipt['outputs'],prep['output']]:verify(item)
    check('All recorded input/model/output checksums match',True)
    check('Holdout excluded from fitting and hyperparameter selection',not prep['training_used'] and not prep['hyperparameter_selection_used'] and not receipt['heldout_labels_used_for_tuning'])
    check('Broad-only truth and no clinical-accuracy claim',not prep['fine_subtype_truth_available'] and not receipt['clinical_accuracy_validated'])
    check('Related series deduplicated by publication family',prep['exact_shared_array_ids']==136 and prep['related_GEO_series']=='GSE103541')
    check('No detected fitting publication/sample overlap',all(not r['shared_GSM_ids'] and not r['shared_array_ids'] and '33739972' not in r['pubmed_ids'] for r in prep['training_overlap_audit']))
    with np.load(out/'references.npz',allow_pickle=False) as z:
        check('141 unique sorted profiles and 29 individual identifiers',len(z['samples'])==len(set(z['samples']))==141 and len(set(z['donors']))==29)
        check('Exactly five observed broad truth labels',set(z['broad'])=={'B cell','CD4 T cell','CD8 T cell','Monocyte','Granulocyte'})
        check('Observed beta/counts agree',np.array_equal(np.isfinite(z['beta']),z['observations']>0) and np.nanmin(z['beta'])>=0 and np.nanmax(z['beta'])<=1)
    check('Twin identifiers are not claimed as independent donors',not prep['independent_donor_claim'])
    data=pd.read_csv(out/'source_data/heldout_predictions.tsv',sep='\t')
    summary=pd.read_csv(out/'source_data/method_comparison.tsv',sep='\t')
    donor_summary=pd.read_csv(out/'source_data/individual_comparison.tsv',sep='\t')
    truth_cols=sorted(c for c in data if c.startswith('true_'))
    pred_cols=[c.replace('true_','predicted_',1) for c in truth_cols]
    expected=29*12*receipt['mixtures_per_donor_per_coverage_mask']
    for task in ['broad','fine']:
        g=data[data.model_resolution==task]
        check(f'{task}: all five methods',set(g.method)==METHODS)
        check(f'{task}: equal complete denominators',all(len(h)==expected for _,h in g.groupby('method')))
        keys=['donor','coverage_sample','cohort']
        check(f'{task}: matched truth for every observation',bool((g.groupby(keys)[truth_cols].nunique()==1).all().all()))
        with np.load(out/'source_data'/f'{task}_heldout_observations.npz',allow_pickle=False) as z:
            check(f'{task}: one observation per native coverage mask per adaptation cohort',all(len(set(z['sample'][z['replicate']==i]))==12 and int((z['replicate']==i).sum())==12 for i in set(z['replicate'])))
            check(f'{task}: valid observed methylation and mixture truth',np.isfinite(z['x']).all() and (z['n']>=0).all() and np.allclose(z['y'].sum(1),1,atol=2e-6))
        for method,h in g.groupby('method'):
            check(f'{task} {method}: unique matched observations',not h.duplicated(keys).any())
            t=h[truth_cols].to_numpy();pred=h[pred_cols].to_numpy();valid=h.evaluable.to_numpy(bool)
            check(f'{task} {method}: exported fractions on simplex',np.allclose(pred[valid].sum(1),1,atol=2e-5) and np.min(pred[valid])>=-2e-6)
            err=np.where(valid,np.abs(t-pred).sum(1)/2,1.)
            check(f'{task} {method}: arithmetic agrees with fractions',np.allclose(err,h.total_variation,atol=2e-6))
            row=summary[(summary.model_resolution==task)&(summary.method==method)].iloc[0]
            pure=t.max(1)>.99999;correct=valid&(pred.argmax(1)==t.argmax(1));absent=(t==0)&valid[:,None]
            check(f'{task} {method}: summary and failures reproduce',row.attempts==len(h) and row.evaluable==int(valid.sum()) and np.isclose(row.median_TV,np.median(err)) and np.isclose(row.mean_TV,err.mean()) and np.isclose(row.p90_TV,np.quantile(err,.9)))
            check(f'{task} {method}: pure/absent-class metrics reproduce',int(row.pure_cases)==int(pure.sum()) and np.isclose(row.pure_dominant_lineage_agreement,correct[pure].mean()) and np.isclose(row.absent_state_false_positive_rate,(pred[absent]>.05).mean()))
            for donor,s in h.groupby('donor'):
                r=donor_summary[(donor_summary.model_resolution==task)&(donor_summary.method==method)&(donor_summary.donor==donor)].iloc[0]
                if r.attempts!=len(s) or not np.isclose(r.mean_TV,s.total_variation.mean()) or not np.isclose(r.median_TV,s.total_variation.median()):raise ValueError('Per-individual summary mismatch')
    check('All per-individual summaries reproduce',True)
    write_json(out/'validation.json',dict(validated_at=now(),assessment=stamp(out/'assessment.json'),script=stamp(__file__),checks=checks,all_passed=True))
    print(f'{len(checks)} new-cohort checks passed.')

if __name__=='__main__':main()
