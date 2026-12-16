#!/usr/bin/env python3
"""Independent arithmetic and data-separation audit for the hybrid comparison."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from refined_common import verify,write_json,now


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();out=a.output
    complete=json.loads((out/'completed.json').read_text());policy=json.loads((out/'inputs/policy.json').read_text());checks=[]
    def check(name,condition):
        checks.append(dict(check=name,passed=bool(condition)))
        if not condition:raise ValueError(name)
    check('Completed run identity matches policy',complete['identity']==policy['identity'])
    for item in policy['inputs']+policy.get('source_snapshots',policy['dependencies'])+policy['preserved_figure']+complete['output_files']:
        verify(item)
    checks.append(dict(check='Input/code/output hashes and Figure 4 preservation',passed=True))
    df=pd.read_csv(out/'source_data/heldout_mixtures.tsv',sep='\t').fillna({'reason':''})
    cells=pd.read_csv(out/'source_data/heldout_cell_types.tsv',sep='\t')
    summaries=pd.read_csv(out/'source_data/method_comparison.tsv',sep='\t')
    methods=set(policy['methods']);cfg=policy['config']
    for task in cfg['tasks']:
        for fold in cfg['folds']:
            path=out/'inputs'/f'{task}_fold{fold}_evaluation.json';r=json.loads(path.read_text())
            sets=[set(r[k]) for k in ['fitting_groups','validation_groups','test_groups']]
            check(f'{task} fold {fold}: no study/donor overlap',not any(sets[i]&sets[j] for i,j in [(0,1),(0,2),(1,2)]))
            check(f'{task} fold {fold}: refit uses only outer groups',set(r['refit_groups'])==sets[0]|sets[1])
            g=df[(df.task==task)&(df.fold==fold)]
            check(f'{task} fold {fold}: all methods assessed',set(g.method)==methods)
            check(f'{task} fold {fold}: matched denominators',all(len(h)==12*cfg['mixtures'] for _,h in g.groupby('method')))
            keys=['coverage_sample','replicate']
            for col in ['observed_regions','observed_CpGs']:
                check(f'{task} fold {fold}: identical {col}',bool((g.groupby(keys)[col].nunique()==1).all()))
            with np.load(out/'inputs'/f'{task}_fold{fold}_evaluation.npz',allow_pickle=False) as z:
                check(f'{task} fold {fold}: valid simulated methylation',np.isfinite(z['x']).all() and (z['n']>=0).all() and np.allclose(z['y'].sum(1),1))
    keys=['task','fold','coverage_sample','replicate','method']
    c=cells.copy();c['absolute_error']=(c.true_fraction-c.predicted_fraction).abs()
    arithmetic=c.groupby(keys).agg(absolute_error=('absolute_error','sum'),fraction_sum=('predicted_fraction','sum'),min_fraction=('predicted_fraction','min'))
    matched=df.merge(arithmetic,on=keys,validate='one_to_one');valid=matched.evaluable
    check('Evaluable predictions remain on the simplex',np.allclose(matched.loc[valid,'fraction_sum'],1,atol=2e-5) and (matched.loc[valid,'min_fraction']>=-2e-6).all())
    check('Mixture errors agree with exported fractions',np.allclose(matched.loc[valid,'total_variation'],matched.loc[valid,'absolute_error']/2,atol=2e-6))
    check('Failures retained with maximum error',bool((matched.loc[~valid,'total_variation']==1).all()))
    for row in summaries.itertuples():
        g=df[(df.task==row.task)&(df.method==row.method)]
        check(f'{row.task} {row.method}: summary reproduces',len(g)==row.attempts and np.isclose(g.total_variation.median(),row.median_TV) and np.isclose(g.total_variation.mean(),row.mean_TV) and int(g.evaluable.sum())==row.evaluable)
    p=out/'source_data/patient_projections.tsv'
    if not cfg['skip_final']:
        patient=pd.read_csv(p,sep='\t');g=patient[patient.assessable].groupby(['sample','task','method']).fraction.sum()
        check('Final patient compositions sum to one where assessable',np.allclose(g,1,atol=2e-5))
        check('All 12 samples projected by each method',patient['sample'].nunique()==12 and set(patient.method)==methods)
        check('Patient percentages explicitly exploratory',not patient.clinical_cell_fraction_validated.any())
    decision=json.loads((out/'acceptance_decision.json').read_text())
    check('No unsupported clinical or new-independent-validation claim',not decision['clinical_accuracy_validated'] and not decision['independent_new_validation'] and not decision['figure4_changed'])
    write_json(out/'validation.json',dict(validated_at=now(),checks=checks,all_passed=True))
    print(f'{len(checks)} hybrid comparison checks passed.')

if __name__=='__main__':main()
