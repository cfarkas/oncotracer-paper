import sys,tempfile,shutil,json,argparse
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
sys.path.insert(0,str(Path('Fig4/blood_menet/scripts').resolve()))
import retraining_common as common
m=common.module('16_train_coverage_robust.py','pipeline_fixture')
report=common.module('18_summarize_retraining.py','report_fixture')
torch.set_num_threads(1)
original_policy=json.loads((common.BASE/'inputs/policy.json').read_text())
with tempfile.TemporaryDirectory(prefix='fig4_end_to_end_') as d:
    root=Path(d);base=root/'new';prior=root/'previous'
    for directory in [base/'inputs',base/'source_data',base/'models',base/'provenance',prior/'inputs',prior/'models']:directory.mkdir(parents=True,exist_ok=True)
    n=21;p=256
    beta=np.stack([np.r_[np.full(128,.1 if i%2==0 else .9),np.full(128,.9 if i%2==0 else .1)] for i in range(n)]).astype(np.float32)
    broad=np.array(['B cell' if i%2==0 else 'Monocyte' for i in range(n)])
    fine=np.array(['Naive B cell' if i%2==0 else 'Monocyte' for i in range(n)])
    role=np.array(['train']*18+['external_sorted_test']*2+['leukemia_challenge'])
    ref=dict(beta=beta,observations=np.ones_like(beta),id=np.array(['S'+str(i) for i in range(n)]),broad=broad,fine=fine,
        study=np.array(['Study'+str(i//6) for i in range(n)]),group=np.array(['D'+str(i//2) for i in range(n)]),
        fold=np.array([(i//2)%3 if i<18 else -2 for i in range(n)]),role=role,kind=np.array(['fixture']*n),features=np.array(['F'+str(i) for i in range(p)]))
    patients=dict(sites=np.full((2,p),4),X=np.full((2,p),.5),samples=np.array(['coverage1','coverage2']))
    for folder in [base,prior]:np.savez_compressed(folder/'inputs/references.npz',**ref)
    np.savez_compressed(base/'inputs/patients.npz',**patients);common.write_json(base/'inputs/policy.json',original_policy)
    args=argparse.Namespace(device='cpu',max_steps=2,batch_size=8,mixtures=4)
    with patch.object(m,'BASE',base),patch.object(m,'FROZEN',prior),patch.object(m,'status'),patch.object(report,'BASE',base):
        m.configure(patients)
        for task in ['broad','fine']:
            for fold in [0,1,2,-1]:
                for method in m.methods_for_task(task):
                    for seed in [20261122+fold] if fold>=0 else [20261222,20261223,20261224]:
                        result=m.fit_model(ref,patients,task,method,fold,seed,args)
                        if method!='coverage_single_profile':shutil.copytree(result['folder'],prior/'models'/result['folder'].name)
        summaries,support=m.evaluate(ref,patients,args);m.project(ref,patients,args,support)
        import pandas as pd
        pairs=pd.read_csv(base/'source_data/previous_vs_retrained.tsv',sep='\t')
        assert len(pairs)==5
        for row in pairs.itertuples():
            if row.method!='coverage_single_profile':assert abs(row.mean_paired_improvement)<1e-12
        common.write_json(base/'publication_decision.json',dict(decisions=[],figure4_changed=False))
        report.summarize()
        metrics=pd.read_csv(base/'source_data/classification_metrics.csv')
        assert (base/'figures/training_and_confusion_matrices.pdf').stat().st_size>1000
        epochs=pd.read_csv(base/'source_data/training_epochs.csv');assert len(epochs)==30
        evidence=dict(status='passed',models=30,epochs=len(epochs),paired_comparisons=len(pairs),confusion_rows=len(metrics),
            exact_frozen_model_parity=True,scope='CPU fixture tests the entire paired evaluation, patient projection, four strategy reports and confusion exports; not biological performance',completed_at=common.now())
        print(json.dumps(evidence,indent=2))
        common.write_json(common.BASE/'provenance/end_to_end_fixture.json',evidence)
