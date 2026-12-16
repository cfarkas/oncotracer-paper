#!/usr/bin/env python3
"""Evaluate all completed cross-validation fits while final ensembles train separately."""
import argparse,json,os
from pathlib import Path
import torch
from retraining_common import *


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--destination',type=Path,required=True)
    p.add_argument('--device',default='cuda:0');a=p.parse_args();destination=a.destination.resolve()
    if destination==BASE:raise ValueError('Use a separate assessment output directory')
    destination.mkdir(parents=True,exist_ok=True)
    for name in ['source_data','provenance']:(destination/name).mkdir(exist_ok=True)
    if (destination/'completed.json').exists():raise ValueError('Assessment already completed')
    for name in ['inputs','models']:
        link=destination/name
        if link.exists() and link.resolve()!=(BASE/name).resolve():raise ValueError('Unexpected input link')
        if not link.exists():link.symlink_to(BASE/name,target_is_directory=True)
    candidate=module('16_train_coverage_robust.py','completed_cv_assessment')
    policy=json.loads((BASE/'inputs/policy.json').read_text());verify(policy['selection_and_simulation_script']);verify(policy['experiment_common'])
    for item in json.loads((BASE/'provenance/references.json').read_text())['outputs']:verify(item)
    receipts=[]
    for task in ['broad','fine']:
        for method in candidate.methods_for_task(task):
            for fold in range(3):
                for folder,name in [(BASE,method),(FROZEN,candidate.previous_method(method))]:
                    receipt=folder/'models'/f'{task}_{name}_fold{fold}_seed{20261122+fold}'/'training.json'
                    data=json.loads(receipt.read_text());verify(data['weights']);verify(data['feature_file']);receipts.append(stamp(receipt))
    torch.set_num_threads(4)
    if a.device.startswith('cuda'):torch.cuda.set_per_process_memory_fraction(.10)
    ref=load_npz(BASE/'inputs/references.npz');ref['fold']=ref['fold'].astype(int);patients=load_npz(BASE/'inputs/patients.npz')
    candidate.BASE=destination;candidate.configure(patients)
    write_json(destination/'provenance/launch.json',dict(started_at=now(),pid=os.getpid(),script=stamp(__file__),
        model_code=stamp(Path(__file__).with_name('16_train_coverage_robust.py')),receipts=receipts,
        scope='All broad and fine outer validation fits; final patient ensembles are still training',device=a.device,training_job_untouched=True))
    summaries,support=candidate.evaluate(ref,patients,argparse.Namespace(device=a.device,mixtures=48))
    write_json(destination/'completed.json',dict(status='complete',completed_at=now(),summaries=summaries,
        results=[stamp(destination/'source_data'/n) for n in ['method_comparison.tsv','previous_vs_retrained.tsv','class_support.tsv']],
        fine_neural_comparison_complete=True,patient_ensembles_complete=False,figure4_changed=False))
    print(json.dumps(summaries,indent=2),flush=True)

if __name__=='__main__':main()
