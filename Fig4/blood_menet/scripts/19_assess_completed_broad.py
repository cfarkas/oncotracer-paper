#!/usr/bin/env python3
"""Interim paired evaluation of completed broad models; never changes training outputs.

The frozen evaluator also emits reference-only fine-type NNLS comparisons.
No partially trained fine neural model is evaluated or promoted here.
"""
import argparse,json,os,sys
from pathlib import Path
import numpy as np
import torch
from retraining_common import *


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--destination',type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    a=p.parse_args();destination=a.destination.resolve()
    if destination==BASE:raise ValueError('Use a separate interim output directory')
    destination.mkdir(parents=True,exist_ok=True);(destination/'source_data').mkdir(exist_ok=True)
    (destination/'provenance').mkdir(exist_ok=True)
    if (destination/'completed.json').exists():raise ValueError('This interim assessment already completed')
    for name in ['inputs','models']:
        link=destination/name
        if link.exists() and link.resolve()!=(BASE/name).resolve():raise ValueError('Unexpected interim input link')
        if not link.exists():link.symlink_to(BASE/name,target_is_directory=True)
    module_name=module('16_train_coverage_robust.py','completed_broad_assessment')
    policy=json.loads((BASE/'inputs/policy.json').read_text())
    verify(policy['selection_and_simulation_script']);verify(policy['experiment_common'])
    for item in json.loads((BASE/'provenance/references.json').read_text())['outputs']:verify(item)
    receipts=[]
    for fold in range(3):
        for folder in [BASE,FROZEN]:
            receipt=folder/'models'/f'broad_coverage_flat_fold{fold}_seed{20261122+fold}'/'training.json'
            data=json.loads(receipt.read_text());verify(data['weights']);verify(data['feature_file']);receipts.append(stamp(receipt))
    torch.set_num_threads(4)
    if a.device.startswith('cuda'):torch.cuda.set_per_process_memory_fraction(.10)
    ref=load_npz(BASE/'inputs/references.npz');ref['fold']=ref['fold'].astype(int)
    patients=load_npz(BASE/'inputs/patients.npz')
    module_name.BASE=destination;module_name.configure(patients)
    module_name.methods_for_task=lambda task:['coverage_flat'] if task=='broad' else []
    write_json(destination/'provenance/launch.json',dict(started_at=now(),pid=os.getpid(),script=stamp(__file__),
        model_code=stamp(Path(__file__).with_name('16_train_coverage_robust.py')),receipts=receipts,
        scope='Completed broad neural models, and reference-only fine NNLS; all three held-out folds',
        patient_inputs_unchanged=True,training_job_untouched=True,device=a.device))
    args=argparse.Namespace(device=a.device,mixtures=48)
    summaries,support=module_name.evaluate(ref,patients,args)
    write_json(destination/'completed.json',dict(status='complete',completed_at=now(),summaries=summaries,
        results=[stamp(destination/'source_data'/n) for n in ['method_comparison.tsv','previous_vs_retrained.tsv','class_support.tsv']],
        fine_neural_comparison_complete=False,figure4_changed=False))
    print(json.dumps(summaries,indent=2),flush=True)

if __name__=='__main__':main()
