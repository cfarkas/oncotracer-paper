"""Fit and evaluate the bulk variational experiment without modifying the frozen November benchmark."""
import argparse
import fcntl
import os
from pathlib import Path
import torch
from observations import OUT, HERE, ORIGINAL, bench, core
import model

RULE=dict(
    primary_candidate='adult_bulk_vae',ablation='bulk_vae',
    primary='1,728 previously published held-out mixtures. Original targets, donor IDs, masks and encoder predictions must match.',
    training='Fixed fold-specific encoder and constrained NNLS summarized per mixture. The supervised logistic-normal VAE uses a masked beta-binomial likelihood and a Gaussian KL. Adult-only decoder changes use donor-screened basophil markers and culture-related erythroid variation.',
    intervals='256 posterior draws; raw equal-tailed 90% and additive calibration on positive head-calibration cases within outer fitting groups. Frozen encoder saw these fitting groups. Report exact and historical +/-0.5 percentage-point coverage and widths.',
    gates=['Lower pooled mean and median fine TV than the displayed encoder-decoder and both historical NNLS controls',
           'Lower mean in each original outer fold than all three comparators',
           'Macro absent-state FPR at 5% no more than 1 percentage point higher than each comparator',
           'Lower independent GSE35069 mean than each comparator','All 12 clinical libraries assessable'],
    external='GSE35069 is completely excluded from fitting the promotion candidate. GSE184269 unseen donors are reported separately.',
    disclosure='This is a retrospective extension of an inspected benchmark. The new rule is recorded before new model evaluation, not before the original benchmark.',
    source_reference='https://docs.scvi-tools.org/en/latest/user_guide/models/methylvi.html',
    architecture='Custom bulk mixture VAE inspired by MethylVI. The original single-cell scvi-tools implementation is not used as a bulk deconvolution estimator.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['fit','evaluate'])
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rule=OUT/'decision_rule.json'
        refs=core.load_json(OUT/'reference_preparation.json')
        for entry in refs['outputs']:core.verify(entry)
        inputs=[core.stamp(HERE/p) for p in ['observations.py','adult_references.py','model.py','run.py']]
        inputs += [core.stamp(OUT/'reference_preparation.json'),core.stamp(ORIGINAL/'provenance/decision_rule.json')]
        for part in bench.PARTITIONS:
            receipt=OUT/'observations'/part/'verified.json'
            for entry in core.load_json(receipt)['files']:core.verify(entry)
            inputs.append(core.stamp(receipt))
        if not rule.exists():
            if (OUT/'predictions').exists() or args.stage!='fit':raise ValueError('Missing pre-evaluation rule')
            core.write_json(rule,dict(created=core.now(),policy=RULE,inputs=inputs))
        else:
            saved=core.load_json(rule)
            if saved['inputs']!=inputs or saved['policy']!=RULE:raise ValueError('Changed inputs to the frozen experiment')
        adult=model.load(OUT/'adult_reference_data.npz')
        frozen=OUT/'frozen_models.json'
        if args.stage=='fit':
            if frozen.exists():
                for item in core.load_json(frozen)['frozen']:core.verify(item)
                return
            for part in bench.PARTITIONS:model.fit_partition(part,adult,args.device)
            files=sorted((OUT/'models').glob('*/*/*'))
            assert len(files)==16 and not (OUT/'predictions').exists()
            core.write_json(frozen,dict(completed=core.now(),rule=core.stamp(rule),frozen=[core.stamp(p) for p in files]))
        else:
            for item in core.load_json(frozen)['frozen']:core.verify(item)
            for part in bench.PARTITIONS:model.evaluate_partition(part,adult,args.device)
if __name__=='__main__':main()
