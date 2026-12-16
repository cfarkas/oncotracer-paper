#!/usr/bin/env python3
"""Rerun Sturgeon/MARLIN on completed whole-library candidate modBAMs.

Original classifier preprocessing and clinical domain gates are preserved.
No result is promoted to the paper by this script.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
PAPER = BASE.parents[1]
MODEL = PAPER.parent / 'resources/sturgeon_models/general.zip'
STURGEON = Path('LocalDisk66e19dbc80814b23/anaconda3/envs/sturgeon_py39/bin/sturgeon')
STURGEON_PYTHON = STURGEON.parent / 'python'
HELPER = PAPER / 'Fig1/scripts/lib/runners/sturgeon_stream_cpg_locked.py'
MARLIN = PAPER / 'Fig1/scripts/lib/runners/run_ont_marlin_leukemia.sh'
REF = PAPER / 'oncotracer_outputs/Illumina_Fresh/reference/references/samurai_hg38/genome.fa'
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
           MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1', RETICULATE_USE_MANAGED_VENV='no',
           RETICULATE_PYTHON='LocalDisk66e19dbc80814b23/anaconda3/envs/marlin/bin/python')


def stamp(path):
    path = Path(path).resolve()
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8388608), b''):
            h.update(block)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=h.hexdigest())


def run(command, log):
    with log.open('w') as handle:
        handle.write(json.dumps(list(map(str, command)))+'\n'); handle.flush()
        subprocess.run(list(map(str, command)), stdout=handle, stderr=subprocess.STDOUT, check=True, env=ENV)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--label', required=True)
    p.add_argument('--samples', nargs='+', required=True)
    p.add_argument('--workers', type=int, default=2)
    args = p.parse_args()
    if '/' in args.label or args.label.startswith('.') or not 1 <= args.workers <= 3:
        p.error('Invalid label or workers')
    plan = json.loads((PAPER / 'analyses/Fig1/methylation/run_plan.json').read_text())['commands']
    jobs = {j['library_id'].split(':', 1)[1]: j for j in plan}
    if not set(args.samples) <= jobs.keys():
        raise ValueError('Missing original clinical-domain classifier job')
    out = BASE / 'classifiers' / args.label
    out.mkdir(parents=True, exist_ok=True)
    baseline = pd.read_csv(BASE / 'source_data/classifier_native_replay_all.tsv', sep='\t').set_index('sample')
    model_info = stamp(MODEL)

    def classify(sid):
        original = jobs[sid]
        model = original['model']
        folder = BASE / 'full' / args.label / sid
        completed = folder / 'completed.json'
        record = json.loads(completed.read_text())
        if record['status'] != 'completed_candidate_not_promoted' or record['sample'] != sid:
            raise ValueError('Candidate calling incomplete')
        for item in record['outputs']:
            check = stamp(item['path'])
            if any(check[k] != item[k] for k in check):
                raise ValueError('Changed candidate call output')
        bam = folder / (sid + '.candidate.mod.sorted.bam')
        dest = out / sid
        dest.mkdir(exist_ok=True)
        receipt = dest / 'classification.json'
        identity = dict(call_receipt=stamp(completed), source_bam=stamp(bam), script=stamp(__file__),
                        model=model, original_job=original, model_weights=model_info if model=='Sturgeon' else None,
                        helper=stamp(HELPER if model=='Sturgeon' else MARLIN))
        if receipt.exists():
            previous = json.loads(receipt.read_text())
            if previous['inputs'] != identity or any(stamp(f['path']) != f for f in previous['outputs']):
                raise ValueError('Changed completed candidate classification')
            return previous['comparison']
        started = time.time()
        print(sid, model, 'whole-library candidate classification', flush=True)
        if model == 'Sturgeon':
            adjusted = dest / 'combined_modifications.bam'
            run(['modkit', 'adjust-mods', bam, adjusted, '--convert', 'h', 'm', '--threads', '4'], dest/'combine.log')
            run(['samtools', 'index', '-@', '4', adjusted], dest/'index.log')
            extract_dir = dest / 'extract'; extract_dir.mkdir(exist_ok=True)
            extracted = extract_dir / (sid + '.modkit_extract.txt')
            run(['modkit', 'extract', 'full', adjusted, extracted, '--cpg', '--reference', REF,
                 '--threads', '4', '--suppress-progress'], dest/'extract.log')
            beddir = dest / 'bed'
            run([STURGEON_PYTHON, HELPER, 'inputtobed', '-i', extract_dir, '-o', beddir,
                 '-s', 'modkit', '--reference-genome', 'hg38'], dest/'inputtobed.log')
            run([STURGEON, 'predict', '-i', beddir, '-o', dest/'predictions', '--model-files', MODEL], dest/'predict.log')
            predictions = list((dest/'predictions').glob('*.csv'))
            if len(predictions) != 1:
                raise ValueError('Unexpected Sturgeon prediction count')
            result = pd.read_csv(predictions[0]).iloc[0]
            classes = [c for c in result.index if c != 'number_probes']
            top = max(classes, key=lambda c: result[c]); score = float(result[top]); probes = int(result.number_probes)
            original_predictions = list((Path(original['output'])/'predictions').rglob('*.csv'))
            old_scores = pd.read_csv(original_predictions[0]).iloc[0][classes].astype(float)
            new_scores = result[classes].astype(float)
            derived_inputs = [beddir/'merged_probes_methyl_calls.bed']
        elif model == 'MARLIN':
            run(['bash', MARLIN, '--input', bam, '--output', dest, '--sample-names', sid,
                 '--threads', '4', '--cpu'], dest/'runner.log')
            predictions = list((dest/'predictions').glob('*.tsv'))
            result = pd.read_csv(dest/'predictions/top_prediction.tsv', sep='\t').iloc[0]
            top = result['class']; score = float(result.score); probes = int(result.covered_probes)
            old_scores = pd.read_csv(Path(original['output'])/'predictions/predictions_ranked.tsv', sep='\t').set_index('class').score
            new_scores = pd.read_csv(dest/'predictions/predictions_ranked.tsv', sep='\t').set_index('class').score
            derived_inputs = [dest/'marlin_bed'/(sid+'.marlin_input.bed')]
        else:
            raise ValueError('Unsupported classifier')
        if set(old_scores.index) != set(new_scores.index) or not 0 <= score <= 1 or probes <= 0:
            raise ValueError('Invalid candidate classifier output')
        prior = baseline.loc[sid]
        row = dict(sample=sid, model=model, caller=args.label, scope='whole original-library molecules',
                   original_top_class=prior.top_class, original_top_score=float(prior.top_score),
                   original_covered_probes=int(prior.covered_probes), candidate_top_class=top,
                   candidate_top_score=score, candidate_covered_probes=probes,
                   additional_covered_probes=probes-int(prior.covered_probes),
                   probe_change_percent=100*(probes/int(prior.covered_probes)-1),
                   top_class_changed=top!=prior.top_class,
                   maximum_class_score_difference=float(abs(new_scores-old_scores).max()),
                   independent_diagnostic_accuracy_established=False, promoted=False)
        receipt.write_text(json.dumps(dict(inputs=identity, comparison=row, outputs=[stamp(f) for f in predictions+derived_inputs],
                                          elapsed_seconds=time.time()-started), indent=2)+'\n')
        print(sid, row, flush=True)
        return row

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(classify, args.samples))
    pd.DataFrame(rows).to_csv(out/'classifier_comparison.tsv', sep='\t', index=False)


if __name__ == '__main__':
    main()
