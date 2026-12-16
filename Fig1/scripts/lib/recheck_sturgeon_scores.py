#!/usr/bin/env python3
"""Recalculate all included CNS Sturgeon scores from verified CpG-only BEDs."""
import argparse, concurrent.futures, datetime as dt, json, os, subprocess
from pathlib import Path
import numpy as np
from paper_data import PAPER, DATA, PROV, read_table, table, write_json, stamp, sha
from model_scope import sturgeon_eligible
ROOT=PAPER/'analyses/Fig1/sturgeon_score_recheck_20261110'
MODEL=PAPER.parent/'resources/sturgeon_models/general.zip'
EXECUTABLE=Path('LocalDisk66e19dbc80814b23/anaconda3/envs/sturgeon_py39/bin/sturgeon')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--reuse-only',action='store_true');parser.add_argument('--workers',type=int,default=3);args=parser.parse_args()
    if not 1<=args.workers<=3:parser.error('workers must be 1..3')
    ROOT.mkdir(exist_ok=True)
    from paper_data import paper_cohort
    native=paper_cohort.completed(PAPER)
    included={r['library_id'] for r in read_table(DATA/'library_metadata.tsv') if r['sample'] not in native and sturgeon_eligible(r)}
    plan=json.loads((PAPER/'analyses/Fig1/cns_corrected/run_plan.json').read_text())
    jobs=[j for j in plan['commands'] if j['library_id'] in included]
    if {j['library_id'] for j in jobs}!=included:raise ValueError('Missing CNS input')
    model_sha=sha(MODEL)
    env=dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
    def process(job):
        key=job['library_id'];sample=key.partition(':')[2];source=Path(job['output']);dest=ROOT/sample;dest.mkdir(exist_ok=True)
        original=json.loads((source/'completed.json').read_text())
        if original['fingerprint']!=job['fingerprint'] or original['fingerprint']['model_sha256']!=model_sha or original['fingerprint']['preprocessing_policy']!='hg38_reference_CpG_only_modkit_h_plus_m_v1':raise ValueError('Unverified CNS provenance')
        if any(sha(x['path'])!=x['sha256'] for x in original['prediction_files']):raise ValueError('Original CNS score changed')
        bed=source/'sturgeon_bed'/sample/'merged_probes_methyl_calls.bed'
        fp=dict(corrected_source_receipt=stamp(source/'completed.json'),bed=stamp(bed),model_sha256=model_sha,executable=stamp(EXECUTABLE),environment_lock=stamp(PAPER/'scripts/locks/sturgeon_py39-linux-64.explicit.txt'))
        receipt=dest/'recalculated.json'
        if receipt.exists():
            old=json.loads(receipt.read_text())
            if old['fingerprint']==fp and all(sha(x['path'])==x['sha256'] for x in old['prediction_files']):print(sample,'verified Sturgeon recalculation reused',flush=True);return old['summary']
            raise ValueError('Sturgeon recalculation provenance changed')
        if args.reuse_only:raise ValueError('Missing recalculated Sturgeon score: '+sample)
        command=[str(EXECUTABLE),'predict','-i',str(bed.parent),'-o',str(dest/'predictions'),'--model-files',str(MODEL)]
        print(sample,'recalculating Sturgeon',flush=True)
        with (dest/'predict.log').open('w') as output:subprocess.run(command,stdout=output,stderr=subprocess.STDOUT,env=env,check=True)
        files=sorted((dest/'predictions').rglob('*.csv'))
        if len(files)!=1:raise ValueError('Unexpected prediction count')
        before=read_table(original['prediction_files'][0]['path'],',')[0];after=read_table(files[0],',')[0]
        if before.keys()!=after.keys():raise ValueError('Changed Sturgeon class set')
        classes=[k for k in before if k!='number_probes'];delta=max(abs(float(before[k])-float(after[k])) for k in classes)
        if before['number_probes']!=after['number_probes'] or delta>1e-7:raise ValueError('Sturgeon score replay differs; investigate before figure export')
        top=max(classes,key=lambda k:float(after[k]));summary=dict(library_id=key,model='Sturgeon',top_class=top,top_score=after[top],covered_probes=after['number_probes'],maximum_score_difference=delta,status='recalculated_matches_corrected_input')
        write_json(receipt,dict(completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),fingerprint=fp,command=command,prediction_files=[stamp(f) for f in files],summary=summary))
        print(sample,top,after[top],after['number_probes'],'CpGs',flush=True)
        return summary
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:rows=list(pool.map(process,jobs))
    table(DATA/'sturgeon_score_recalculation.tsv',rows)
    write_json(PROV/'sturgeon_score_recalculation.json',dict(script=stamp(Path(__file__)),output=stamp(DATA/'sturgeon_score_recalculation.tsv'),receipts=[stamp(ROOT/r['library_id'].partition(':')[2]/'recalculated.json') for r in rows],status='all_included_CNS_scores_recalculated_and_match',policy='Native Sturgeon prediction on its own verified reference-CpG-only inputs; MARLIN-specific strand aggregation is not substituted for Sturgeon preprocessing.'))
if __name__=='__main__':main()
