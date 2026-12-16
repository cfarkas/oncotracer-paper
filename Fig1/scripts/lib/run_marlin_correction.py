#!/usr/bin/env python3
"""Reaggregate verified CpG pileups by unique MARLIN probe, then rerun inference."""
import argparse, concurrent.futures, datetime as dt, json, os, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from paper_data import PAPER, DATA, PROV, sha, stamp, read_table, table, write_json
from model_scope import marlin_eligible
HERE = Path(__file__).resolve().parent
ROOT = PAPER/'analyses/Fig1/marlin_correction_20261110'
RUNNER = HERE/'runners/run_ont_marlin_leukemia.sh'
HELPER = HERE/'runners/marlin_probe_aggregation.py'
NATIVE = HERE/'runners/native_marlin_prepare.R'
POLICY = 'MARLIN_native_exact_coordinate_join_strand_count_aggregation_v1'

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reuse-only', action='store_true')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--samples', nargs='+')
    args = p.parse_args()
    if not 1 <= args.workers <= 3: p.error('workers must be 1..3')
    source = json.loads((ROOT/'original_run_plan.json').read_text())
    jobs = {j['library_id']:j for j in source['commands'] if j['model']=='MARLIN'}
    from paper_data import paper_cohort
    native=paper_cohort.completed(PAPER)
    eligible = {r['library_id'] for r in read_table(DATA/'library_metadata.tsv') if r['sample'] not in native and marlin_eligible(r)}
    requested = {'ONT:'+s for s in args.samples} if args.samples else eligible
    if not requested <= eligible or not eligible <= jobs.keys(): raise ValueError('Missing or ineligible MARLIN input')
    assets = json.loads((PAPER/'scripts/locks/tools.json').read_text())['assets']
    for asset in assets:
        if '/MARLIN/' in asset['relative_path'] and sha(PAPER.parent/asset['relative_path']) != asset['sha256']: raise ValueError('MARLIN asset changed')
    embedded = RUNNER.read_text().split("cat > \"$CONVERT_PY\" <<'PYTHON'\n",1)[1].split('\nPYTHON',1)[0]
    if embedded.strip()!=HELPER.read_text().strip(): raise ValueError('Runner/helper mismatch')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', RETICULATE_PYTHON='LocalDisk66e19dbc80814b23/anaconda3/envs/marlin/bin/python', RETICULATE_USE_MANAGED_VENV='no')
    def process(key):
        old = jobs[key]; sample = key.partition(':')[2]; previous = Path(old['output']); dest = ROOT/sample
        original = json.loads((previous/'completed.json').read_text())
        if original['fingerprint']!=old['fingerprint']: raise ValueError('Original receipt mismatch: '+key)
        bam = Path(old['fingerprint']['input']['path']); stat = bam.stat()
        current = dict(path=str(bam),size=stat.st_size,mtime_ns=stat.st_mtime_ns,inode=stat.st_ino)
        if current != old['fingerprint']['input']: raise ValueError('Original modBAM changed: '+key)
        pileup = previous/'pileup'/(sample+'.modkit_marlin_probes.pileup')
        log = previous/'runner.log'
        if '--motif CG 0' not in log.read_text() or '--combine-mods' not in log.read_text(): raise ValueError('Unverified CpG pileup mode')
        fp = dict(old['fingerprint'], runner_sha256=sha(RUNNER), preprocessing_policy=POLICY, source_pileup=stamp(pileup), source_runner_log=stamp(log), aggregation_helper_sha256=sha(HELPER), native_parity_helper_sha256=sha(NATIVE))
        command = ['bash',str(RUNNER),'--input',str(pileup),'--output',str(dest),'--sample-names',sample,'--threads','4','--cpu']
        job = dict(old,output=str(dest),fingerprint=fp,command=command,source_job=old)
        completed = dest/'completed.json'
        if completed.exists():
            receipt = json.loads(completed.read_text())
            if receipt['fingerprint']==fp and all(sha(x['path'])==x['sha256'] for x in receipt['prediction_files']+receipt['conversion_outputs']):
                print(sample,'verified corrected MARLIN reused',flush=True); return job
            raise ValueError('Corrected MARLIN receipt changed; preserve/audit before rerunning '+sample)
        if args.reuse_only: raise ValueError('Corrected result unavailable: '+sample)
        dest.mkdir(exist_ok=True)
        print(sample,'native probe aggregation and inference',flush=True)
        with (dest/'runner.log').open('w') as output: subprocess.run(command,stdout=output,stderr=subprocess.STDOUT,env=env,check=True)
        probes = dest/'resources/marlin_v1.probes_hg38.bed'; native = dest/'native_reference.bed'
        with (dest/'native_parity.log').open('w') as output:
            subprocess.run(['LocalDisk66e19dbc80814b23/anaconda3/envs/marlin/bin/Rscript',str(NATIVE),'--bedmethyl',str(pileup),'--probes',str(probes),'--output',str(native)],stdout=output,stderr=subprocess.STDOUT,env=env,check=True)
        bed = dest/'marlin_bed'/(sample+'.marlin_input.bed')
        a = pd.read_csv(bed,sep='\t',header=None,index_col=4).sort_index(); b = pd.read_csv(native,sep='\t',header=None,index_col=4).sort_index()
        if a.index.duplicated().any() or not a.index.equals(b.index) or not np.array_equal(a[3].isna(),b[3].isna()) or not np.allclose(a[3],b[3],atol=1e-14,rtol=0,equal_nan=True): raise ValueError('Native CpG aggregation parity failed: '+sample)
        parity = dict(status='passed',unique_probes=len(a),covered_probes=int(a[3].notna().sum()),maximum_absolute_beta_difference=float(np.nanmax(abs(a[3]-b[3]))),helper=stamp(HELPER),native_reference_helper=stamp(NATIVE),input=stamp(pileup),outputs=[stamp(bed),stamp(native)])
        write_json(dest/'native_parity.json',parity)
        predictions = sorted((dest/'predictions').glob('*.tsv'))
        top = read_table(dest/'predictions/top_prediction.tsv')[0]
        write_json(completed,dict(completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),fingerprint=fp,prediction_files=[stamp(f) for f in predictions],conversion_outputs=[stamp(bed),stamp(dest/'native_parity.json')],covered_probes=int(top['covered_probes']),top_class=top['class'],top_score=float(top['score']),interpretation='Native MARLIN unique-probe aggregation; classifier output does not confirm a clinical diagnosis or genotype.'))
        print(sample,top['class'],top['score'],top['covered_probes'],'unique CpGs',flush=True)
        return job
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool: corrected=list(pool.map(process,sorted(requested)))
    write_json(ROOT/'run_plan.json',dict(commands=corrected,policy=POLICY,script=stamp(Path(__file__)),source=stamp(ROOT/'original_run_plan.json')))
    if requested==eligible:
        plan_path=PAPER/'analyses/Fig1/methylation/run_plan.json'; plan=json.loads(plan_path.read_text())
        plan['commands']=[j for j in plan['commands'] if j['model']!='MARLIN']+corrected
        plan['MARLIN_preprocessing_policy']=POLICY;plan['MARLIN_correction_source']=str(ROOT/'run_plan.json')
        write_json(plan_path,plan)
    summary=[]
    for job in corrected:
        key=job['library_id']; old=jobs[key]
        previous=read_table(Path(old['output'])/'predictions/top_prediction.tsv')[0]
        now=read_table(Path(job['output'])/'predictions/top_prediction.tsv')[0]
        summary.append(dict(library_id=key,old_class=previous['class'],old_score=previous['score'],old_covered_probes=previous['covered_probes'],corrected_class=now['class'],corrected_score=now['score'],corrected_covered_probes=now['covered_probes'],native_aggregation_parity='passed',receipt=str(Path(job['output'])/'completed.json')))
    table(DATA/'marlin_cpg_correction.tsv',summary)
    write_json(PROV/'marlin_cpg_correction.json',dict(policy=POLICY,script=stamp(Path(__file__)),helper=stamp(HELPER),runner=stamp(RUNNER),summary=stamp(DATA/'marlin_cpg_correction.tsv'),native_parity=[stamp(Path(j['output'])/'native_parity.json') for j in corrected],reason='Previous converter duplicated both strand annotations and R match() kept the first, discarding second-strand-only probes; interval overlap also admitted adjacent sites. Corrected processing joins exact CpG coordinates and sums modified/valid counts by unique probe ID.',reported_class='HOXA/B-activated AML, group 4',publication='https://www.nature.com/articles/s41588-025-02321-z'))
if __name__=='__main__':main()
