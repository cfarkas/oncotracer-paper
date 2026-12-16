#!/usr/bin/env python3
"""Run the coordinated matched-read Rockfish pilot, sequentially on one GPU."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from run_rockfish import file_info

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'Fig4/cpg_calling'
PYTHON=BASE/'tools/rockfish/env/bin/python'
WRAPPER=BASE/'scripts/run_rockfish.py'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples',nargs='+',help='Default: all study libraries')
    parser.add_argument('--reference',type=Path,default=ROOT/'oncotracer_outputs/Illumina_Fresh/reference/references/samurai_hg38/genome.fa')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--batch-size',type=int,default=256)
    parser.add_argument('--device',default='0')
    parser.add_argument('--resume',action='store_true',help='Reuse only completed matching-input outputs with valid checksums')
    parser.add_argument('--wait-for-ready',action='store_true',help='Wait for each upstream Dorado completion receipt')
    parser.add_argument('--ready-timeout',type=int,default=7200,help='Maximum seconds to wait per library')
    args=parser.parse_args()
    with (ROOT/'Fig4/source_data/library_inventory.tsv').open() as f:
        inventory=list(csv.DictReader(f,delimiter='\t'))
    if args.samples:
        unknown=set(args.samples)-{r['sample'] for r in inventory}
        if unknown:parser.error(f'Unknown libraries: {sorted(unknown)}')
        inventory=[r for r in inventory if r['sample'] in args.samples]
    if not args.wait_for_ready:
        for row in inventory:
            directory=BASE/'pilot'/row['sample']
            for name in ['matched.pod5','dorado_moves.bam','dorado_moves.bam.bai','dorado_moves.json','preparation.json']:
                if not (directory/name).exists():
                    parser.error(f'Matched pilot is not ready: {directory/name}')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
             PYTHONDONTWRITEBYTECODE='1',WANDB_MODE='disabled',MPLBACKEND='Agg')
    results=[]
    for row in inventory:
        sample=row['sample']; directory=BASE/'pilot'/sample
        started=time.monotonic()
        while not (directory/'dorado_moves.json').exists():
            if not args.wait_for_ready or time.monotonic()-started>args.ready_timeout:
                raise RuntimeError(f'No finalized Dorado receipt for {sample}')
            print(f'{sample}: waiting for finalized Dorado receipt',flush=True)
            time.sleep(30)
        upstream=json.loads((directory/'dorado_moves.json').read_text())
        for item in upstream['outputs']:
            if item!=file_info(item['path']):
                raise RuntimeError(f'Upstream Dorado output differs from receipt: {item["path"]}')
        if upstream['inputs']['raw']!=file_info(directory/'matched.pod5'):
            raise RuntimeError(f'POD5 differs from Dorado receipt for {sample}')
        output=BASE/'raw_data/rockfish/pilot'/sample
        provenance=output/'rockfish_run_provenance.json'
        cached=False
        if args.resume and provenance.exists():
            prior=json.loads(provenance.read_text())
            if prior.get('status')=='complete':
                if prior['bam']!=file_info(directory/'dorado_moves.bam'):
                    raise RuntimeError(f'BAM changed for cached sample {sample}; choose a new output directory.')
                if prior['model']!=file_info(BASE/'tools/rockfish/models/rf_5kHz.ckpt'):
                    raise RuntimeError(f'Rockfish model changed for cached sample {sample}.')
                if prior['reference']!=file_info(args.reference,False) or prior['reference_fai']!=file_info(str(args.reference)+'.fai'):
                    raise RuntimeError(f'Reference changed for cached sample {sample}.')
                if prior.get('wrapper')!=file_info(WRAPPER):
                    raise RuntimeError(f'Rockfish wrapper changed for cached sample {sample}; re-export explicitly.')
                for item in prior['preflight']['pod5_files']:
                    actual=file_info(item['path'])
                    if any(actual[k]!=item[k] for k in actual):
                        raise RuntimeError(f'POD5 changed for cached sample {sample}.')
                for item in [prior['predictions'],*prior['export']['files']]:
                    if item!=file_info(item['path']):
                        raise RuntimeError(f'Cached Rockfish output changed: {item["path"]}')
                cached=True
        if not cached:
            command=[str(PYTHON),str(WRAPPER),'--sample',sample,'--pod5',str(directory/'matched.pod5'),
                     '--bam',str(directory/'dorado_moves.bam'),'--reference',str(args.reference),
                     '--output',str(output),'--workers',str(args.workers),'--batch-size',str(args.batch_size),
                     '--device',args.device]
            print(f'{sample}: starting Rockfish',flush=True)
            subprocess.run(command,check=True,env=env)
        report=json.loads(provenance.read_text())
        if report['status']!='complete':raise RuntimeError(f'Incomplete Rockfish result: {sample}')
        preparation=json.loads((directory/'preparation.json').read_text())
        summary=dict(sample=sample,domain=row['domain'],method='Rockfish',scope='matched chr20/chr21-read pilot',
                     input_reads=preparation['summary']['matched_signal_reads'],
                     **report['export']['counts'],upstream_feature_errors=report.get('upstream_feature_error_messages',0),
                     reused_verified_cache=cached,provenance=str(provenance.relative_to(ROOT)))
        results.append(summary)
        print(f'{sample}: complete; {summary.get("distinct_high_confidence_cpg_dyads",0)} high-confidence CpG dyads',flush=True)
    columns=list(dict.fromkeys(key for row in results for key in row))
    suffix='_'+'_'.join(args.samples) if args.samples else ''
    destination=BASE/'source_data'/f'rockfish_pilot_summary{suffix}.tsv'
    with destination.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=columns,delimiter='\t',lineterminator='\n')
        writer.writeheader();writer.writerows(results)
    print(destination)


if __name__=='__main__':main()
