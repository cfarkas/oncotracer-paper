#!/usr/bin/env python3
"""Explain read/CpG opportunities lost before Rockfish's prediction output.

Reproduce only the pinned caller's candidate window eligibility. No prediction
or genomic methylation is imputed; unexpected missing outputs are reported.
"""
import argparse
import collections
import csv
import gzip
import json
from pathlib import Path
import re
import time

import numpy as np
import pysam
from run_rockfish import file_info

BASE=Path(__file__).resolve().parents[1]


def audit(directory):
    provenance=directory/'rockfish_run_provenance.json'
    report=json.loads(provenance.read_text())
    if report['status']!='complete':raise RuntimeError(f'Incomplete caller run: {directory}')
    bam=Path(report['bam']['path'])
    if report['bam']!=file_info(bam):raise RuntimeError(f'Input BAM has changed: {bam}')
    predictions=collections.defaultdict(set)
    with open(report['predictions']['path']) as handle:
        for row in csv.DictReader(handle,delimiter='\t'):
            predictions[row['read_id']].add(int(row['pos']))
    sample=report['parameters']['sample']
    totals=collections.Counter();status_counts=collections.Counter()
    fields=['sample','read_id','read_length','CG_motifs_in_read','edge_excluded_CG',
            'signal_length_excluded_CG','eligible_windows','emitted_predictions',
            'eligible_windows_without_prediction','predictions_outside_expected_windows','status']
    output=directory/'rockfish_feature_audit.tsv.gz'
    with pysam.AlignmentFile(bam,'rb',check_sq=False) as reader, gzip.open(output,'wt') as handle:
        writer=csv.DictWriter(handle,delimiter='\t',fieldnames=fields,lineterminator='\n');writer.writeheader()
        for read in reader:
            if read.is_secondary or read.is_supplementary:continue
            sequence=read.get_forward_sequence() or ''
            positions=[match.start() for match in re.finditer('CG',sequence,re.I)]
            mv=read.get_tag('mv');stride=mv[0]
            seq_to_signal=np.flatnonzero(np.r_[mv[1:],1])*stride
            edge=0;signal=0;eligible=set()
            for position in positions:
                if position<15 or position>=len(sequence)-15:
                    edge+=1;continue
                nblocks=(seq_to_signal[position+16]-seq_to_signal[position-15])//stride
                if nblocks<3 or nblocks>248:
                    signal+=1;continue
                eligible.add(position)
            emitted=predictions.pop(read.query_name,set())
            missing=len(eligible-emitted);unexpected=len(emitted-eligible)
            if not positions:status='no_CG_in_basecalled_read'
            elif edge==len(positions):status='all_CG_at_read_edges'
            elif not eligible:status='all_internal_CG_fail_signal_length_filter'
            elif missing:status='eligible_window_missing_prediction'
            else:status='all_eligible_windows_predicted'
            row=dict(zip(fields,[sample,read.query_name,len(sequence),len(positions),edge,signal,len(eligible),
                                len(emitted),missing,unexpected,status]))
            writer.writerow(row);status_counts[status]+=1;totals['primary_reads']+=1
            for key in fields[3:-1]:totals[key]+=row[key]
    totals['prediction_read_ids_not_in_BAM']=len(predictions)
    metadata={'sample':sample,'method':'Rockfish','counts':dict(totals),'read_status_counts':dict(status_counts),
              'scope':'Basecalled CG motif/window eligibility before reference and quality filtering',
              'window_bases':31,'edge_flank_bases':15,'minimum_move_blocks':3,'maximum_move_blocks':248,
              'caller_commit':report['source_commit'],'bam':file_info(bam),
              'predictions':report['predictions'],'script':file_info(__file__),'output':file_info(output),
              'interpretation':'Missing eligible windows are reported, never imputed. Signal normalization can additionally fail upstream.'}
    (directory/'rockfish_feature_audit.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(sample,json.dumps(dict(totals),sort_keys=True),flush=True)
    if totals['eligible_windows_without_prediction'] or totals['predictions_outside_expected_windows'] or totals['prediction_read_ids_not_in_BAM']:
        raise RuntimeError(f'Unexplained Rockfish prediction exclusions for {sample}; inspect feature audit.')
    return metadata


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples',nargs='+',help='Default: all study libraries')
    parser.add_argument('--wait-for-complete',action='store_true')
    parser.add_argument('--timeout',type=int,default=7200)
    args=parser.parse_args()
    if args.samples:
        samples=args.samples
    else:
        with (BASE.parent/'source_data/library_inventory.tsv').open() as handle:
            samples=[row['sample'] for row in csv.DictReader(handle,delimiter='\t')]
    rows=[]
    for sample in samples:
        directory=BASE/'raw_data/rockfish/pilot'/sample
        started=time.monotonic()
        while True:
            try:
                state=json.loads((directory/'rockfish_run_provenance.json').read_text()).get('status')
            except (FileNotFoundError,json.JSONDecodeError):
                state=None
            if state=='complete':break
            if state=='failed' or not args.wait_for_complete or time.monotonic()-started>args.timeout:
                raise RuntimeError(f'Caller unavailable for audit: {sample}, status={state}')
            time.sleep(30)
        result=audit(directory)
        rows.append(dict(sample=sample,**result['counts'],**result['read_status_counts']))
    columns=list(dict.fromkeys(key for row in rows for key in row))
    suffix='_'+'_'.join(args.samples) if args.samples else ''
    with (BASE/'source_data'/f'rockfish_feature_summary{suffix}.tsv').open('w') as handle:
        writer=csv.DictWriter(handle,delimiter='\t',fieldnames=columns,lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


if __name__=='__main__':main()
