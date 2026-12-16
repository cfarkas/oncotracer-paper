#!/usr/bin/env python3
"""Matched additional Dorado v4r1 pilot; original and SUP5.2 calls stay separate."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import pandas as pd
import pysam

BASE = Path(__file__).resolve().parents[1]
PUBLIC = BASE / 'raw_data/public_validation'
sys.path.insert(0, str(PUBLIC))
from export_control_dorado import export
from run_rockfish import file_info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples', nargs='+', required=True)
    p.add_argument('--batchsize', type=int, default=128)
    args = p.parse_args()
    model = PUBLIC / 'tools/dna_r10.4.1_e8.2_400bps_sup@v4.3.0'
    modified = PUBLIC / 'tools/dna_r10.4.1_e8.2_400bps_sup@v4.3.0_5mCG_5hmCG@v1'
    reference = BASE / 'inputs/pilot_chr20_chr21.fa'
    index = BASE / 'inputs/hg38_lr_hq.mmi'
    version = subprocess.run(['dorado', '--version'], capture_output=True, text=True, check=True)
    version = (version.stdout + version.stderr).strip().splitlines()[-1]
    if version != '1.1.1+3c7eef9':
        raise RuntimeError('Changed Dorado version')
    env = dict(os.environ, OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    weights = [file_info(f) for d in [model, modified] for f in sorted(d.rglob('*')) if f.is_file()]
    for sid in args.samples:
        folder = BASE / 'pilot' / sid
        out = folder / 'dorado_v4r1'
        out.mkdir(exist_ok=True)
        raw = folder / 'matched.pod5'
        bam = out / 'moves.bam'
        receipt = out / 'calling.json'
        command = ['dorado', 'basecaller', str(model), str(raw), '--modified-bases-models', str(modified),
                   '--modified-bases-threshold', '0', '--emit-moves', '--disable-read-splitting',
                   '--reference', str(index), '--mm2-opts', '-x lr:hq', '--device', 'cuda:0',
                   '--batchsize', str(args.batchsize)]
        identity = dict(raw=file_info(raw), models=weights, script=file_info(__file__),
                        index_receipt=file_info(index.with_suffix('.json')), command=command, dorado=version)
        if receipt.exists():
            old = json.loads(receipt.read_text())
            if old['inputs'] != identity or any(file_info(x['path']) != x for x in old['outputs']):
                raise RuntimeError('Changed completed v4r1 pilot ' + sid)
        else:
            started = time.time()
            unsorted = out / 'unsorted.bam'
            print(sid, 'v4r1 matched pilot', flush=True)
            with unsorted.open('wb') as dest, (out / 'calling.log').open('w') as log:
                subprocess.run(command, stdout=dest, stderr=log, env=env, check=True)
            subprocess.run(['samtools', 'sort', '-@', '4', '-o', str(bam), str(unsorted)], check=True)
            subprocess.run(['samtools', 'index', '-@', '4', str(bam)], check=True)
            cropped = out / 'chr20_chr21.bam'
            with pysam.AlignmentFile(bam) as reader, pysam.AlignmentFile(cropped, 'wb', header=reader.header) as writer:
                for read in reader:
                    if not read.is_unmapped and read.reference_name in {'chr20', 'chr21'}:
                        writer.write(read)
            receipt.write_text(json.dumps(dict(inputs=identity, outputs=[file_info(bam), file_info(cropped)],
                                              elapsed_seconds=time.time()-started), indent=2)+'\n')
            unsorted.unlink()
        export(sid, out / 'chr20_chr21.bam', reference, out / 'decoded', 'Dorado v4r1')
        fp = dict(calling=file_info(receipt), decoded=file_info(out / 'decoded/export.json'), script=file_info(__file__))
        output_receipt = out / 'export.json'
        if output_receipt.exists():
            old = json.loads(output_receipt.read_text())
            if old['fingerprint'] != fp or any(file_info(x['path']) != x for x in old['outputs']):
                raise RuntimeError('Changed completed v4r1 combined export ' + sid)
            continue
        frame = pd.read_csv(out / 'decoded/per_read_calls.tsv.gz', sep='\t')
        frame['prob_methylated'] = frame.prob_modified_combined
        frame['prob_unmodified'] = 1-frame.prob_methylated
        frame['confidence'] = np.maximum(frame.prob_methylated, frame.prob_unmodified)
        frame['high_confidence'] = frame.confidence >= .8
        frame['methylated_at_0_5'] = frame.prob_methylated >= .5
        target = out / 'per_read_calls.tsv.gz'
        frame.to_csv(target, sep='\t', index=False, compression='gzip')
        good = frame[frame.passes_core_qc & frame.high_confidence]
        counts = dict(qualified_read_calls=int(frame.passes_core_qc.sum()), confident_read_calls=len(good),
                      distinct_confident_CpGs=int(good.groupby(['contig', 'canonical_cpg_start_0based']).ngroups))
        output_receipt.write_text(json.dumps(dict(fingerprint=fp, outputs=[file_info(target)], counts=counts,
                                                 probability_target='5mC+5hmC; channels preserved',
                                                 scope='Identical matched raw molecules, chr20/21 pilot'), indent=2)+'\n')
        print(sid, counts, flush=True)


if __name__ == '__main__':
    main()
