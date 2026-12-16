#!/usr/bin/env python3
"""Rebasecall matched raw signals with pinned local SUP and CpG models, retaining moves.

This is a second Dorado arm. Eight original libraries used HAC/all-context models;
therefore differences from those originals are not attributed solely to Rockfish.
The original matched BAMs are never overwritten.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

LEGACY_SCRIPT_SHA = '59a262c6483f196dfc505f6331b87f4ef1b9f47f1262dbbb26e00e24702d967b'
BASE = Path(__file__).resolve().parents[1]
PAPER = BASE.parent.parent
MODEL = PAPER.parent / 'tools/dorado_models/dna_r10.4.1_e8.2_400bps_sup@v5.2.0'
MOD = PAPER.parent / 'tools/dorado_models/dna_r10.4.1_e8.2_400bps_sup@v5.2.0_5mCG_5hmCG@v2'
REF = PAPER / 'oncotracer_outputs/Illumina_Fresh/reference/references/samurai_hg38/genome.fa'


def stamp(path, hashed=True):
    path = Path(path).resolve()
    st = path.stat()
    out = dict(path=str(path), bytes=st.st_size, mtime_ns=st.st_mtime_ns)
    if hashed:
        h = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(8*1024*1024), b''):
                h.update(block)
        out['sha256'] = h.hexdigest()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples', nargs='+', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batchsize', type=int, default=128)
    args = p.parse_args()
    env = dict(os.environ, OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    version = subprocess.run(['dorado','--version'],capture_output=True,text=True,check=True)
    for sample in args.samples:
        folder = BASE/'pilot'/sample
        raw = folder/'matched.pod5'
        if not raw.exists():
            print(sample,'not prepared',flush=True)
            continue
        bam = folder/'dorado_moves.bam'
        receipt = folder/'dorado_moves.json'
        command = ['dorado','basecaller',str(MODEL),str(raw),'--modified-bases-models',str(MOD),
                   '--modified-bases-threshold','0','--emit-moves','--disable-read-splitting',
                   '--reference',str(REF),'--device',args.device,'--batchsize',str(args.batchsize)]
        fp = dict(command=command, raw=stamp(raw), models=[stamp(f) for m in [MODEL,MOD]
                  for f in sorted(m.rglob('*')) if f.is_file()], reference=stamp(REF,False),
                  script=stamp(__file__), dorado_version=(version.stdout+version.stderr).strip().splitlines()[-1])
        if receipt.exists():
            old = json.loads(receipt.read_text())
            comparable = dict(old['inputs'])
            comparable['dorado_version'] = comparable['dorado_version'].splitlines()[-1]
            if comparable['script']['sha256'] == LEGACY_SCRIPT_SHA:
                # One audited change: ignore Dorado's timestamped startup line.
                frozen = BASE/'provenance/frozen_sources'/(LEGACY_SCRIPT_SHA+'.py')
                if stamp(frozen)['sha256'] != LEGACY_SCRIPT_SHA:
                    raise RuntimeError('Missing original calling source')
                comparable['script'] = fp['script']
            if comparable==fp and all(stamp(f['path'])==f for f in old['outputs']):
                print(sample,'verified Dorado cache',flush=True)
                continue
            raise RuntimeError('Changed existing Dorado pilot; audit before replacing '+sample)
        t = time.monotonic()
        unsorted = folder/'dorado_moves.unsorted.bam'
        print(sample,'SUP + CpG models, moves, all probabilities',flush=True)
        with unsorted.open('wb') as out, (folder/'dorado_basecall.log').open('w') as log:
            subprocess.run(command,stdout=out,stderr=log,env=env,check=True)
        subprocess.run(['samtools','sort','-@','4','-o',str(bam),str(unsorted)],check=True,env=env)
        subprocess.run(['samtools','index','-@','4',str(bam)],check=True,env=env)
        subprocess.run(['samtools','quickcheck',str(bam)],check=True,env=env)
        receipt.write_text(json.dumps(dict(inputs=fp, outputs=[stamp(bam),stamp(str(bam)+'.bai')],
           elapsed_seconds=round(time.monotonic()-t,2), policy='SUPv5.2_CpG5mC5hmCv2_threshold0_moves_no_splitting',
           scope='Matched-read pilot; baseline HAC/SUP differences audited separately'),indent=2)+'\n')
        unsorted.unlink()
        print(sample,'completed',round(time.monotonic()-t,1),'seconds',flush=True)

if __name__=='__main__':
    main()
