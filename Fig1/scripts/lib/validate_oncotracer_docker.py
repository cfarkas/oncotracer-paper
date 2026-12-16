#!/usr/bin/env python3
"""Verify native/container scientific parity for the Figure 1 correction candidate."""
import argparse, csv, json, math
from pathlib import Path
from paper_data import PAPER, stamp, write_json, sha

def rows(path):
    with path.open() as handle:return list(csv.DictReader(handle,delimiter='\t'))

def validate(output):
    docker=output/'docker_validation/results/08_ichorcna_fallback'
    native=output/'cna_rescue_candidate/08_ichorcna_fallback'
    d={r['sample']:r for r in json.loads((docker/'summary.json').read_text())['samples']}
    n={r['sample']:r for r in json.loads((native/'summary.json').read_text())['samples']}
    expected={'LocalStudy82fd026e552a04d5':'not_assessable','LocalStudyba5a4ba21eee0c65':'not_assessable','LocalStudy6f449086d666035d':'primary_retained','LocalStudy20879c1ee3b8323a':'assessable_coarse_relative_profile'}
    proofs=[stamp(docker/'summary.json'),stamp(native/'summary.json')];delta=0.0
    for sample,status in expected.items():
        if d[sample]['status']!=status or n[sample]['status']!=status:raise ValueError('Native/container disposition differs: '+sample)
        if status=='primary_retained':continue
        left=native/sample/'receipt.json';right=docker/sample/'receipt.json'
        a=json.loads(left.read_text());b=json.loads(right.read_text())
        for receipt,data in [(left,a),(right,b)]:
            for relative,checksum in data['outputs'].items():
                if sha(receipt.parent/relative)!=checksum:raise ValueError('Rescue evidence checksum differs: '+str(receipt.parent/relative))
        if a['fingerprint']['scripts']!=b['fingerprint']['scripts'] or a['fingerprint']['assets']!=b['fingerprint']['assets']:raise ValueError('Native/container methods differ')
        if a['fingerprint']['bam']!=b['fingerprint']['bam']:raise ValueError('Native/container source BAM differs')
        if a['result']['usable_reads']!=b['result']['usable_reads']:raise ValueError('Native/container filtered read count differs')
        proofs.extend([stamp(left),stamp(right)])
        for key in ['profile_QC','second_resolution_QC']:
            if key in a['result']:
                for name,value in a['result'][key].items():
                    if abs(value-b['result'][key][name])>1e-10:raise ValueError('Native/container QC differs')
        for resolution in ['500','1000']:
            first=native/sample/(resolution+'kb')/'fit'/(sample+'.correctedDepth.txt')
            second=docker/sample/(resolution+'kb')/'fit'/(sample+'.correctedDepth.txt')
            if not first.exists() and not second.exists():continue
            x,y=rows(first),rows(second)
            if len(x)!=len(y):raise ValueError('Native/container bin count differs')
            for u,v in zip(x,y):
                if any(u[k]!=v[k] for k in ['chr','start','end']):raise ValueError('Native/container bin coordinates differ')
                def number(text):
                    try:return float(text)
                    except ValueError:return float('nan')
                l,r=number(u['log2_TNratio_corrected']),number(v['log2_TNratio_corrected'])
                if math.isfinite(l)!=math.isfinite(r):raise ValueError('Native/container missing bins differ')
                if math.isfinite(l):delta=max(delta,abs(l-r))
            proofs.extend([stamp(first),stamp(second)])
    if delta>1e-10:raise ValueError('Native/container normalized depth differs: '+str(delta))
    a=rows(native/'LocalStudy20879c1ee3b8323a/supported_relative_events.tsv');b=rows(docker/'LocalStudy20879c1ee3b8323a/supported_relative_events.tsv')
    keys=['chrom','start','end','state']
    if len(a)!=16 or [{k:r[k] for k in keys} for r in a]!=[{k:r[k] for k in keys} for r in b]:raise ValueError('Native/container relative events differ')
    if n['LocalStudy82fd026e552a04d5']['usable_reads']!=923 or n['LocalStudy20879c1ee3b8323a']['usable_reads']!=216609:raise ValueError('Expected read-count checks differ')
    native_owner=json.loads((native.parent/'.oncotracer-native/output-owner.json').read_text())['runtime_identity']
    docker_owner=json.loads((docker.parent/'.oncotracer-native/output-owner.json').read_text())['runtime_identity']
    for key in ['binary_sha256','source_commit','source_sha256','source_tree_dirty']:
        if native_owner[key]!=docker_owner[key]:raise ValueError('Native/container executable provenance differs')
    proof=dict(status='passed',cases=expected,LocalStudy98e0cfe40188028d_regions=16,LocalStudy98e0cfe40188028d_usable_reads=216609,LocalStudy1a93018a028b06dd_usable_reads=923,
       maximum_normalized_depth_difference=delta,scientific_scripts_identical=True,reference_assets_identical=True,
       binary_sha256=native_owner['binary_sha256'],source_commit=native_owner['source_commit'],inputs=proofs,script=stamp(Path(__file__)))
    write_json(output/'docker_native_parity.json',proof)
    print('Native/container parity passed; maximum normalized-depth difference:',delta,flush=True)
    return proof

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=PAPER/'analyses/Fig1/oncotracer_native_20261110')
    validate(parser.parse_args().output)
