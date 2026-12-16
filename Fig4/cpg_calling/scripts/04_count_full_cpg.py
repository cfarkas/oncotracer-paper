#!/usr/bin/env python3
"""Count observed whole-autosome CpG dyads in original and candidate modBAMs.

SAM MM/ML decoding preserves explicit calls and MM-dot implicit canonical calls.
The decoder is checked independently against modkit on matched original and new
pilot BAMs before whole-library use. Output probabilities combine m+h.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import time
import numpy as np
import pandas as pd
import pysam

BASE=Path(__file__).resolve().parents[1]
REF=BASE.parents[1]/'oncotracer_outputs/Illumina_Fresh/reference/references/samurai_hg38/genome.fa'
CHROMS=['chr'+str(i) for i in range(1,23)]
PAT=re.compile('CG')


def stamp(path):
    path=Path(path).resolve();h=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(8388608),b''):h.update(block)
    return dict(path=str(path),bytes=path.stat().st_size,sha256=h.hexdigest())


def decode_read(read, reference_sequence):
    if read.flag&3844 or read.mapping_quality<20 or not read.has_tag('MM'):return []
    groups={}
    for block in read.get_tag('MM').split(';'):
        match=re.fullmatch(r'C\+([a-z]+)([.?]?)',block.split(',')[0])
        if match:
            for mod in match[1]:groups[mod]=match[2] or '.'
    if not {'m','h'}<=groups.keys():return []
    values=read.modified_bases_forward or {}
    probabilities={m:dict(values.get(('C',0,m),[])) for m in ['m','h']}
    sequence=(read.get_forward_sequence() or '').upper()
    positions=read.get_reference_positions(full_length=True)
    qualities=read.query_qualities
    if qualities is None:return []
    result=[]
    for match in PAT.finditer(sequence):
        pos=match.start();q=len(sequence)-1-pos if read.is_reverse else pos
        if qualities[q]<20 or positions[q] is None:continue
        cpg=positions[q]-int(read.is_reverse)
        if cpg<0 or reference_sequence[cpg:cpg+2].upper()!='CG':continue
        decoded=[];implicit=False
        for mod in ['m','h']:
            value=probabilities[mod].get(pos)
            if value is None:
                decoded.append(0. if groups[mod]=='.' else np.nan);implicit |= groups[mod]=='.'
            else:decoded.append((value+.5)/256 if value>=0 else np.nan)
        if not np.isfinite(decoded).all():continue
        total=min(1.,sum(decoded));confidence=max(total,1-total)
        result.append((cpg,decoded[0],decoded[1],total,confidence,int(implicit)))
    return result


def check_decoder():
    records=[]
    for sid,arm,bam_name in [('LocalLocal2a9e7f04d339fba9','standard','standard.bam'),('LocalStudy83a15a5ff7b6633c','standard','standard.bam'),
                             ('LocalStudy83a15a5ff7b6633c','dorado_sup','dorado_moves.bam'),('LocalStudy83a15a5ff7b6633c','dorado_v4r1','dorado_v4r1/moves.bam')]:
        folder=BASE/'pilot'/sid
        source=folder/arm/'per_read_calls.tsv.gz'
        if not source.exists():raise FileNotFoundError('Complete additional caller pilot before full decoder validation')
        observed=pd.read_csv(source,sep='\t')
        observed=observed[observed.passes_core_qc & observed.contig.isin(['chr20','chr21'])]
        expected=[]
        with pysam.AlignmentFile(folder/bam_name) as reader,pysam.FastaFile(str(REF)) as ref:
            sequences={c:ref.fetch(c) for c in ['chr20','chr21']}
            for read in reader:
                if read.is_unmapped or read.reference_name not in sequences:continue
                for cpg,m,h,total,conf,implicit in decode_read(read,sequences[read.reference_name]):
                    expected.append((read.query_name,read.reference_name,cpg,m,h,total,conf))
        keys=['read_id','contig','canonical_cpg_start_0based']
        expected=pd.DataFrame(expected,columns=keys+['expected_m','expected_h','expected_total','expected_confidence'])
        merged=expected.merge(observed,on=keys,how='outer',indicator=True,validate='one_to_one')
        if not merged['_merge'].eq('both').all():raise AssertionError('Full decoder coordinate mismatch '+sid+' '+arm)
        delta=max(float(abs(merged.expected_m-merged.prob_5mC).max()),float(abs(merged.expected_h-merged.prob_5hmC).max()))
        if delta>1e-6 or not np.array_equal(merged.expected_confidence>=.8,merged.high_confidence):raise AssertionError('Full decoder probability/QC mismatch')
        records.append(dict(sample=sid,arm=arm,read_CpG_calls=len(merged),maximum_probability_difference=delta))
    report=dict(status='passed',script=stamp(__file__),checks=records,scope='Exact comparison against independent modkit decoder in original/HAC/SUP/alternative-model pilots')
    (BASE/'source_data/full_decoder_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Full decoder independently validated',records,flush=True)


def count_bam(sid,arm,bam,out):
    out.mkdir(parents=True,exist_ok=True)
    receipt=out/'counting.json'
    identity=dict(bam=stamp(bam),bai=stamp(str(bam)+'.bai'),script=stamp(__file__),reference_index=stamp(str(REF)+'.fai'),
                  chromosomes=CHROMS,mapq=20,baseq=20,excluded_flags=3844,probability_target='5mC+5hmC',confidence=.8)
    if receipt.exists():
        previous=json.loads(receipt.read_text())
        if previous['inputs']!=identity or any(stamp(f['path'])!=f for f in previous['outputs']):raise RuntimeError('Changed full-site count output')
        return previous['summary']
    outputs=[];summary=Counter();started=time.time()
    with pysam.AlignmentFile(bam) as reader,pysam.FastaFile(str(REF)) as ref:
        for chrom in CHROMS:
            reference_sequence=ref.fetch(chrom);parts=[]
            for read in reader.fetch(chrom):
                calls=decode_read(read,reference_sequence)
                if not calls:continue
                parts.append(np.asarray([(r[0],r[3],r[4],r[5]) for r in calls],dtype=np.float64))
                summary['qualified_reads']+=1
            calls=np.concatenate(parts) if parts else np.empty((0,4))
            summary['qualified_read_CpG_calls']+=len(calls)
            good=calls[calls[:,2]>=.8]
            summary['confident_read_CpG_calls']+=len(good)
            summary['implicit_canonical_qualified_calls']+=int(calls[:,3].sum())
            positions,inverse=np.unique(good[:,0].astype(np.int64),return_inverse=True)
            n=np.bincount(inverse,minlength=len(positions));m=np.bincount(inverse,weights=(good[:,1]>=.5),minlength=len(positions)).astype(np.int64)
            summary['distinct_qualified_CpGs']+=len(np.unique(calls[:,0]))
            summary['distinct_confident_CpGs']+=len(positions)
            path=out/(chrom+'.npz');np.savez_compressed(path,position_0based=positions,n80=n,m80=m)
            outputs.append(stamp(path))
            print(sid,arm,chrom,len(positions),'confident CpGs',flush=True)
    result=dict(sample=sid,arm=arm,**dict(summary),elapsed_seconds=time.time()-started)
    receipt.write_text(json.dumps(dict(inputs=identity,outputs=outputs,summary=result,scope='All chr1-22 primary MAPQ20 molecules, exact observed CpG dyads; no imputation'),indent=2)+'\n')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--label');parser.add_argument('--samples',nargs='+');parser.add_argument('--validate-decoder',action='store_true')
    args=parser.parse_args()
    if args.validate_decoder:check_decoder();return
    if not args.label or not args.samples:parser.error('--label and --samples required')
    validation=json.loads((BASE/'source_data/full_decoder_validation.json').read_text())
    if validation['script']!=stamp(__file__) or validation['status']!='passed':raise RuntimeError('Validate current full decoder before use')
    inventory=pd.read_csv(BASE.parent/'source_data/library_inventory.tsv',sep='\t').set_index('sample')
    rows=[]
    for sid in args.samples:
        folder=BASE/'full'/args.label/sid
        candidate=folder/(sid+'.candidate.mod.sorted.bam')
        if not (folder/'completed.json').exists():raise RuntimeError('Incomplete whole-library candidate '+sid)
        summaries=[]
        for arm,bam in [('original',Path(inventory.loc[sid,'bam'])),('candidate',candidate)]:
            summaries.append(count_bam(sid,arm,bam,folder/'full_cpg_counts'/arm))
        gained=lost=shared=0
        for chrom in CHROMS:
            a=np.load(folder/'full_cpg_counts/original'/(chrom+'.npz'))['position_0based']
            b=np.load(folder/'full_cpg_counts/candidate'/(chrom+'.npz'))['position_0based']
            common=len(np.intersect1d(a,b,assume_unique=True));shared+=common;gained+=len(b)-common;lost+=len(a)-common
        a,b=summaries
        row=dict(sample=sid,caller=args.label,original_confident_CpGs=a['distinct_confident_CpGs'],candidate_confident_CpGs=b['distinct_confident_CpGs'],
                 gained_CpGs=gained,lost_CpGs=lost,shared_CpGs=shared,net_CpGs=gained-lost,
                 percent_change=100*(b['distinct_confident_CpGs']/a['distinct_confident_CpGs']-1),
                 scope='Whole-library autosomal observed CpGs; not a chr20/21 pilot',clinical_accuracy_validated=False)
        rows.append(row)
        (folder/'full_cpg_counts/comparison.json').write_text(json.dumps(row,indent=2)+'\n')
    pd.DataFrame(rows).to_csv(BASE/'full'/args.label/'full_cpg_comparison.tsv',sep='\t',index=False)


if __name__=='__main__':main()
