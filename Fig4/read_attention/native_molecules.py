"""Prepare joint per-molecule 5mC/5hmC inputs from indexed native modBAMs."""
import argparse
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pysam
import torch

from prepare_patterns import FIG,HERE,INPUT,read_table,sha,write_json,write_table

decoder_path=FIG/'cpg_calling/scripts/04_count_full_cpg.py'
spec=importlib.util.spec_from_file_location('fig4_cpg_decoder',decoder_path)
decoder=importlib.util.module_from_spec(spec)
spec.loader.exec_module(decoder)


class TileSequence:
    """Let the validated BAM decoder request a genomic slice in a local FASTA tile."""
    def __init__(self,sequence,start):
        self.sequence,self.start=sequence,start

    def __getitem__(self,q):
        if q.start<self.start or q.stop>self.start+len(self.sequence):return ''
        return self.sequence[q.start-self.start:q.stop-self.start]


def extract(path):
    panel=read_table(INPUT/'windows.tsv')
    groups=defaultdict(list)
    for row in panel:groups[row['chrom']].append(row)
    records=[]
    with pysam.AlignmentFile(str(path)) as bam,pysam.FastaFile(str(decoder.REF)) as genome:
        bam.check_index()
        for chrom,windows in groups.items():
            if bam.get_reference_length(chrom)!=genome.get_reference_length(chrom):raise ValueError('GRCh38 contig length mismatch')
            lo,hi=int(windows[0]['start']),int(windows[-1]['end'])+1
            sequence=genome.fetch(chrom,lo,hi).upper()
            ref=TileSequence(sequence,lo)
            points={lo+hit.start():divmod(i,16) for i,hit in enumerate(decoder.PAT.finditer(sequence))}
            if len(points)!=16*len(windows):raise ValueError((chrom,len(points)))
            for read in bam.fetch(chrom,lo,hi):
                active=defaultdict(lambda:[0,0,0]);first=int(windows[0]['region'])
                for pos,m,h,total,conf,implicit in decoder.decode_read(read,ref):
                    if pos not in points:continue
                    state=np.array([1-total,m,h]);winner=int(state.argmax())
                    if state[winner]<.8:continue
                    w,k=points[pos];a=active[w];bit=1<<k
                    a[0]|=bit
                    if winner:a[winner]|=bit
                # One window per molecule. Coverage and genomic order determine the choice.
                if active:
                    w=max(active,key=lambda j:(active[j][0].bit_count(),-j))
                    records.append((first+w,*active[w]))
    return np.array(records,dtype='u2').reshape(-1,4)


def smoke():
    from train import CompositionEncoder,REGIONS,BITS,package
    import csv
    source=next((FIG/'cns_fine/source_data').glob('*.tsv'))
    with source.open() as f: first=next(csv.DictReader(f,delimiter='\t'))
    path=Path(first['analysis_modbam'])
    a=extract(path)
    if not len(a) or not a[:,2].any() or not a[:,3].any():raise ValueError('Both measured marks required for this check')
    valid=(a[:,2]!=0)|(a[:,3]!=0)
    a=a[valid];masked=a[:,1].astype(np.int64);m=a[:,2].astype(np.int64);h=a[:,3].astype(np.int64)
    packed=masked|(m<<16)|(h<<32); swapped=masked|(h<<16)|(m<<32)
    # These inference-only examples test encoding. They carry no fraction labels or clinical accuracy claim.
    raw=np.stack([packed[:128],swapped[:128]])
    regs=np.stack([a[:128,0].astype(int)%REGIONS]*2)
    _,state,counts,ds=package([(np.zeros((2,2),dtype='f4'),regs,raw)])
    x,r,ids=ds[0][1:4];ref=np.full((2,REGIONS),.5,'f4')
    differences={}
    torch.manual_seed(41)
    with torch.no_grad():
        for meth in ['attention_combined','attention_separate']:
            model=CompositionEncoder(meth,ref).eval();result=model(x,r,ids,state,counts)[0]
            differences[meth]=float((result[0]-result[1]).abs().max())
    if differences['attention_combined']>2.e-6 or differences['attention_separate']<1.e-6:
        raise ValueError(differences)
    write_json(HERE/'source_data/native_molecule_input_check.json',dict(sample=first['sample'],bam=str(path),
        bam_bytes=path.stat().st_size,decoder_sha256=sha(decoder_path),input_code_sha256=sha(Path(__file__)),
        molecules_with_measured_marks=len(a),observed_5mC=int(sum(int(v).bit_count() for v in m)),
        observed_5hmC=int(sum(int(v).bit_count() for v in h)),maximum_fraction_change_when_swapping_marks=differences,
        use='Technical input and forward-pass check only. No training or evaluation against clinical truth.'))


def prepare(manifest,output):
    rows=read_table(manifest)
    required={'sample','tissue','cell','donor','fold','modbam'}
    if not rows or not required<=set(rows[0]):raise ValueError('Manifest must contain '+', '.join(sorted(required)))
    if len({r['sample'] for r in rows})!=len(rows):raise ValueError('Sample identifiers must be unique')
    output.mkdir(parents=True,exist_ok=True)
    cache=output/'inputs';cache.mkdir(exist_ok=True)
    result=[]
    for r in rows:
        sid=r['sample']
        if Path(sid).name!=sid or not sid or sid in ('.','..'):raise ValueError('Invalid sample identifier')
        if not r['donor'] or not r['cell'] or r['fold'] not in ('1','2','3'):raise ValueError('Missing sorted-cell or donor fold assignment')
        path=Path(r['modbam']).resolve()
        a=extract(path)
        if not len(a) or not a[:,2].any() or not a[:,3].any():raise ValueError(('Missing independently measured modification channels',sid))
        target=cache/(sid+'.npz')
        with target.open('wb') as f:np.savez_compressed(f,reads=a)
        write_json(cache/(sid+'.json'),dict(sample=sid,sha256=sha(target),source=str(path),source_bytes=path.stat().st_size,
                   measured_channels=['5mC','5hmC'],decoder=sha(decoder_path),sorted_cell_type=r['cell']))
        result.append({**r,'chemistry':'joint native 5mC and 5hmC'})
    write_table(cache/'molecule_sources.tsv',result)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--check-clinical-input',action='store_true')
    parser.add_argument('--manifest',type=Path);parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.check_clinical_input:smoke()
    elif args.manifest and args.output:prepare(args.manifest,args.output)
    else:parser.error('Provide a donor-labelled manifest and output directory, or --check-clinical-input')
