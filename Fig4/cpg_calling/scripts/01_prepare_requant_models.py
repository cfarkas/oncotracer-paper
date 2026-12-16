"""Export pinned f5c R10 models and apply official ReQuant full replacement.

ReQuant imputes expected k-mer currents, never genomic CpG measurements.
The complete embedded model has no training flags: only full replacement is
used as a prospective calling arm; added.model is retained as a raw artifact.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'raw_data/requant'
SOURCE=ROOT/'tools/f5c/source/src'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def export(source,token,alphabet,dest):
    active=False;rows=0;expected=itertools.product(alphabet,repeat=9)
    with source.open() as f,dest.open('w') as out:
        out.write('#model_name\tr10.4.1_e8.2_400bps.'+('cpg' if 'M' in alphabet else 'nucleotide')+'.9mer.f5c_v1.7.model\n#kit\tr10.4.1_e8.2_400bps\n#strand\ttemplate\n#k\t9\n#alphabet\t'+('cpg' if 'M' in alphabet else 'nucleotide')+'\n')
        for line in f:
            if token in line:active=True;continue
            if not active:continue
            if '};' in line:break
            match=re.fullmatch(r'\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*,?\s*//\s*([ACGMT]+)\s*',line)
            if not match:raise ValueError('Unrecognized pinned model row: '+line)
            mean,sd,kmer=match.groups()
            if kmer!=''.join(next(expected)) or float(sd)<=0:raise ValueError('Invalid model row/order')
            out.write(kmer+'\t'+mean+'\t'+sd+'\t1\t1\n');rows+=1
    if rows!=len(alphabet)**9:raise ValueError('Incomplete model export')
    return dict(source=str(source),source_sha256=sha(source),array=token,output=str(dest),sha256=sha(dest),rows=rows)

def validate_model(path,alphabet):
    import math
    rows=0;expected=itertools.product(alphabet,repeat=9)
    with path.open() as f:
        for line in f:
            if line.startswith('#') or not line.strip():continue
            cells=line.split();kmer=cells[0];mu,sd=map(float,cells[1:3])
            if kmer!=''.join(next(expected)) or not math.isfinite(mu) or not math.isfinite(sd) or sd<=0:raise ValueError('Invalid ReQuant model row')
            rows+=1
    if rows!=len(alphabet)**9:raise ValueError('Incomplete ReQuant model')
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--python',default=sys.executable);args=ap.parse_args()
    models=RAW/'models';models.mkdir(exist_ok=True)
    nuc=models/'r10.4.1_400bps.nucleotide.9mer.f5c_v1.7.model';meth=models/'r10.4.1_400bps.cpg.9mer.f5c_v1.7.model'
    receipts=[export(SOURCE/'model.h','r10_4_400bps_nucleotide_9mer_template_model_builtin_data[]','ACGT',nuc),export(SOURCE/'methmodel.c','r10_4_400bps_cpg_9mer_template_model_builtin_data[]','ACGMT',meth)]
    script=RAW/'source/requant.py';base=models/'r10.4.1_400bps.cpg.9mer.requant_official'
    command=[args.python,str(script),str(meth),str(base),'-k','9','-m','CG','MG','cpg']
    with (models/'requant.log').open('w') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    official=base.with_suffix(base.suffix+'.replaced.model');normalized=models/'r10.4.1_400bps.cpg.9mer.requant_replaced.model'
    # Preserve all numeric data lines exactly; normalize only incorrect R9 headers.
    with official.open() as source,normalized.open('w') as out:
        out.write('#model_name\tr10.4.1_e8.2_400bps.cpg.9mer.requant_replaced.model\n#kit\tr10.4.1_e8.2_400bps\n#strand\ttemplate\n#k\t9\n#alphabet\tcpg\n#scope\tFull replacement of modification-current model; no genomic-site imputation\n')
        for line in source:
            if not line.startswith('#'):out.write(line)
    rows=validate_model(normalized,'ACGMT')
    rec=dict(script=str(Path(__file__).resolve()),script_sha256=sha(__file__),requant_script=str(script),requant_script_sha256=sha(script),requant_commit='974b94d6bb228b19120eaea9e5c6c5b18f3dae37',f5c_version='1.7',exports=receipts,command=command,official_replaced=str(official),official_replaced_sha256=sha(official),normalized_replaced=str(normalized),normalized_replaced_sha256=sha(normalized),validated_rows=rows,header_changes_only=True,training_flag_mask_available=False,added_model_is_not_claimed_missing_only_recovery=True,genomic_CpG_imputation=False,patient_data_used=False)
    (models/'provenance.json').write_text(json.dumps(rec,indent=2)+'\n')
    print('Prepared native canonical/CpG and ReQuant full-replacement R10.4.1 400bps models; no patient calling.',flush=True)

if __name__=='__main__':main()
