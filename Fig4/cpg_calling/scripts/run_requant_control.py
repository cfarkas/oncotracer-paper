"""Run a public control with one common-QC primary alignment per read."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import pysam

ROOT=Path(__file__).resolve().parents[1]


def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()


def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--control',type=Path,required=True)
 ap.add_argument('--reference',type=Path,required=True)
 ap.add_argument('--threads',type=int,default=8)
 args=ap.parse_args();folder=args.control.resolve()
 if not (folder/'dorado_moves.json').is_file():raise FileNotFoundError('Finalized Dorado control receipt required')
 source=folder/'dorado_moves.bam';inputs=folder/'requant_inputs';inputs.mkdir(exist_ok=True)
 bam=inputs/'primary.mapq20.bam';receipt=inputs/'preparation.json'
 fingerprint=dict(source=str(source),source_sha256=sha(source),minimum_mapq=20,excluded_flags=3844,script_sha256=sha(__file__))
 if receipt.is_file():
  old=json.loads(receipt.read_text())
  if old['fingerprint']!=fingerprint or old['bam_sha256']!=sha(bam):raise ValueError('Changed control alignment derivative')
 else:
  counts=Counter();ids=set()
  with pysam.AlignmentFile(source) as reader,pysam.AlignmentFile(bam,'wb',header=reader.header) as writer:
   for read in reader:
    counts['source_alignments']+=1
    if read.flag&3844:counts['excluded_flags']+=1;continue
    if read.mapping_quality<20:counts['excluded_mapq']+=1;continue
    if read.query_name in ids:raise ValueError('Multiple eligible primary alignments per read')
    ids.add(read.query_name);writer.write(read);counts['selected_primary_alignments']+=1
  pysam.index(str(bam))
  receipt.write_text(json.dumps(dict(fingerprint=fingerprint,counts=dict(counts),bam_sha256=sha(bam),source_modified=False,reason='f5c secondary=no does not exclude supplementary alignments; filter before likelihood calculation'),indent=2)+'\n')
  print(dict(counts),flush=True)
 env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
 command=[sys.executable,str(ROOT/'scripts/run_requant.py'),'--pod5',str(folder/'matched.pod5'),'--reads',str(folder/'reads.fastq'),'--bam',str(bam),'--reference',str(args.reference.resolve()),'--out',str(folder/'requant'),'--threads',str(args.threads),'--resume']
 subprocess.run(command,check=True,env=env)
 command=[sys.executable,str(ROOT/'scripts/export_requant_controls.py'),'--sample',folder.name,'--folder',str(folder),'--bam',str(bam),'--reference',str(args.reference.resolve()),'--sequence-model','dna_r10.4.1_e8.2_400bps_sup@v5.2.0']
 subprocess.run(command,check=True,env=env)


if __name__=='__main__':main()
