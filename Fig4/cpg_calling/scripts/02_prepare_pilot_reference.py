"""Write an exact reference slice to avoid whole-genome motif scanning in pilots."""
import hashlib
import json
from pathlib import Path
import pysam
BASE=Path(__file__).resolve().parents[1]
REF=BASE.parents[1]/'oncotracer_outputs/Illumina_Fresh/reference/references/samurai_hg38/genome.fa'
OUT=BASE/'inputs/pilot_chr20_chr21.fa'

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()

with pysam.FastaFile(str(REF)) as source:
 if not OUT.exists():
  with OUT.open('w') as out:
   for c in ['chr20','chr21']:
    seq=source.fetch(c);out.write('>'+c+'\n')
    for i in range(0,len(seq),60):out.write(seq[i:i+60]+'\n')
 if not Path(str(OUT)+'.fai').exists():pysam.faidx(str(OUT))
 with pysam.FastaFile(str(OUT)) as subset:
  assert set(subset.references)=={'chr20','chr21'}
  for c in subset.references:assert source.fetch(c)==subset.fetch(c)
receipt=dict(reference_path=str(REF.resolve()),reference_bytes=REF.stat().st_size,reference_mtime_ns=REF.stat().st_mtime_ns,subset_sha256=sha(OUT),subset_fai_sha256=sha(Path(str(OUT)+'.fai')),regions=['chr20','chr21'],coordinate_identity='Exact sequence and original coordinates, no liftover',status='verified')
(BASE/'inputs/pilot_reference.json').write_text(json.dumps(receipt,indent=2)+'\n')
print('Verified exact chr20/chr21 reference slice')
