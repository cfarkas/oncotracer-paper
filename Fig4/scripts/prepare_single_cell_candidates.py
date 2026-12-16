"""Prepare reference-only candidate CpGs for the single-cell reference expansion."""
import collections
from pathlib import Path
import pysam
from benchmark_common import ROOT,REFERENCE,read_tsv,write_json,stamp,now,write_text_stable
BASE=ROOT/'single_cell'
def main():
 coords=set();sources=[]
 for p in [ROOT/'benchmark/inputs/array_markers.bed',ROOT/'inputs/brain_tian.tsv',ROOT/'inputs/brain_lee.tsv']:
  sources.append(stamp(p))
  if p.suffix=='.bed':coords.update((c,int(s)) for c,s,e in (l.split() for l in p.read_text().splitlines()))
  else:coords.update((r['chrom'],int(r['start'])) for r in read_tsv(p))
 regions=BASE/'inputs/amethyst_published_regions.tsv';sources.append(stamp(regions))
 with pysam.FastaFile(str(REFERENCE)) as fa:
  for r in read_tsv(regions):
   c=r['chrom']
   if c not in {'chr'+str(i) for i in range(1,23)}:continue
   # Include both boundaries while discovering individual CpG anchors. Final
   # features use exact CpGs, never an assumed uniform beta across a DMR.
   start=max(0,int(r['start'])-1);end=int(r['end'])+2
   sequence=fa.fetch(c,start,end).upper();j=sequence.find('CG')
   while j>=0:
    coords.add((c,start+j));j=sequence.find('CG',j+1)
  if not all(fa.fetch(c,p,p+2).upper()=='CG' for c,p in coords):raise ValueError('Candidate coordinate is not an hg38 CpG')
 coords=sorted(coords,key=lambda x:(int(x[0][3:]),x[1]));path=BASE/'inputs/array_markers.bed'
 write_text_stable(path,''.join(f'{c}\t{p}\t{p+2}\n' for c,p in coords))
 write_json(BASE/'provenance/candidate_markers.json',dict(completed_at=now(),script=stamp(__file__),inputs=sources,reference=stamp(REFERENCE,False),output=stamp(path),cpgs=len(coords),selection='Published reference markers and PBMC DMRs only; no patient labels or fitted patient fractions used.',coordinates='hg38 zero-based forward-C anchors, full CpG dyad'))
 print('Prepared',len(coords),'reference-derived candidate CpGs',flush=True)
if __name__=='__main__':main()
