#!/usr/bin/env python3
"""Preserve native ONT read/CpG patterns for expanded markers and CelFiE-ISH."""
import argparse, collections, concurrent.futures, csv, gzip, json, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pysam
from pyliftover import LiftOver
from refined_common import *

def prepare_celfie_atlas():
 raw=ROOT/"raw_data/celfie_ish";out=BASE/"inputs/celfie_atlas.npz";receipt=BASE/"provenance/celfie_atlas.json"
 identity=dict(atlas=stamp(raw/"pat_U250_39_atlas.txt"),coordinates=stamp(raw/"hg19.CpG.bed.sorted.gz"),
  regions=stamp(raw/"pat_U250_39_autosomes.bed"),chain=stamp(ROOT/"inputs/references/hg19ToHg38.over.chain.gz"),script=sha(__file__))
 if receipt.exists() and out.exists():
  old=json.loads(receipt.read_text())
  if old["inputs"]==identity:verify(old["output"]);return
 frame=pd.read_csv(raw/"pat_U250_39_atlas.txt",sep="\t")
 cells=[c[:-5] for c in frame.columns if c.endswith("_METH")]
 methyl=frame[[c+"_METH" for c in cells]].to_numpy(np.float64)
 coverage=frame[[c+"_COV" for c in cells]].to_numpy(np.float64)
 if np.any((methyl<0)|(coverage<methyl)):raise ValueError("Invalid published atlas counts")
 beta=np.divide(methyl,coverage,out=np.full(methyl.shape,np.nan),where=coverage>0)
 # One CpG atlas row per global PAT index.
 indices=frame.START.to_numpy(np.int64)
 if len(np.unique(indices))!=len(indices):raise ValueError("Duplicate atlas PAT index")
 lookup=dict(zip(indices,range(len(indices))));old_coordinates={}
 with gzip.open(raw/"hg19.CpG.bed.sorted.gz","rt") as f:
  for line in f:
   chrom,start,end,name=line.rstrip().split("\t")[:4]
   index=int(name.removeprefix("CpG"))
   if index in lookup:old_coordinates[index]=(chrom,int(start))
 if len(old_coordinates)!=len(indices):raise ValueError("Missing CpG coordinate in published atlas")
 lift=LiftOver(str(ROOT/"inputs/references/hg19ToHg38.over.chain.gz"))
 coords=[];kept=[];qc=collections.Counter()
 with pysam.FastaFile(str(REFERENCE)) as fa:
  chrom_ids={c:i for i,c in enumerate(fa.references)}
  for i,index in enumerate(indices):
   chrom,pos=old_coordinates[index]
   a=lift.convert_coordinate(chrom,pos);b=lift.convert_coordinate(chrom,pos+1)
   if len(a or [])!=1 or len(b or [])!=1:qc["ambiguous_or_unmapped"]+=1;continue
   ca,pa,sa,_=a[0];cb,pb,sb,_=b[0];pa=int(pa);pb=int(pb)
   if ca!=cb or ca not in CHROMS or sa!=sb or abs(pb-pa)!=1:qc["noncontiguous_dyad"]+=1;continue
   anchor=min(pa,pb)
   if fa.fetch(ca,anchor,anchor+2).upper()!="CG":qc["non_reference_CpG"]+=1;continue
   coords.append((chrom_ids[ca]<<32)|anchor);kept.append(i)
 # Collapse overlapping marker windows; the same CpG/read is not duplicated.
 windows=[]
 with (raw/"pat_U250_39_autosomes.bed").open() as f:
  for line in f:
   fields=line.split();windows.append((fields[0],int(fields[1]),int(fields[2])))
 merged=[]
 for chrom,start,end in sorted(windows,key=lambda r:(CHROMS.index(r[0]),r[1],r[2])):
  if merged and chrom==merged[-1][0] and start<merged[-1][2]:merged[-1][2]=max(end,merged[-1][2])
  else:merged.append([chrom,start,end])
 region=np.full(len(indices),-1,np.int32)
 for j,(chrom,start,end) in enumerate(merged):
  use=(frame.CHROM.to_numpy()==chrom)&(indices>=start)&(indices<end)
  if np.any(region[use]>=0):raise ValueError("Overlapping merged atlas windows")
  region[use]=j
 kept=np.array(kept);coords=np.array(coords,np.uint64)
 usable=(region[kept]>=0)&np.isfinite(beta[kept]).all(axis=1)
 kept=kept[usable];coords=coords[usable]
 # LiftOver collisions must be discarded rather than duplicated.
 unique,count=np.unique(coords,return_counts=True);collision=set(unique[count>1].tolist())
 keep=np.array([int(c) not in collision for c in coords])
 coords=coords[keep];kept=kept[keep];order=np.argsort(coords)
 np.savez_compressed(out,coordinate=coords[order],beta=beta[kept][order].astype(np.float64),
  reference_coverage=coverage[kept][order],region=region[kept][order],cells=np.array(cells),
  original_pat_index=indices[kept][order])
 write_json(receipt,dict(completed_at=now(),inputs=identity,output=stamp(out),original_CpGs=len(frame),
  mapped_complete_CpGs=len(kept),cell_types=cells,qc=dict(qc),collision_CpGs=len(collision),
  missing_reference_policy="Require all cell types observed at each admitted CpG; no nan-to-zero likelihood terms",
  windows="Overlapping original windows merged",caller_unchanged=True))
 print("Prepared CelFiE-ISH atlas:",len(kept),"CpGs,",len(cells),"cell types",flush=True)

def targets():
 regions=read_tsv(BASE/"inputs/candidate_regions.tsv")
 atlas=load_npz(BASE/"inputs/celfie_atlas.npz");merged=[]
 with pysam.FastaFile(str(REFERENCE)) as fa:
  names=list(fa.references)
  intervals=collections.defaultdict(list)
  for r in regions:intervals[r["chrom"]].append((int(r["start"]),int(r["end"])+1))
  for coordinate in atlas["coordinate"]:
   value=int(coordinate);chrom=names[value>>32];pos=value&((1<<32)-1)
   intervals[chrom].append((pos,pos+3))
  for chrom in sorted(intervals,key=lambda c:CHROMS.index(c)):
   for start,end in sorted(intervals[chrom]):
    end=min(end,fa.get_reference_length(chrom))
    if merged and merged[-1][0]==chrom and start<=merged[-1][2]:merged[-1][2]=max(end,merged[-1][2])
    else:merged.append([chrom,start,end])
 path=BASE/"inputs/read_targets.bed"
 path.write_text("".join(f"{c}\t{s}\t{e}\n" for c,s,e in merged))
 return regions,path

def flags(prob):
 return sum(int(v)<<i for i,v in enumerate(v for t in [.7,.8,.9] for v in [prob>=t or prob<=1-t,prob>=t]))

def extract(task):
 sample,regions,bed=task;sid=sample["sample"];folder=BASE/"cache/reads"/sid;folder.mkdir(parents=True,exist_ok=True)
 out=folder/"molecule_CpG_counts.npz";receipt=folder/"extraction.json"
 identity=dict(bam=stamp(sample["bam"],False),bai=stamp(sample["bam"]+".bai"),
   targets=stamp(bed),features=stamp(BASE/"inputs/candidate_regions.tsv"),celfie_atlas=stamp(BASE/"inputs/celfie_atlas.npz"),
   script=sha(__file__),reference=stamp(REFERENCE,False),mapq=20,baseq=20,exclude_flags=3844,
   methylation="native 5mC+5hmC at reference-confirmed CpG; unchanged accepted modBAM")
 if receipt.exists() and out.exists():
  prior=json.loads(receipt.read_text())
  if prior["inputs"]==identity:verify(prior["output"]);print("Verified native reads",sid,flush=True);return
 fi={(r["chrom"],int(r["start"])//1000):i for i,r in enumerate(regions)}
 atlas=load_npz(BASE/"inputs/celfie_atlas.npz");atlas_points=set(map(int,atlas["coordinate"]))
 read_ids={};cpg_ids={};coordinates=[];features=[];records=[];seen=set();qc=collections.Counter()
 fa=pysam.FastaFile(str(REFERENCE));chrom_ids={c:i for i,c in enumerate(fa.references)}
 commands=[["samtools","view","-b","-q","20","-F","3844","-M","-L",str(bed),sample["bam"]],
  ["modkit","adjust-mods","--convert","h","m","--threads","4","--suppress-progress","-","-"],
  ["modkit","extract","full","--reference",str(REFERENCE),"--cpg","--include-bed",str(bed),"--mapped-only","--threads","4","--suppress-progress","-","-"]]
 logs=[(folder/f"command_{i}.log").open("w") for i in range(3)];processes=[]
 print("Extracting expanded native CpGs",sid,flush=True)
 try:
  processes.append(subprocess.Popen(commands[0],stdout=subprocess.PIPE,stderr=logs[0]))
  processes.append(subprocess.Popen(commands[1],stdin=processes[0].stdout,stdout=subprocess.PIPE,stderr=logs[1]));processes[0].stdout.close()
  processes.append(subprocess.Popen(commands[2],stdin=processes[1].stdout,stdout=subprocess.PIPE,stderr=logs[2],text=True));processes[1].stdout.close()
  for row in csv.DictReader(processes[2].stdout,delimiter="\t"):
   qc["extracted_rows"]+=1
   if row["mod_code"]!="m" or row["canonical_base"]!="C" or row["modified_primary_base"]!="C":continue
   if row["ref_mod_strand"] not in ["+","-"] or int(row["base_qual"])<20:continue
   chrom=row["chrom"];pos=int(row["ref_position"])-(row["ref_mod_strand"]=="-")
   if chrom not in CHROMS or pos<0:continue
   feature=fi.get((chrom,pos//1000),-1)
   if pos%1000==999:feature=-1
   coordinate=(chrom_ids[chrom]<<32)|pos
   if feature<0 and coordinate not in atlas_points:continue
   key=(row["read_id"],coordinate)
   if key in seen:qc["duplicate_read_CpGs"]+=1;continue
   seen.add(key);prob=float(row["mod_qual"])
   if not 0<=prob<=1:raise ValueError("Invalid modified-base probability")
   code=flags(prob)
   if not code&1:continue
   if coordinate not in cpg_ids:
    if fa.fetch(chrom,pos,pos+2).upper()!="CG":raise ValueError("Non-CpG call")
    cpg_ids[coordinate]=len(coordinates);coordinates.append(coordinate);features.append(feature)
   rid=read_ids.setdefault(row["read_id"],len(read_ids))
   records.append((rid,cpg_ids[coordinate],code))
  codes=[p.wait() for p in processes]
  if any(codes):raise RuntimeError(f"Native extraction failed for {sid}: {codes}")
 finally:
  for p in processes:
   if p.poll() is None:p.terminate()
  for p in processes:p.wait()
  for f in logs:f.close()
  fa.close()
 a=np.asarray(records,dtype=np.int32).reshape((-1,3))
 rmap=np.empty(len(read_ids),np.int32)
 for i,name in enumerate(sorted(read_ids)):rmap[read_ids[name]]=i
 order=np.argsort(coordinates);cmap=np.empty(len(order),np.int32);cmap[order]=np.arange(len(order))
 a[:,0]=rmap[a[:,0]];a[:,1]=cmap[a[:,1]];a=a[np.lexsort((a[:,1],a[:,0]))]
 np.savez_compressed(out,read_idx=a[:,0],cpg_idx=a[:,1],flags=a[:,2].astype(np.uint8),
  cpg_coordinate=np.array(coordinates,np.uint64)[order],cpg_feature=np.array(features,np.int32)[order])
 write_json(receipt,dict(completed_at=now(),inputs=identity,output=stamp(out),commands=commands,qc=dict(qc),
  reads=len(read_ids),unique_CpGs=len(coordinates),calls=len(a)))
 print("Completed native CpGs",sid,len(a),"calls",flush=True)

def aggregate_reads(z,nfeatures,threshold=80):
 shift={70:0,80:2,90:4}[threshold];valid=((z["flags"]>>shift)&1)>0;meth=((z["flags"]>>(shift+1))&1)>0
 k=len(z["cpg_feature"])
 n=np.bincount(z["cpg_idx"][valid],minlength=k)
 m=np.bincount(z["cpg_idx"][valid],weights=meth[valid],minlength=k)
 keep=(n>0)&(z["cpg_feature"]>=0);ix=z["cpg_feature"][keep]
 sites=np.bincount(ix,minlength=nfeatures)
 calls=np.bincount(ix,weights=n[keep],minlength=nfeatures)
 methylated=np.bincount(ix,weights=m[keep],minlength=nfeatures)
 sums=np.bincount(ix,weights=m[keep]/n[keep],minlength=nfeatures)
 x=np.divide(sums,sites,out=np.full(nfeatures,np.nan),where=sites>0).astype(np.float32)
 return x,sites,calls,methylated

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--workers",type=int,default=2);p.add_argument("--atlas-only",action="store_true");a=p.parse_args()
 prepare_celfie_atlas()
 if a.atlas_only:return
 regions,bed=targets()
 inventory=read_tsv(ROOT/"blood_menet/inputs/patient_inventory.tsv")
 write_tsv(BASE/"inputs/patient_inventory.tsv",inventory)
 tasks=[(s,regions,bed) for s in sorted(inventory,key=lambda s:int(s["bam_bytes"]))]
 with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:list(pool.map(extract,tasks))
 vectors=[];sites=[];calls=[];methyl=[];qc=[]
 old=load_npz(PREVIOUS/"inputs/patients.npz")
 lookup={r["feature_id"]:i for i,r in enumerate(regions)}
 old_features=load_npz(PREVIOUS/"inputs/references.npz")["features"]
 oi=np.array([lookup[x] for x in old_features])
 for sample in inventory:
  sid=sample["sample"];z=load_npz(BASE/"cache/reads"/sid/"molecule_CpG_counts.npz")
  x,n,c,m=aggregate_reads(z,len(regions))
  j=list(old["samples"]).index(sid)
  if not np.allclose(x[oi],old["X"][j],equal_nan=True,atol=1e-7):raise ValueError("Accepted native feature parity failed: "+sid)
  vectors.append(x);sites.append(n);calls.append(c);methyl.append(m)
  qc.append(dict(sample=sid,observed_regions=int((n>0).sum()),observed_CpGs=int(n.sum()),observed_calls=int(c.sum()),
    original_regions=int((old["sites"][j]>0).sum()),original_CpGs=int(old["sites"][j].sum()),
    original_feature_values_preserved=True,caller_changed=False))
 np.savez_compressed(BASE/"inputs/patients.npz",X=np.stack(vectors),sites=np.stack(sites),calls=np.stack(calls),
  methylated_calls=np.stack(methyl),samples=np.array([s["sample"] for s in inventory]))
 write_tsv(BASE/"source_data/marker_coverage_expansion.tsv",qc)
 write_json(BASE/"provenance/patient_reads.json",dict(completed_at=now(),script=stamp(__file__),
  inputs=[stamp(BASE/"inputs/patient_inventory.tsv"),stamp(BASE/"inputs/read_targets.bed")],
  receipts=[stamp(BASE/"cache/reads"/s["sample"]/"extraction.json") for s in inventory],
  outputs=[stamp(BASE/"inputs/patients.npz"),stamp(BASE/"source_data/marker_coverage_expansion.tsv")],
  original_feature_parity=True,patient_diagnoses_used=False))
 print("Completed expanded native patient inputs",len(inventory),flush=True)
if __name__=="__main__":main()
