#!/usr/bin/env python3
"""Prepare native reads and audit whole-CpG containment before building model inputs.

The unchanged 10_prepare_refined_reads.py is the frozen extraction backend.
Legacy regional projections included C anchors whose partner G fell outside
the 1-kb region. New model inputs consistently require the complete CpG dyad.
Interior per-CpG methylated/total counts must agree exactly with accepted inputs.
"""
import argparse,concurrent.futures,importlib.util,json,sys
from pathlib import Path
import numpy as np
from refined_common import *
spec=importlib.util.spec_from_file_location("refined_frozen_read_backend",Path(__file__).with_name("10_prepare_refined_reads.py"))
engine=importlib.util.module_from_spec(spec);sys.modules[spec.name]=engine;spec.loader.exec_module(engine)

def counts(z):
 valid=((z["flags"]>>2)&1)>0;meth=((z["flags"]>>3)&1)>0
 k=len(z["cpg_coordinate"])
 return (np.bincount(z["cpg_idx"][valid],weights=meth[valid],minlength=k),
         np.bincount(z["cpg_idx"][valid],minlength=k))

def audit_native(legacy,current,old_to_new,nfeatures):
 om,on=counts(legacy);nm,nn=counts(current)
 op=legacy["cpg_coordinate"]&np.uint64(2**32-1)
 old_keep=(legacy["cpg_feature"]>=0)&(on>0)&(op%1000!=999)
 old_ids=np.flatnonzero(old_keep)
 new_keep=np.isin(current["cpg_feature"],old_to_new)&(nn>0)
 new_ids=np.flatnonzero(new_keep)
 # Both directions must match: no dropped or added interior CpG observations.
 if not np.array_equal(legacy["cpg_coordinate"][old_ids],current["cpg_coordinate"][new_ids]):
  raise ValueError("Interior native CpG coordinates changed")
 if not np.array_equal(om[old_ids],nm[new_ids]) or not np.array_equal(on[old_ids],nn[new_ids]):
  raise ValueError("Interior native CpG methylated/total counts changed")
 clipped=dict(legacy);clipped["cpg_feature"]=legacy["cpg_feature"].copy()
 clipped["cpg_feature"][op%1000==999]=-1
 x,sites,_,_=engine.aggregate_reads(clipped,len(old_to_new))
 xx,ns,_,_=engine.aggregate_reads(current,nfeatures)
 if not np.array_equal(sites,ns[old_to_new]) or not np.allclose(x,xx[old_to_new],equal_nan=True,atol=1e-7):
  raise ValueError("Boundary-harmonized feature parity failed")
 excluded=(legacy["cpg_feature"]>=0)&(on>0)&(op%1000==999)
 return dict(interior_native_count_parity=True,boundary_harmonized_feature_parity=True,
  legacy_boundary_CpGs_excluded=int(excluded.sum()),legacy_boundary_calls_excluded=int(on[excluded].sum()))

def assemble():
 inventory=read_tsv(BASE/"inputs/patient_inventory.tsv");regions=read_tsv(BASE/"inputs/candidate_regions.tsv")
 legacy_preparation=json.loads((ROOT/"blood_menet/provenance/preparation.json").read_text())
 sources={Path(v["path"]).parent.name:v for v in legacy_preparation["inputs"] if Path(v["path"]).name=="molecule_CpG_counts.npz"}
 old=load_npz(PREVIOUS/"inputs/patients.npz")
 old_features=load_npz(PREVIOUS/"inputs/references.npz")["features"]
 lookup={r["feature_id"]:i for i,r in enumerate(regions)}
 oi=np.array([lookup[x] for x in old_features])
 vectors=[];sites=[];calls=[];methyl=[];qc=[];legacy_sources=[]
 for sample in inventory:
  sid=sample["sample"];path=BASE/"cache/reads"/sid/"molecule_CpG_counts.npz"
  receipt=json.loads(path.with_name("extraction.json").read_text());verify(receipt["output"])
  if receipt["inputs"]["script"]!=sha(Path(engine.__file__)):raise ValueError("Native extraction backend identity changed")
  if receipt["inputs"]["features"]!=stamp(BASE/"inputs/candidate_regions.tsv"):raise ValueError("Candidate features changed")
  legacy_item=sources[sid];verify(legacy_item);legacy_sources.append(legacy_item)
  legacy_receipt=json.loads(Path(legacy_item["path"]).with_name("extraction.json").read_text())
  if Path(legacy_receipt["inputs"]["bam"]["path"]).resolve()!=Path(sample["bam"]).resolve():
   raise ValueError("Legacy/current callset BAM mismatch")
  for item in [receipt["inputs"]["bam"],receipt["inputs"]["bai"]]:verify(item)
  if receipt["inputs"]["bam"]!=stamp(sample["bam"],False):raise ValueError("BAM size/mtime changed")
  z=load_npz(path);legacy=load_npz(legacy_item["path"])
  checks=audit_native(legacy,z,oi,len(regions))
  original_x,original_n,_,_=engine.aggregate_reads(legacy,len(old_features))
  j=list(old["samples"]).index(sid)
  if not np.allclose(original_x,old["X"][j],equal_nan=True,atol=1e-7):raise ValueError("Legacy cache does not reproduce accepted projection")
  x,n,c,m=engine.aggregate_reads(z,len(regions))
  vectors.append(x);sites.append(n);calls.append(c);methyl.append(m)
  qc.append(dict(sample=sid,observed_regions=int((n>0).sum()),observed_CpGs=int(n.sum()),observed_calls=int(c.sum()),
   original_regions=int((old["sites"][j]>0).sum()),original_CpGs=int(old["sites"][j].sum()),
   original_contained_CpGs=int(old["sites"][j].sum())-checks["legacy_boundary_CpGs_excluded"],
   **checks,caller_changed=False))
 np.savez_compressed(BASE/"inputs/patients.npz",X=np.stack(vectors),sites=np.stack(sites),calls=np.stack(calls),
  methylated_calls=np.stack(methyl),samples=np.array([s["sample"] for s in inventory]))
 write_tsv(BASE/"source_data/marker_coverage_expansion.tsv",qc)
 write_json(BASE/"provenance/patient_reads.json",dict(completed_at=now(),status="complete",script=stamp(__file__),
  backend=stamp(engine.__file__),common=stamp(Path(__file__).with_name("refined_common.py")),
  inputs=[stamp(BASE/"inputs/patient_inventory.tsv"),stamp(BASE/"inputs/read_targets.bed"),*legacy_sources],
  receipts=[stamp(BASE/"cache/reads"/s["sample"]/"extraction.json") for s in inventory],
  outputs=[stamp(BASE/"inputs/patients.npz"),stamp(BASE/"source_data/marker_coverage_expansion.tsv")],
  original_feature_parity=False,interior_native_count_parity=True,boundary_harmonized_feature_parity=True,
  boundary_policy="Require both CpG bases within the same 1-kb region; harmonized against legacy calls before comparisons.",
  boundary_CpGs_excluded=sum(r["legacy_boundary_CpGs_excluded"] for r in qc),patient_diagnoses_used=False))
 print("Completed audited native patient inputs",len(inventory),"boundary exclusions",sum(r["legacy_boundary_CpGs_excluded"] for r in qc),flush=True)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--workers",type=int,default=2)
 p.add_argument("--assemble-only",action="store_true")
 a=p.parse_args()
 if not a.assemble_only:
  engine.prepare_celfie_atlas();regions,bed=engine.targets()
  inventory=read_tsv(ROOT/"blood_menet/inputs/patient_inventory.tsv")
  write_tsv(BASE/"inputs/patient_inventory.tsv",inventory)
  tasks=[(s,regions,bed) for s in sorted(inventory,key=lambda s:int(s["bam_bytes"]))]
  with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:list(pool.map(engine.extract,tasks))
 assemble()
if __name__=="__main__":main()
