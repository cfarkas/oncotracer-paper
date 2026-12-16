#!/usr/bin/env python3
"""Exploratory coarser taxonomy after the 17-state donor-held-out pilot."""
from pathlib import Path
import sys, shutil
import numpy as np
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/"blood_menet";OUT=BASE/"coarse8"
sys.path.insert(0,str(ROOT/"scripts"))
from common import load_json,write_json,write_tsv,read_tsv,sha,stamp,now
def main():
 for d in ["inputs","models","source_data","provenance","logs"]:(OUT/d).mkdir(parents=True,exist_ok=True)
 prep=load_json(BASE/"provenance/preparation.json")
 for s in prep["outputs"]:assert sha(s["path"])==s["sha256"]
 ref=dict(np.load(BASE/"inputs/reference_donors.npz"))
 mapping={str(c):str(c) if c in ["Bcell","CD4","CD8","NK","Mono","Neut","MK"] else "HSPC" for c in ref["classes"]}
 groups=sorted(set((mapping[str(c)],str(d)) for c,d in zip(ref["cell_type"],ref["donor"])))
 classes=sorted(set(c for c,d in groups))
 M=np.zeros((len(groups),ref["methylated"].shape[1]));N=np.zeros_like(M);folds=[]
 for i,(c,d) in enumerate(groups):
  keep=np.array([mapping[str(x)]==c and y==d for x,y in zip(ref["cell_type"],ref["donor"])])
  M[i]=ref["methylated"][keep].sum(axis=0);N[i]=ref["total"][keep].sum(axis=0)
  ff=set(ref["fold"][keep].tolist());assert len(ff)==1;folds.append(ff.pop())
 B=np.divide(M,N,out=np.full(M.shape,np.nan),where=N>=2).astype(np.float32)
 labels=np.array([g[0] for g in groups]);donors=np.array([g[1] for g in groups]);folds=np.array(folds)
 np.savez_compressed(OUT/"inputs/reference_donors.npz",beta=B,methylated=M,total=N,
                    cell_type=labels,donor=donors,fold=folds,classes=np.array(classes),features=ref["features"])
 for name in ["patients.npz","patient_inventory.tsv"]:
  shutil.copy2(BASE/"inputs"/name,OUT/"inputs"/name)
 policy=load_json(BASE/"inputs/model_policy.json")
 policy["taxonomy"]=mapping
 policy["experiment_status"]="Exploratory coarser taxonomy; proposed after the 17-state pilot. Not independent model-selection validation."
 policy["reference_states"]=classes
 write_json(OUT/"inputs/model_policy.json",policy)
 features=read_tsv(ROOT.parent/"Supp3/inputs/menet_regions.tsv")
 selected=[];summary=[]
 for fold in [0,1,2,-1]:
  training=np.ones(len(groups),bool) if fold==-1 else folds!=fold
  A=[];total=[]
  for c in classes:
   g=training&(labels==c);den=np.isfinite(B[g]).sum(axis=0)
   A.append(np.divide(np.nansum(B[g],axis=0),den,out=np.full(B.shape[1],np.nan),where=den>0))
   total.append(N[g].sum(axis=0))
  A=np.array(A).T;total=np.array(total).T
  valid=np.isfinite(A).all(axis=1)&(total>=policy["minimum_training_class_calls"]).all(axis=1)
  chosen=set()
  for i in range(len(classes)):
   for j in range(i+1,len(classes)):
    effect=abs(A[:,i]-A[:,j]);eligible=np.flatnonzero(valid&(effect>=policy["minimum_contrast"]))
    chosen.update(eligible[np.argsort(-effect[eligible],kind="stable")[:policy["regions_per_pair"]]].tolist())
  ix=np.array(sorted(chosen),int);assert len(ix)>=100
  np.savez_compressed(OUT/"inputs"/f"features_fold_{fold}.npz",indices=ix,A=A[ix].astype(np.float32),
                      imputation=A[ix].mean(axis=1).astype(np.float32),training_groups=np.flatnonzero(training))
  for k in ix:selected.append(dict(fold=fold,**features[k]))
  summary.append(dict(fold=fold,training_donors=len(set(donors[training])),heldout_donors=len(set(donors[~training])),
                      selected_regions=len(ix),complete_training_regions=int(valid.sum())))
  print("Coarse fold",fold,len(ix),"regions",flush=True)
 write_tsv(OUT/"inputs/selected_regions.tsv",selected);write_tsv(OUT/"source_data/reference_folds.tsv",summary)
 write_json(OUT/"provenance/preparation.json",dict(status="complete",completed_at=now(),
  script=stamp(__file__),parent_preparation=stamp(BASE/"provenance/preparation.json"),
  references=stamp(BASE/"inputs/reference_donors.npz"),taxonomy=mapping,
  donor_split_preserved=True,reference_donors=len(set(donors)),reference_profiles=prep["reference_profiles"],
  outputs=[stamp(p) for p in sorted((OUT/"inputs").iterdir()) if p.is_file()],
  limitations=prep["limitations"]+[
   "HSPC merges distinct progenitor states; its predicted fraction is a coarse normal-reference projection.",
   "Coarser taxonomy was proposed after inspecting the 17-state pilot and is exploratory."]))
if __name__=="__main__":main()
