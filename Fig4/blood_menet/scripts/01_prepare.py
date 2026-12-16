#!/usr/bin/env python3
"""Prepare donor-separated adult blood/marrow inputs for a fresh MEnet model."""
from pathlib import Path
import csv, hashlib, json, sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
PAPER=ROOT.parent
BASE=ROOT/"blood_menet"
sys.path.insert(0,str(ROOT/"scripts"))
from common import read_tsv,write_tsv,write_json,load_json,stamp,sha,now,REFERENCE
from publication_sources import resolve_sources
sys.path.insert(0,str(PAPER/"Supp3/scripts"))
from support import feature_vector,cpg_counts

def main():
 for folder in ["inputs","models","source_data","provenance","logs"]:
  (BASE/folder).mkdir(exist_ok=True)
 sources,selection=resolve_sources(PAPER)
 policy=dict(seed=20261118,reference_family="Farlik2016/GSE87196",
  donor_annotation="Publisher Table S1, actual Donor ID; not GEO's category-local donor number",
  candidate_regions="70,339 published MEnet 1-kb regions; no Nanomix-site intersection",
  adult_only=True,minimum_donor_region_calls=2,minimum_training_class_calls=20,
  feature_selection="Training donors only; up to 64 highest absolute methylation contrasts per class pair, difference >=0.15",
  regions_per_pair=64,minimum_contrast=.15,outer_folds=3,
  architecture=dict(hidden_dim=128,dropout_rate=.1,n_layers=3,activation="tanh"),
  training=dict(max_steps=2200,min_steps=600,validation_every=100,patience=6,
   batch_size=64,learning_rate=.001,weight_decay=.0001,torch_threads=4,device="cpu",
   random_initialization=True,pretrained_weights_used=False,
   mixture_scheme="25% pure; 50% 2-6-class Dirichlet mixtures; 25% all-class Dirichlet mixtures",
   dirichlet_alpha=.7,coverage="Random observed patient region masks and unique-CpG counts; optional thinning; no diagnosis or classifier labels",
   simulation="Binomial region-level approximation conditional on observed unique-CpG counts; does not model within-region heterogeneity",
   missing_input="Training-reference mean; exact measured/missing indicators recorded separately"),
  evaluation=dict(mixtures_per_patient_per_fold=48,minimum_observed_regions=50,
   minimum_simulated_CpGs=100,baseline="Coverage-weighted NNLS on the identical training references and selected regions",
   primary_metric="Total variation (0.5*sum(abs(predicted-true)))",
   promotion_min_relative_median_TV_improvement=.10,promotion_max_median_TV=.15,
   promotion_max_p90_TV=.30,promotion_requires_improvement_all_outer_folds=True,
   class_gate_max_mean_positive_absolute_error=.10,class_gate_max_false_positive_rate=.10,
   false_positive_fraction_threshold=.05,
   interpretation="Held-out-donor synthetic mixtures; clinical accuracy, malignant fractions and tumor purity not validated"),
  caller_scope=selection["caller_label"])
 write_json(BASE/"inputs/model_policy.json",policy)
 annotation=BASE/"raw_data/farlik_table_s1.xlsx"
 table=pd.read_excel(annotation,sheet_name=0).set_index("Sample name")
 catalog=load_json(ROOT/"single_cell/inputs/geo_resource_catalog.json")["resources"]
 records=[]
 for r in catalog:
  if r["resource"]!="farlik2016" or r["tissue"] not in ["peripheral_blood","bone_marrow"]:continue
  t=table.loc[r["title"]]
  assert not pd.isna(t["Donor ID"])
  label={"HSCbm":"HSC","MPPbm":"MPP"}.get(r["cell_type"],r["cell_type"])
  records.append(dict(id=r["id"],title=r["title"],cell_type=label,
   donor=str(t["Donor ID"]),study_local_donor=r["donor"],tissue=r["tissue"],
   cells=int(t["Actual cell number"]),source=str(ROOT/"raw_data/single_cell_methylomes"/r["path"]),
   counts=str(ROOT/"refinement/cache/genome_bins"/(r["id"]+".npz"))))
 assert len(records)==197
 classes=sorted({r["cell_type"] for r in records})
 groups=sorted({(r["cell_type"],r["donor"]) for r in records})
 donors=sorted({r["donor"] for r in records})
 assert len(classes)==17 and len(donors)==37
 rng=np.random.default_rng(policy["seed"]);best=None
 for attempt in range(10000):
  allocation=dict(zip(donors,rng.permutation(np.arange(len(donors))%3).tolist()))
  pres=np.array([[len({r["donor"] for r in records if r["cell_type"]==c and allocation[r["donor"]]==f})
                 for c in classes] for f in range(3)])
  totals=pres.sum(axis=0)
  if np.any(pres==totals[None,:]):continue
  score=(int((pres>0).sum()),-int(np.ptp((pres>0).sum(axis=1))),-int(np.ptp(pres.sum(axis=1))))
  if best is None or score>best[0]:best=(score,allocation,pres)
 allocation=best[1]
 for r in records:r["outer_fold"]=allocation[r["donor"]]
 write_tsv(BASE/"inputs/reference_profiles.tsv",records)
 feature_rows=read_tsv(PAPER/"Supp3/inputs/menet_regions.tsv")
 assert len(feature_rows)==70339
 lengths={}
 for line in Path(str(REFERENCE)+".fai").read_text().splitlines():
  c,n,*_=line.split("\t")
  if c in {"chr"+str(k) for k in range(1,23)}:lengths[c]=int(n)
 offsets={};n=0
 for c in ["chr"+str(k) for k in range(1,23)]:
  offsets[c]=n;n+=(lengths[c]+999)//1000
 indices=np.array([offsets[r["chrom"]]+int(r["start"])//1000 for r in feature_rows])
 M=np.zeros((len(groups),len(indices)),np.float64);N=np.zeros_like(M);receipts=[]
 for i,r in enumerate(records):
  path=Path(r["counts"]);receipt=path.with_suffix(".json");old=load_json(receipt)
  assert sha(path)==old["output"]["sha256"],path
  assert old["inputs"]["bin_bp"]==1000
  assert old["inputs"]["coordinate"]=="hg38 one-based forward-C to zero-based; dyad within bin"
  assert Path(old["inputs"]["raw"]["path"]).resolve()==Path(r["source"]).resolve()
  with np.load(path) as z:
   group=groups.index((r["cell_type"],r["donor"]))
   M[group]+=z["M"][indices];N[group]+=z["N"][indices]
  receipts.append(stamp(receipt))
  if i%30==0:print("Prepared references",i+1,"/",len(records),flush=True)
 B=np.divide(M,N,out=np.full(M.shape,np.nan),where=N>=policy["minimum_donor_region_calls"]).astype(np.float32)
 np.savez_compressed(BASE/"inputs/reference_donors.npz",beta=B,methylated=M,total=N,
  cell_type=np.array([g[0] for g in groups]),donor=np.array([g[1] for g in groups]),
  fold=np.array([allocation[g[1]] for g in groups]),classes=np.array(classes),
  features=np.array([r["feature_id"] for r in feature_rows]))
 split_rows=[];selection_rows=[]
 for fold in [0,1,2,-1]:
  training=np.ones(len(groups),bool) if fold==-1 else np.array([allocation[g[1]]!=fold for g in groups])
  A=[];total=[];observed=[]
  for c in classes:
   g=training & (np.array([t for t,d in groups])==c)
   den=np.isfinite(B[g]).sum(axis=0)
   mean=np.divide(np.nansum(B[g],axis=0),den,out=np.full(len(indices),np.nan),where=den>0)
   A.append(mean);total.append(N[g].sum(axis=0));observed.append(den)
  A=np.array(A).T;total=np.array(total).T
  valid=np.isfinite(A).all(axis=1)&(total>=policy["minimum_training_class_calls"]).all(axis=1)
  chosen=set()
  for i in range(len(classes)):
   for j in range(i+1,len(classes)):
    effect=abs(A[:,i]-A[:,j]);eligible=np.flatnonzero(valid&(effect>=policy["minimum_contrast"]))
    ids=eligible[np.argsort(-effect[eligible],kind="stable")[:policy["regions_per_pair"]]]
    chosen.update(ids.tolist())
  ix=np.array(sorted(chosen),int)
  if len(ix)<100:raise ValueError("Insufficient training-only markers")
  np.savez_compressed(BASE/"inputs"/f"features_fold_{fold}.npz",indices=ix,A=A[ix].astype(np.float32),
                      imputation=A[ix].mean(axis=1).astype(np.float32),training_groups=np.flatnonzero(training))
  for k in ix:selection_rows.append(dict(fold=fold,feature_id=feature_rows[k]["feature_id"],
      chrom=feature_rows[k]["chrom"],start=feature_rows[k]["start"],end=feature_rows[k]["end"]))
  split_rows.append(dict(fold=fold,training_donors=len({groups[i][1] for i in np.flatnonzero(training)}),
      heldout_donors=len({groups[i][1] for i in np.flatnonzero(~training)}),
      complete_training_regions=int(valid.sum()),selected_regions=len(ix),
      heldout_classes=";".join(sorted({groups[i][0] for i in np.flatnonzero(~training)}))))
  print("Fold",fold,"selected",len(ix),"blood-informative regions",flush=True)
 write_tsv(BASE/"inputs/selected_regions.tsv",selection_rows)
 write_tsv(BASE/"source_data/reference_folds.tsv",split_rows)
 inventory=[s for s in read_tsv(sources["library_inventory"]) if s["domain"]=="blood"]
 X=[];sites=[];calls=[];sample_inputs=[]
 for s in inventory:
  sid=s["sample"]
  base=(ROOT/"cpg_calling/projections"/selection["caller_label"]/"menet") if sid in selection["samples_recalled"] else PAPER/"Supp3"
  count=base/"cache"/sid/"molecule_CpG_counts.npz"
  receipt=load_json(count.with_name("extraction.json"))
  assert sha(count)==receipt["output"]["sha256"]
  assert Path(receipt["inputs"]["bam"]["path"]).resolve()==Path(s["bam"]).resolve()
  with np.load(count) as z:
   x,meta=feature_vector(z,len(indices));m,n=cpg_counts(z)
   keep=(z["cpg_feature"]>=0)&(n>0)
   ns=np.bincount(z["cpg_feature"][keep],minlength=len(indices))
   nc=np.bincount(z["cpg_feature"][keep],weights=n[keep],minlength=len(indices))
  native_root=Path(selection["overlay_manifest"]).parent/"Supp3" if selection["selected"] else PAPER/"Supp3"
  native=np.load(native_root/"cache"/sid/"feature_scenarios.npz")["X"][0]
  assert np.array_equal(x.astype(np.float32),native,equal_nan=True)
  X.append(x.astype(np.float32));sites.append(ns);calls.append(nc);sample_inputs.append(stamp(count))
 np.savez_compressed(BASE/"inputs/patients.npz",X=np.stack(X),sites=np.stack(sites),calls=np.stack(calls),
                     samples=np.array([s["sample"] for s in inventory]))
 write_tsv(BASE/"inputs/patient_inventory.tsv",inventory)
 raw_url="https://ars.els-cdn.com/content/image/1-s2.0-S1934590916303605-mmc2.xlsx"
 write_json(BASE/"raw_data/donor_annotation_receipt.json",dict(url=raw_url,retrieved=now(),
     checksum_origin="SHA256 recorded at first retrieval",file=stamp(annotation)))
 provenance=dict(status="complete",completed_at=now(),script=stamp(__file__),
   model_policy=stamp(BASE/"inputs/model_policy.json"),reference_donors=len(donors),
   donor_cell_type_groups=len(groups),reference_profiles=len(records),
   single_cells=sum(r["cells"]==1 for r in records),pooled_profiles=sum(r["cells"]!=1 for r in records),
   classes=classes,feature_candidates=len(indices),donor_ids_from_publisher=True,
   full_native_patient_feature_parity=True,caller_selection=selection,
   inputs=[stamp(annotation),stamp(PAPER/"Supp3/inputs/menet_regions.tsv"),*receipts,*sample_inputs],
   outputs=[stamp(p) for p in sorted((BASE/"inputs").iterdir()) if p.is_file()],
   no_patient_diagnoses_or_classifier_scores_used_for_training=True,
   separate_collection="Newly collected studies are not automatically admitted to this frozen model experiment",
   limitations=["Region-level binomial simulation omits within-region heterogeneity and correlated molecule CpGs.",
                "Adult normal references do not represent malignant clones or all mature cell subtypes.",
                "The 17-class reference lacks independently labeled Treg, naive/memory lymphocytes and mature nucleated erythroid states."])
 write_json(BASE/"provenance/preparation.json",provenance)
 print("Prepared",len(records),"profiles,",len(donors),"true donors,",len(classes),"classes; 12 measured library masks.",flush=True)
if __name__=="__main__":main()
