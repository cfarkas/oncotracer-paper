#!/usr/bin/env python3
"""Independent arithmetic, donor separation, input and prediction audit."""
from pathlib import Path
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/"blood_menet"
sys.path.insert(0,str(ROOT/"scripts"))
from common import load_json,read_tsv,write_tsv,write_json,stamp,sha,now
_stamp=stamp
def stamp(path):
 d=_stamp(path);d.pop("mtime_ns",None);return d
_write_json=write_json
def write_json(path,data):
 p=Path(path)
 if p.exists():
  old=load_json(p)
  if {k:v for k,v in old.items() if k!="completed_at"}=={k:v for k,v in data.items() if k!="completed_at"}:return
 _write_json(p,data)
def validate(base):
 checks=0
 def check(value,label):
  nonlocal checks
  if not value:raise AssertionError(str(base)+": "+label)
  checks+=1
 prep=load_json(base/"provenance/preparation.json");train=load_json(base/"provenance/training.json")
 policy=load_json(base/"inputs/model_policy.json")
 for item in prep["outputs"]+train["models"]+train["outputs"]+[train["script"],train["preparation"]]:
  check(sha(item["path"])==item["sha256"],"changed provenance "+item["path"])
 check(train["trained_from_scratch"] and not train["transfer_learning"] and not train["patient_diagnoses_used"],"training independence")
 ref=dict(np.load(base/"inputs/reference_donors.npz"));p=dict(np.load(base/"inputs/patients.npz"))
 check(len(p["samples"])==12 and len(set(p["samples"]))==12,"12 patient coverage masks")
 check(np.array_equal(np.isfinite(p["X"]),p["sites"]>0),"measured-feature missingness")
 for donor in set(ref["donor"]):check(len(set(ref["fold"][ref["donor"]==donor]))==1,"global donor block")
 metrics=read_tsv(base/"source_data/heldout_metrics.tsv")
 for fold in [0,1,2,-1]:
  z=dict(np.load(base/"inputs"/f"features_fold_{fold}.npz"))
  expected=np.arange(len(ref["donor"])) if fold==-1 else np.flatnonzero(ref["fold"]!=fold)
  check(np.array_equal(z["training_groups"],expected),"training groups "+str(fold))
  for j,c in enumerate(ref["classes"]):
   g=expected[ref["cell_type"][expected]==c];b=ref["beta"][g][:,z["indices"]]
   A=np.nansum(b,axis=0)/np.isfinite(b).sum(axis=0)
   check(np.allclose(z["A"][:,j],A,rtol=1e-6,atol=1e-7),"training-only reference means")
  if fold==-1:continue
  held=dict(np.load(base/"source_data"/f"heldout_fold_{fold}.npz"))
  check(np.all(ref["fold"][held["donor_indices"]]==fold),"held-out donor selection")
  check(np.allclose(held["truth"].sum(axis=1),1,atol=1e-6),"mixture normalization")
  check(np.allclose(held["predictions"].sum(axis=1),1,atol=1e-6),"prediction normalization")
  for method,key in [("blood_MEnet","predictions"),("matched_NNLS","baseline")]:
   rows=[r for r in metrics if int(r["fold"])==fold and r["method"]==method]
   check(len(rows)==len(held["truth"]),"all attempts retained")
   valid=np.array([r["evaluable"]=="True" for r in rows])
   tv=np.where(valid,np.abs(held[key]-held["truth"]).sum(axis=1)/2,1.)
   check(np.allclose(tv,[float(r["TV"]) for r in rows],atol=1e-7),"independent error arithmetic")
 report=load_json(base/"source_data/model_assessment.json")
 for row in report["summary"]:
  rr=[r for r in metrics if r["method"]==row["method"] and (row["fold"]==-1 or int(r["fold"])==row["fold"])]
  v=np.array([float(r["TV"]) for r in rr])
  check(np.isclose(np.median(v),row["median_TV"]),"median error including failed attempts")
  check(sum(r["evaluable"]=="True" for r in rr)==row["evaluable"],"evaluable count")
 check(not report["publication_promoted"] and not report["clinical_accuracy_validated"],"no unsupported promotion")
 check(report["passes_global_synthetic_gates"]==all(report["gates"].values()),"gate consistency")
 pred=dict(np.load(base/"source_data/patient_predictions.npz"))
 check(np.isfinite(pred["fractions"]).all() and np.allclose(pred["fractions"].sum(axis=2),1,atol=1e-6),"three-model simplex")
 check(np.array_equal(pred["samples"],p["samples"]),"patient identity")
 check(pred["fractions"].shape==(3,12,len(ref["classes"])),"three independent initializations")
 coverage=read_tsv(base/"source_data/patient_feature_coverage.tsv")
 for i,row in enumerate(coverage):
  check(int(row["observed_regions"])==int((p["sites"][i,pred["indices"]]>0).sum()),"observed regions, not imputation")
 write_json(base/"provenance/validation.json",dict(status="passed",completed_at=now(),checks=checks,
   script=stamp(__file__),training=stamp(base/"provenance/training.json"),assessment=stamp(base/"source_data/model_assessment.json"),
   clinical_accuracy_validated=False,publication_promoted=False))
 return report,checks
def main():
 rows=[];total=0;reports=[]
 for base,label in [(BASE,"17 normal blood/marrow states"),(BASE/"coarse8","8 coarse normal blood/marrow states")]:
  report,count=validate(base);total+=count;reports.append((label,report))
  for r in report["summary"]:
   rows.append(dict(experiment=label,**r,global_synthetic_gates_passed=report["passes_global_synthetic_gates"],
                    publication_promoted=report["publication_promoted"]))
 import csv
 with (BASE/"model_comparison.csv").open("w",newline="",encoding="utf-8-sig") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 lines=["Blood-focused MEnet: completed donor-separated pilot","",
 "197 adult reference profiles from 37 published donors; Farlik2016/GSE87196.",
 "Frozen first experiment: newly downloaded studies are not yet training inputs.",
 "Fresh random initialization of published MEnet architecture; no transfer learning.",
 "Three donor-blocked splits; region selection uses training donors only.",
 "Patient coverage masks approximate sparsity. Clinical diagnoses are not training targets.",
 "Baseline: coverage-weighted NNLS with identical training references and regions.",""]
 for label,report in reports:
  lines.append(label)
  for r in report["summary"]:
   if r["fold"]==-1:lines.append(f"  {r['method']}: median TV {100*r['median_TV']:.2f} pp; {r['evaluable']}/{r['attempted']} evaluable.")
  lines.append("  Promotion gates: "+str(report["gates"]))
 lines+=["","TV is half the sum of absolute composition errors. Unevaluable attempts receive TV=1.",
 "The eight-category task merges progenitors and was proposed after the first pilot; it is exploratory.",
 "Errors across different taxonomies are not like-for-like method comparisons.",
 "Neither candidate passes the frozen global acceptance gates. Figure 4 retains native projections.",
 "Patient outputs are exploratory normal-reference allocations, not validated whole-sample fractions or blast purity.",
 "Single-cell and sorted-cell references are pooled within the true donor before training; they do not create extra independent donors.",
 "Downloaded datasets need assembly/coordinates, assay, donor, cell-label and duplicate-cohort audits before admission.",
 "Sorted blasts may support malignant references. Bulk leukemia specimens do not supply pure-cell composition truth."]
 (BASE/"RESULTS.txt").write_text("\n".join(lines)+"\n")
 write_json(BASE/"validation.json",dict(status="passed",completed_at=now(),checks=total,script=stamp(__file__),
  experiments=[stamp(b/"provenance/validation.json") for b in [BASE,BASE/"coarse8"]],
  comparison=stamp(BASE/"model_comparison.csv"),results=stamp(BASE/"RESULTS.txt"),publication_promoted=False))
 print("Blood-model arithmetic and provenance checks passed:",total,flush=True)
if __name__=="__main__":main()
