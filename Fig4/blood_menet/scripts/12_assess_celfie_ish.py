#!/usr/bin/env python3
"""CelFiE-ISH native likelihood, with vectorized EM and whole-read holdouts.

The published class constructs every per-read likelihood term. The vectorized
EM is tested against its native two_step implementation; a separate optional
whole-molecule fit combines disjoint read-window terms before updating weights.
No regional beta is copied across CpG positions.
"""
import argparse, collections, fcntl, importlib.util, json, sys, time
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import nnls
from refined_common import *
RAW=ROOT/"raw_data/celfie_ish"
sys.path.insert(0,str(RAW))
spec=importlib.util.spec_from_file_location("published_celfie_ish",RAW/"deconvolution_models/celfie_ish.py")
native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)

def fit_log_terms(L,initial=None,seed=20261122,restarts=3,max_iterations=2000,tolerance=1e-7):
 if L.ndim!=2 or not L.shape[1] or not np.isfinite(L).all():raise ValueError("No finite read likelihood")
 shift=L.max(axis=0);P=np.exp(L-shift)
 rng=np.random.default_rng(seed);best=None;restart_fractions=[];restart_scores=[]
 for repeat in range(restarts):
  alpha=np.asarray(initial,float).copy() if initial is not None else rng.dirichlet(np.ones(L.shape[0]))
  alpha/=alpha.sum()
  for iteration in range(max_iterations):
   den=np.maximum(alpha@P,np.finfo(float).tiny)
   updated=alpha*(P/den).sum(axis=1)/P.shape[1]
   updated/=updated.sum()
   change=np.abs(updated-alpha).mean()/np.abs(alpha).mean()
   if iteration and change<tolerance:break
   alpha=updated
  score=float(np.log(np.maximum(alpha@P,np.finfo(float).tiny)).sum()+shift.sum())
  restart_fractions.append(alpha.copy());restart_scores.append(score)
  if best is None or score>best["log_likelihood"]:
   best=dict(fractions=alpha,log_likelihood=score,iterations=iteration+1,
     converged=bool(change<tolerance),relative_update=float(change),best_restart=repeat)
 best["restart_min"]=np.min(restart_fractions,axis=0)
 best["restart_max"]=np.max(restart_fractions,axis=0)
 best["restart_log_likelihood_range"]=float(np.ptp(restart_scores))
 return best

def verify_native_parity():
 beta=[np.array([[.05,.1,.2],[.8,.9,.95]]),np.array([[.2,.1],[.9,.8]])]
 reads=[np.array([[1,1,0],[2,2,2],[1,1,1],[2,2,0]]),np.array([[1,1],[2,2]])]
 initial=[.42,.58]
 upstream=native.CelfieISH(reads,beta,num_iterations=2000,convergence_criteria=1e-9,alpha=initial)
 expected,_=upstream.two_step();L=np.hstack(upstream.log_term1)
 actual=fit_log_terms(L,initial=initial,restarts=1,tolerance=1e-9)
 error=float(np.max(np.abs(expected-actual["fractions"])))
 if error>1e-8:raise ValueError("Native CelFiE-ISH parity failure")
 return dict(max_fraction_difference=error,native_log_likelihood=upstream.log_likelihood(expected),
   vectorized_log_likelihood=actual["log_likelihood"],source=stamp(RAW/"deconvolution_models/celfie_ish.py"))

def sample_calls(z,atlas,threshold=80):
 shift={70:0,80:2,90:4}[threshold]
 target=atlas["coordinate"];site_map=np.searchsorted(target,z["cpg_coordinate"])
 safe=np.minimum(site_map,len(target)-1);valid=(site_map<len(target))&(target[safe]==z["cpg_coordinate"])
 keep=(((z["flags"]>>shift)&1)>0)&valid[z["cpg_idx"]]
 return dict(read=z["read_idx"][keep],site=site_map[z["cpg_idx"][keep]],
   meth=(((z["flags"][keep]>>(shift+1))&1)>0).astype(np.int8))

def likelihood_terms(calls,atlas,min_cpg=1):
 groups=atlas["region"][calls["site"]];order=np.argsort(groups,kind="stable");groups=groups[order]
 boundaries=np.r_[0,np.flatnonzero(np.diff(groups))+1,len(groups)]
 reads=[];betas=[];origins=[];counts=[];accepted_sites=[];accepted_meth=[]
 for start,end in zip(boundaries[:-1],boundaries[1:]):
  use=order[start:end];sites=np.unique(calls["site"][use]);rids=np.unique(calls["read"][use])
  rr=np.searchsorted(rids,calls["read"][use]);cc=np.searchsorted(sites,calls["site"][use])
  X=np.zeros((len(rids),len(sites)),np.int8)
  X[rr,cc]=calls["meth"][use]+1
  keep=(X>0).sum(axis=1)>=min_cpg
  if not keep.any():continue
  X=X[keep];rids=rids[keep];A=atlas["beta"][sites].T
  if not np.isfinite(A).all():raise ValueError("Missing reference values reached native ISH")
  reads.append(X);betas.append(A);origins.append(rids);counts.append((X>0).sum(1))
  chosen=np.isin(calls["read"][use],rids)
  accepted_sites.append(calls["site"][use][chosen]);accepted_meth.append(calls["meth"][use][chosen])
 if not reads:return None
 model=native.CelfieISH(reads,betas)
 L=np.hstack(model.log_term1);origin=np.concatenate(origins);n=np.concatenate(counts)
 ids,inverse=np.unique(origin,return_inverse=True)
 whole=np.zeros((L.shape[0],len(ids)),np.float64)
 for k in range(L.shape[0]):np.add.at(whole[k],inverse,L[k])
 whole_counts=np.bincount(inverse,weights=n).astype(np.int32)
 return dict(L=L,origin=origin,window_counts=n,whole_L=whole,read_ids=ids,whole_counts=whole_counts,
  site=np.concatenate(accepted_sites),meth=np.concatenate(accepted_meth),windows=len(reads))

def split_reads(calls,seed=20261122):
 unique=np.unique(calls["read"]);rng=np.random.default_rng(seed)
 shuffled=unique.copy();rng.shuffle(shuffled)
 held=set(shuffled[:max(1,len(shuffled)//5)].tolist())
 hold=np.array([int(r) in held for r in calls["read"]],bool)
 return ({k:v[~hold] for k,v in calls.items()},{k:v[hold] for k,v in calls.items()})

def count_baseline(terms,atlas):
 n=np.bincount(terms["site"],minlength=len(atlas["coordinate"]))
 m=np.bincount(terms["site"],weights=terms["meth"],minlength=len(n))
 keep=n>0;A=atlas["beta"][keep];x=m[keep]/n[keep];weight=np.sqrt(np.minimum(n[keep],20))
 w=nnls(A*weight[:,None],x*weight,maxiter=10000)[0]
 if w.sum()<=0:raise ValueError("No NNLS composition")
 return w/w.sum()

def pattern_scores(L,w):
 return logsumexp(L+np.log(np.maximum(w,1e-300))[:,None],axis=0)

def _assess_one(task):
 sample,args=task;sid=sample["sample"];atlas=load_npz(BASE/"inputs/celfie_atlas.npz")
 path=BASE/"cache/reads"/sid/"molecule_CpG_counts.npz"
 out=BASE/"source_data/celfie_ish"/sid;out.mkdir(parents=True,exist_ok=True)
 identity=dict(calls=stamp(path),atlas=stamp(BASE/"inputs/celfie_atlas.npz"),script=stamp(__file__),
   native=stamp(RAW/"deconvolution_models/celfie_ish.py"),minimum_CpGs=[1,2,4],threshold=80,max_iterations=args.iterations,
   common=stamp(Path(__file__).with_name("refined_common.py")))
 receipt=out/"completed.json"
 if receipt.exists():
  old=json.loads(receipt.read_text())
  if old["inputs"]==identity:
   for item in old["outputs"]:verify(item)
   print("Verified CelFiE-ISH",sid,flush=True);return
 calls=sample_calls(load_npz(path),atlas)
 train_calls,test_calls=split_reads(calls)
 fractions=[];statistics=[];coverage=[]
 for minimum in [1,2,4]:
  full=likelihood_terms(calls,atlas,minimum)
  train=likelihood_terms(train_calls,atlas,minimum)
  test=likelihood_terms(test_calls,atlas,minimum)
  if full is None or train is None or test is None or len(train["read_ids"])<50 or len(test["read_ids"])<10:
   coverage.append(dict(sample=sid,minimum_CpGs=minimum,status="insufficient_molecules",
    molecules=len(full["read_ids"]) if full else 0,read_windows=len(full["origin"]) if full else 0,
    observed_CpGs=len(np.unique(full["site"])) if full else 0,observed_calls=len(full["site"]) if full else 0))
   continue
  coverage.append(dict(sample=sid,minimum_CpGs=minimum,status="evaluated",molecules=len(full["read_ids"]),
   read_windows=len(full["origin"]),observed_CpGs=len(np.unique(full["site"])),observed_calls=len(full["site"])))
  fits={};train_fits={}
  for method,key in [("CelFiE_ISH_native","L"),("CelFiE_ISH_whole_molecule","whole_L")]:
   fits[method]=fit_log_terms(full[key],max_iterations=args.iterations)
   train_fits[method]=fit_log_terms(train[key],max_iterations=args.iterations)
  fits["matched_CpG_NNLS"]=dict(fractions=count_baseline(full,atlas),converged=True,iterations=0)
  train_fits["matched_CpG_NNLS"]=dict(fractions=count_baseline(train,atlas),converged=True,iterations=0)
  baseline_score=pattern_scores(test["whole_L"],train_fits["matched_CpG_NNLS"]["fractions"])
  for method,fit in fits.items():
   w=fit["fractions"]
   for ci,(cell,value) in enumerate(zip(atlas["cells"],w)):
    fractions.append(dict(sample=sid,minimum_CpGs=minimum,method=method,cell_type=str(cell),percent=100*float(value),
      denominator="normal whole-body reference allocations; no malignant-cell or exact cell-count claim",
      restart_min_percent=float(fit["restart_min"][ci]*100) if "restart_min" in fit else None,
      restart_max_percent=float(fit["restart_max"][ci]*100) if "restart_max" in fit else None,
      restart_range_is_confidence_interval=False))
   score=pattern_scores(test["whole_L"],train_fits[method]["fractions"])
   difference=score-baseline_score
   # Resample whole held-out molecules, preserving all their CpGs and windows.
   boot=[]
   brng=np.random.default_rng(20261122)
   for _ in range(500):
    ii=brng.integers(len(score),size=len(score))
    boot.append(float(difference[ii].sum()/test["whole_counts"][ii].sum()))
   statistics.append(dict(sample=sid,minimum_CpGs=minimum,method=method,
    training_molecules=len(train["read_ids"]),test_molecules=len(test["read_ids"]),
    heldout_log_likelihood_per_CpG=float(score.sum()/test["whole_counts"].sum()),
    improvement_over_matched_NNLS_per_CpG=float(difference.sum()/test["whole_counts"].sum()),
    improvement_bootstrap_lower=float(np.quantile(boot,.025)),improvement_bootstrap_upper=float(np.quantile(boot,.975)),
    full_fit_converged=fit["converged"],iterations=fit["iterations"],
    training_fit_converged=train_fits[method]["converged"],training_fit_iterations=train_fits[method]["iterations"],
    max_restart_fraction_range=float(np.max(fit["restart_max"]-fit["restart_min"])) if "restart_min" in fit else None,
    interpretation="Whole-read predictive validation; not cell-composition accuracy validation"))
  print("CelFiE-ISH",sid,"minimum CpGs",minimum,"molecules",len(full["read_ids"]),flush=True)
 write_tsv(out/"coverage.tsv",coverage)
 outputs=[stamp(out/"coverage.tsv")]
 if fractions:write_tsv(out/"fractions.tsv",fractions);outputs.append(stamp(out/"fractions.tsv"))
 if statistics:write_tsv(out/"heldout_patterns.tsv",statistics);outputs.append(stamp(out/"heldout_patterns.tsv"))
 write_json(receipt,dict(status="complete",completed_at=now(),inputs=identity,outputs=outputs,
  no_pseudo_reads=True,no_per_region_beta_duplication=True,unassigned_reference_CpGs_excluded=True,clinical_validation=False))

def assess_one(task):
 sample,args=task
 out=BASE/"source_data/celfie_ish"/sample["sample"];out.mkdir(parents=True,exist_ok=True)
 # A completed-sample pilot may overlap the subsequent cohort driver safely.
 with (out/".assessment.lock").open("a+") as handle:
  fcntl.flock(handle,fcntl.LOCK_EX)
  return _assess_one(task)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--workers",type=int,default=2)
 p.add_argument("--iterations",type=int,default=10000);p.add_argument("--parity-only",action="store_true")
 p.add_argument("--sample",action="append",help="Assess only these completed samples; do not emit the cohort completion receipt")
 a=p.parse_args()
 if a.iterations<1 or a.workers<1:p.error("Iterations and workers must be positive")
 write_json(BASE/"provenance/celfie_native_parity.json",verify_native_parity())
 if a.parity_only:return
 inventory=read_tsv(BASE/"inputs/patient_inventory.tsv")
 if a.sample:
  selected=set(a.sample)
  if selected-set(r["sample"] for r in inventory):p.error("Unknown sample")
  inventory=[r for r in inventory if r["sample"] in selected]
 # CPU jobs use independent samples; each process has bounded BLAS threads.
 from concurrent.futures import ProcessPoolExecutor
 with ProcessPoolExecutor(max_workers=a.workers) as pool:list(pool.map(assess_one,[(s,a) for s in inventory]))
 if a.sample:return
 for name in ["coverage","fractions","heldout_patterns"]:
  rows=[]
  for sample in inventory:
   path=BASE/"source_data/celfie_ish"/sample["sample"]/(name+".tsv")
   if path.exists():rows.extend(read_tsv(path))
  if rows:write_tsv(BASE/"source_data"/("celfie_ish_"+name+".tsv"),rows)
 write_json(BASE/"provenance/celfie_assessment.json",dict(status="complete",completed_at=now(),script=stamp(__file__),
  source=stamp(RAW/"deconvolution_models/celfie_ish.py"),patients=len(inventory),
  receipts=[stamp(BASE/"source_data/celfie_ish"/s["sample"]/"completed.json") for s in inventory],
  no_ground_truth_cell_fractions=True,figures_changed=False))
if __name__=="__main__":main()
