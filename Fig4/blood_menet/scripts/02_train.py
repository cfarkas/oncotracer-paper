#!/usr/bin/env python3
"""Fresh blood-focused MEnet training with donor-blocked sparse-mixture tests."""
from pathlib import Path
import argparse, copy, importlib.util, json, sys, time
import numpy as np
from scipy.optimize import nnls
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[2];PAPER=ROOT.parent;BASE=ROOT/"blood_menet";RETRAIN=False
sys.path.insert(0,str(ROOT/"scripts"))
from common import load_json,read_tsv,write_tsv,write_json,stamp,sha,now
spec=importlib.util.spec_from_file_location("published_menet_architecture",PAPER/"Supp3/raw_data/MEnet/source/MEnet/models.py")
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
MEnet=module.MEnet

def mixture_weights(rng,count,classes):
 out=np.zeros((count,len(classes)),np.float32)
 for i in range(count):
  kind=i%4
  n=1 if kind==0 else len(classes) if kind==3 else rng.integers(2,min(6,len(classes))+1)
  selected=rng.choice(len(classes),n,replace=False)
  out[i,selected]=rng.dirichlet(np.full(n,.7))
 return out

class Simulator:
 def __init__(self,ref,patient,indices,A,groups,seed,training):
  self.rng=np.random.default_rng(seed);self.classes=ref["classes"].tolist()
  self.indices=indices;self.A=A;self.training=training
  labels=ref["cell_type"];self.available=[i for i,c in enumerate(self.classes) if np.any(labels[groups]==c)]
  self.pool={i:groups[labels[groups]==self.classes[i]] for i in self.available}
  self.B=ref["beta"][:,indices].copy()
  self.n=patient["sites"][:,indices].astype(np.int32)
  self.imputation=A.mean(axis=1)
  if training:
   for j,c in enumerate(self.classes):
    g=np.flatnonzero(labels==c)
    self.B[g]=np.where(np.isfinite(self.B[g]),self.B[g],A[:,j])
 def draw(self,count,patient_index=None):
  rng=self.rng
  wsmall=mixture_weights(rng,count,self.available)
  w=np.zeros((count,len(self.classes)),np.float32);w[:,self.available]=wsmall
  beta=np.zeros((count,len(self.indices)),np.float32);valid=np.ones_like(beta,bool)
  donors=[]
  for i in self.available:
   chosen=rng.choice(self.pool[i],count)
   values=self.B[chosen]
   active=w[:,i]>0
   valid&=np.isfinite(values)|(~active[:,None])
   beta+=w[:,i,None]*np.nan_to_num(values,nan=0)
   donors.append(chosen)
  pi=rng.integers(0,len(self.n),count) if patient_index is None else np.full(count,patient_index)
  n=self.n[pi].copy();n[~valid]=0
  if self.training:
   # Simulate additional loss of observed sites; never add observed CpGs.
   retain=rng.uniform(.65,1.,count)
   n=rng.binomial(n,retain[:,None]).astype(np.int32)
   beta=np.clip(beta+rng.normal(0,.01,beta.shape),0,1)
  m=rng.binomial(n,np.clip(beta,0,1))
  x=np.divide(m,n,out=np.broadcast_to(self.imputation,(count,len(self.indices))).copy(),where=n>0).astype(np.float32)
  return x,w,n,pi,np.stack(donors,axis=1)
def model_from(policy,features,classes):
 a=policy["architecture"]
 return MEnet(features,a["hidden_dim"],a["dropout_rate"],a["n_layers"],a["activation"],classes)
def predict(model,x):
 model.eval()
 with torch.inference_mode():
  return np.concatenate([torch.softmax(model(torch.from_numpy(x[i:i+128])),dim=1).numpy() for i in range(0,len(x),128)])
def train(policy,ref,patient,fold,seed):
 f=np.load(BASE/"inputs"/f"features_fold_{fold}.npz");ix=f["indices"];A=f["A"];groups=f["training_groups"]
 out=BASE/"models"/f"fold_{fold}_seed_{seed}";out.mkdir(exist_ok=True)
 inputs=[BASE/"inputs/reference_donors.npz",BASE/"inputs/patients.npz",BASE/"inputs/model_policy.json",
         BASE/"inputs"/f"features_fold_{fold}.npz",Path(__file__),
         PAPER/"Supp3/raw_data/MEnet/source/MEnet/models.py"]
 identities=[stamp(p) for p in inputs]
 receipt=out/"training.json"
 if receipt.exists():
  old=load_json(receipt)
  if old["inputs"]!=identities and not RETRAIN:raise ValueError("Changed completed training inputs; use a new experiment version or explicit --retrain")
  if old["inputs"]==identities:
   assert sha(out/"weights.pt")==old["weights"]["sha256"]
   model=model_from(policy,len(ix),len(ref["classes"]))
   model.load_state_dict(torch.load(out/"weights.pt",map_location="cpu",weights_only=True))
   return model,ix,A,old
 torch.manual_seed(seed);np.random.seed(seed)
 torch.set_num_threads(policy["training"]["torch_threads"])
 model=model_from(policy,len(ix),len(ref["classes"]))
 optimizer=torch.optim.AdamW(model.parameters(),lr=policy["training"]["learning_rate"],
                             weight_decay=policy["training"]["weight_decay"])
 sim=Simulator(ref,patient,ix,A,groups,seed,True)
 validation=Simulator(ref,patient,ix,A,groups,seed+100000,True)
 vx,vy,vn,_,_=validation.draw(384)
 vgood=(vn>0).sum(axis=1)>=policy["evaluation"]["minimum_observed_regions"]
 assert vgood.any()
 vx=vx[vgood];vy=vy[vgood]
 best=np.inf;beststate=None;beststep=0;stale=0;history=[];started=time.monotonic()
 cfg=policy["training"]
 for step in range(1,cfg["max_steps"]+1):
  x,y,n,_,_=sim.draw(cfg["batch_size"])
  good=(n>0).sum(axis=1)>=policy["evaluation"]["minimum_observed_regions"]
  if good.sum()<2:continue
  model.train();optimizer.zero_grad(set_to_none=True)
  logits=model(torch.from_numpy(x[good]))
  loss=-(torch.from_numpy(y[good])*F.log_softmax(logits,dim=1)).sum(dim=1).mean()
  loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
  if step%cfg["validation_every"]==0:
   v=predict(model,vx)
   value=float(-(vy*np.log(np.clip(v,1e-8,1))).sum(axis=1).mean())
   tv=float(np.median(abs(v-vy).sum(axis=1)/2))
   history.append(dict(step=step,train_cross_entropy=float(loss),validation_cross_entropy=value,
                       validation_median_TV=tv,elapsed_seconds=time.monotonic()-started))
   if value<best-1e-4:
    best=value;beststate=copy.deepcopy(model.state_dict());beststep=step;stale=0
   else:stale+=1
   print("Training",fold,seed,"step",step,"simulation-validation TV",round(tv,4),
         "elapsed",round(time.monotonic()-started),flush=True)
   if step>=cfg["min_steps"] and stale>=cfg["patience"]:break
 assert beststate is not None
 model.load_state_dict(beststate);torch.save(beststate,out/"weights.pt")
 write_tsv(out/"learning_curve.tsv",history)
 meta=dict(status="complete",completed_at=now(),fold=fold,seed=seed,features=len(ix),
  classes=ref["classes"].tolist(),best_step=beststep,executed_steps=step,
  seconds=time.monotonic()-started,inputs=identities,weights=stamp(out/"weights.pt"),
  architecture=policy["architecture"],random_initialization=True,pretrained_weights_used=False,
  training_donors=sorted(set(ref["donor"][groups].tolist())),
  early_stopping="Independent simulated mixtures of training donors only; no outer-test outcomes used",
  validation_cross_entropy=best)
 write_json(receipt,meta);return model,ix,A,meta

def evaluate(policy,ref,patient,models):
 rows=[];predictions=[];truths=[];count_masks=[];donor_choices=[];fold_ids=[];sample_ids=[];kinds=[]
 classes=ref["classes"].tolist()
 for fold,(model,ix,A,meta) in enumerate(models):
  held=np.flatnonzero(ref["fold"]==fold)
  assert not set(meta["training_donors"])&set(ref["donor"][held])
  sim=Simulator(ref,patient,ix,A,held,policy["seed"]+900000+fold,False)
  fold_predictions=[];fold_true=[];fold_baseline=[];fold_n=[];fold_pi=[];fold_donors=[]
  for pi,sid in enumerate(patient["samples"]):
   x,w,n,pidx,donor=sim.draw(policy["evaluation"]["mixtures_per_patient_per_fold"],pi)
   mean=predict(model,x)
   for rep in range(len(x)):
    good=n[rep]>0
    enough=good.sum()>=policy["evaluation"]["minimum_observed_regions"] and n[rep].sum()>=policy["evaluation"]["minimum_simulated_CpGs"]
    baseline=np.full(len(classes),np.nan)
    error=""
    if enough:
     try:
      root=np.sqrt(n[rep,good])
      ww,_=nnls(A[good]*root[:,None],x[rep,good]*root,maxiter=10000)
      if ww.sum()<=0:raise ValueError("All-zero NNLS")
      baseline=ww/ww.sum()
     except Exception as exc:error=str(exc)
    for method,v in [("blood_MEnet",mean[rep]),("matched_NNLS",baseline)]:
     valid=bool(enough and np.isfinite(v).all())
     rows.append(dict(fold=fold,sample=str(sid),replicate=rep,mixture_kind="pure" if rep%4==0 else "all_available" if rep%4==3 else "sparse",
       method=method,evaluable=valid,observed_regions=int(good.sum()),simulated_CpGs=int(n[rep].sum()),
       TV=float(abs(v-w[rep]).sum()/2) if valid else 1.,
       mean_absolute_error=float(abs(v-w[rep]).mean()) if valid else 1.,
       maximum_absolute_error=float(abs(v-w[rep]).max()) if valid else 1.,
       failure=error if enough else "insufficient_shared_test_reference_evidence"))
    fold_predictions.append(mean[rep]);fold_baseline.append(baseline);fold_true.append(w[rep])
    fold_n.append(int(good.sum()));fold_pi.append(str(sid));fold_donors.append(donor[rep])
  np.savez_compressed(BASE/"source_data"/f"heldout_fold_{fold}.npz",
   predictions=np.array(fold_predictions),baseline=np.array(fold_baseline),truth=np.array(fold_true),
   samples=np.array(fold_pi),observed_regions=np.array(fold_n),donor_indices=np.array(fold_donors),
   available_classes=np.array(sim.available),selected_indices=ix)
  print("Completed held-out donor test",fold,len(fold_true),"mixtures",flush=True)
 write_tsv(BASE/"source_data/heldout_metrics.tsv",rows)
 assessments=[]
 for fold in [0,1,2,-1]:
  for method in ["blood_MEnet","matched_NNLS"]:
   rr=[r for r in rows if r["method"]==method and (fold==-1 or r["fold"]==fold)]
   values=np.array([r["TV"] for r in rr])
   assessments.append(dict(fold=fold,method=method,attempted=len(rr),evaluable=sum(r["evaluable"] for r in rr),
     median_TV=float(np.median(values)),mean_TV=float(values.mean()),p90_TV=float(np.quantile(values,.9))))
 write_tsv(BASE/"source_data/heldout_summary.tsv",assessments)
 class_rows=[]
 for j,c in enumerate(classes):
  positives=[];false=[];all_errors=[]
  for fold in [0,1,2]:
   z=np.load(BASE/"source_data"/f"heldout_fold_{fold}.npz")
   good=(z["observed_regions"]>=policy["evaluation"]["minimum_observed_regions"]) & np.isfinite(z["baseline"]).all(axis=1)
   pred=z["predictions"][good,j];truth=z["truth"][good,j]
   positives.extend(abs(pred[truth>0]-truth[truth>0]).tolist())
   false.extend((pred[truth==0]>policy["evaluation"]["false_positive_fraction_threshold"]).tolist())
   all_errors.extend(abs(pred-truth).tolist())
  pmae=float(np.mean(positives)) if positives else None;fpr=float(np.mean(false)) if false else None
  passed=(pmae is not None and fpr is not None and pmae<=policy["evaluation"]["class_gate_max_mean_positive_absolute_error"]
          and fpr<=policy["evaluation"]["class_gate_max_false_positive_rate"])
  class_rows.append(dict(cell_type=c,positive_examples=len(positives),absent_examples=len(false),
    mean_positive_absolute_error=pmae,false_positive_rate_above_5percent=fpr,
    mean_absolute_error=float(np.mean(all_errors)),passes_synthetic_class_gate=passed))
 write_tsv(BASE/"source_data/class_assessment.tsv",class_rows)
 lookup={(r["fold"],r["method"]):r for r in assessments}
 full=lookup[-1,"blood_MEnet"];base=lookup[-1,"matched_NNLS"]
 improvement=(base["median_TV"]-full["median_TV"])/max(base["median_TV"],1e-8)
 gates=dict(median_TV_at_most_15pp=full["median_TV"]<=.15,
            p90_TV_at_most_30pp=full["p90_TV"]<=.30,
            relative_median_improvement_at_least_10percent=improvement>=.10,
            improves_mean_TV_in_each_fold=all(lookup[f,"blood_MEnet"]["mean_TV"]<lookup[f,"matched_NNLS"]["mean_TV"] for f in [0,1,2]),
            all_attempts_evaluable=full["evaluable"]==full["attempted"])
 report=dict(status="completed_heldout_donor_synthetic_test",completed_at=now(),gates=gates,
  passes_global_synthetic_gates=all(gates.values()),relative_median_TV_improvement=improvement,
  summary=assessments,class_assessment=class_rows,independent_donor_splits=True,
  clinical_accuracy_validated=False,malignant_cell_fraction_validated=False,
  biological_fraction_accuracy_validated=False,publication_promoted=False,
  comparison="Blood-focused random-initialized MEnet vs matched coverage-weighted NNLS",
  limitations=load_json(BASE/"provenance/preparation.json")["limitations"])
 write_json(BASE/"source_data/model_assessment.json",report)
 return report

def project(policy,ref,patient,models,assessment):
 ix=models[0][1]
 assert all(np.array_equal(m[1],ix) for m in models)
 data=np.where(np.isfinite(patient["X"][:,ix]),patient["X"][:,ix],models[0][2].mean(axis=1)).astype(np.float32)
 full=np.stack([predict(m[0],data) for m in models])
 null=np.stack([predict(m[0],np.broadcast_to(m[2].mean(axis=1),(1,len(ix))).astype(np.float32)) for m in models])
 rows=[];coverage=[]
 for i,sid in enumerate(patient["samples"]):
  n=patient["sites"][i,ix];covered=int((n>0).sum())
  coverage.append(dict(sample=str(sid),candidate_regions=len(ix),observed_regions=covered,
     observed_region_percent=100*covered/len(ix),observed_CpGs=int(n.sum()),
     fraction_denominator=f"Conditional on the {len(ref['classes'])} modeled normal hematopoietic reference states"))
  for j,c in enumerate(ref["classes"]):
   rows.append(dict(sample=str(sid),cell_type=str(c),fraction=float(full[:,i,j].mean()),
     percent=100*float(full[:,i,j].mean()),seed_min_percent=100*float(full[:,i,j].min()),
     seed_max_percent=100*float(full[:,i,j].max()),missing_only_percent=100*float(null[:,0,j].mean()),
     observed_regions=covered,selected_regions=len(ix),
     method="Blood-focused MEnet; three fresh random initializations",
     estimate_status="exploratory_normal_reference_projection",
     calibration_status="passes_global_synthetic_gates" if assessment["passes_global_synthetic_gates"] else "failed_global_synthetic_gates",
     denominator=f"{len(ref['classes'])} modeled normal hematopoietic references; not whole-sample purity or blast fraction"))
 write_tsv(BASE/"source_data/patient_cell_fractions.tsv",rows)
 write_tsv(BASE/"source_data/patient_feature_coverage.tsv",coverage)
 import csv
 with (BASE/"source_data/patient_cell_percentages.csv").open("w",newline="",encoding="utf-8-sig") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 np.savez_compressed(BASE/"source_data/patient_predictions.npz",fractions=full,
     missing_only=null,samples=patient["samples"],classes=ref["classes"],indices=ix)
 return rows

def main():
 global BASE,RETRAIN
 a=argparse.ArgumentParser();a.add_argument("--fold",type=int);a.add_argument("--final-only",action="store_true");a.add_argument("--experiment",choices=["17states","coarse8"],default="17states");a.add_argument("--retrain",action="store_true");args=a.parse_args()
 if args.experiment=="coarse8":BASE=BASE/"coarse8"
 RETRAIN=args.retrain
 prep=load_json(BASE/"provenance/preparation.json");policy=load_json(BASE/"inputs/model_policy.json")
 for item in prep["outputs"]:assert sha(item["path"])==item["sha256"],item["path"]
 ref=dict(np.load(BASE/"inputs/reference_donors.npz"));patient=dict(np.load(BASE/"inputs/patients.npz"))
 torch.set_num_threads(policy["training"]["torch_threads"]);torch.set_num_interop_threads(1)
 torch.use_deterministic_algorithms(True)
 if args.fold is not None:
  train(policy,ref,patient,args.fold,policy["seed"]+args.fold);return
 models=[]
 if not args.final_only:
  for fold in [0,1,2]:models.append(train(policy,ref,patient,fold,policy["seed"]+fold))
  assessment=evaluate(policy,ref,patient,models)
 else:assessment=load_json(BASE/"source_data/model_assessment.json")
 final=[train(policy,ref,patient,-1,policy["seed"]+100+i) for i in range(3)]
 project(policy,ref,patient,final,assessment)
 outputs=[p for p in (BASE/"source_data").iterdir() if p.is_file()]
 write_json(BASE/"provenance/training.json",dict(status="complete",completed_at=now(),
  script=stamp(__file__),preparation=stamp(BASE/"provenance/preparation.json"),
  models=[stamp(p) for p in sorted((BASE/"models").glob("*/training.json"))],
  outputs=[stamp(p) for p in outputs],trained_from_scratch=True,transfer_learning=False,
  patient_diagnoses_used=False,figure4_promotion=False))
 print("Blood MEnet complete",json.dumps(assessment["gates"]),flush=True)
if __name__=="__main__":main()
