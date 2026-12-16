#!/usr/bin/env python3
"""Sparse methylation ablations with donor-separated model selection and hierarchical outputs."""
import argparse, collections, copy, hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
import torch
from torch import nn
import torch.nn.functional as F
from refined_common import *

def node_means(ref,labels,classes,groups):
 A=[]
 for label in classes:
  ids=groups[labels[groups]==label];means=[]
  for study in sorted(set(ref["study"][ids])):
   B=ref["beta"][ids[ref["study"][ids]==study]]
   den=np.isfinite(B).sum(axis=0)
   means.append(np.divide(np.nansum(B,axis=0),den,out=np.full(B.shape[1],np.nan),where=den>0))
  if not means:A.append(np.full(ref["beta"].shape[1],np.nan));continue
  means=np.stack(means);den=np.isfinite(means).sum(axis=0)
  A.append(np.divide(np.nansum(means,axis=0),den,out=np.full(means.shape[1],np.nan),where=den>0))
 return np.array(A,dtype=np.float32).T

def select_features(ref,labels,classes,groups,hierarchical=False,published_only=False,maximum=5000):
 A=node_means(ref,labels,classes,groups);supported=np.isfinite(A).any(axis=0)
 valid=np.isfinite(A[:,supported]).all(axis=1)
 if published_only:
  original=set(load_npz(PREVIOUS/"inputs/references.npz")["features"])
  valid &= np.array([name in original for name in ref["features"]])
 ranking=np.zeros(A.shape[0],np.float32);chosen=set();reasons=[]
 # A flat selector and within-parent selectors have separate candidate completeness.
 sets=[("all",np.flatnonzero(supported))]
 if hierarchical:
  sets += [(parent,np.array([i for i,c in enumerate(classes) if FINE_PARENT[c]==parent and supported[i]]))
     for parent in sorted(set(FINE_PARENT[c] for c in classes))]
 for name,indices in sets:
  if len(indices)<2:continue
  good=valid if name=="all" else np.isfinite(A[:,indices]).all(axis=1)
  if published_only:good&=valid
  for k,i in enumerate(indices):
   for j in indices[k+1:]:
    effect=np.abs(A[:,i]-A[:,j])
    candidates=np.flatnonzero(good&(effect>=.15))
    picks=candidates[np.argsort(-effect[candidates],kind="stable")[:128]]
    chosen.update(picks.tolist());ranking[picks]=np.maximum(ranking[picks],effect[picks])
    reasons.append(dict(node=name,left=classes[i],right=classes[j],eligible=len(candidates),selected=len(picks)))
 ix=np.array(sorted(chosen),np.int64)
 if len(ix)>maximum:ix=np.sort(ix[np.argsort(-ranking[ix],kind="stable")[:maximum]])
 if len(ix)<100:raise ValueError("Insufficient observed reference markers")
 A=A[ix];observed=np.isfinite(A)
 imputation=np.divide(np.nansum(A[:,supported],axis=1),observed[:,supported].sum(axis=1))
 return dict(ix=ix,A=A,imputation=imputation.astype(np.float32),supported=supported,reasons=reasons)

def groups_for(ref,labels,fold):
 use=(ref["role"]=="train")&(labels!="")
 fit=np.flatnonzero(use & ((ref["fold"]!=fold) if fold>=0 else True))
 test=np.flatnonzero(use & (ref["fold"]==fold)) if fold>=0 else np.array([],int)
 if set(ref["group"][fit])&set(ref["group"][test]):raise ValueError("Donor/study leakage")
 return fit,test

def inner_groups(ref,labels,groups,seed):
 rng=np.random.default_rng(seed);names=sorted(set(ref["group"][groups]));rng.shuffle(names)
 keep=set(groups.tolist());held=[]
 target=max(1,len(names)//5)
 for name in names:
  ids=[i for i in keep if ref["group"][i]==name];remain=np.array(sorted(keep-set(ids)),int)
  if len(set(labels[remain]))<len(set(labels[groups])):continue
  if len(remain)<5:continue
  held.extend(ids);keep-=set(ids)
  if len(set(ref["group"][held]))>=target:break
 if not held:raise ValueError("No donor/study-separated inner validation is possible")
 return np.array(sorted(keep),int),np.array(sorted(held),int)

def mixture_weights(rng,n,available,K):
 w=np.zeros((n,K),np.float32)
 # Vectorized Dirichlet draws, randomized sparse supports, and 25% pure mixtures.
 scores=rng.random((n,len(available)));ranks=np.argsort(np.argsort(scores,axis=1),axis=1)
 count=rng.integers(1,min(6,len(available))+1,n)
 count[np.arange(n)%4==0]=1;count[np.arange(n)%4==3]=len(available)
 values=rng.gamma(.7,1.,(n,len(available))).astype(np.float32)*(ranks<count[:,None])
 values/=values.sum(axis=1,keepdims=True);w[:,available]=values;return w

class Simulator:
 def __init__(self,ref,patient,labels,classes,groups,features,seed,device="cpu",training=False):
  self.rng=np.random.default_rng(seed);self.classes=classes;self.groups=groups;self.ix=features["ix"];self.training=training
  self.available=np.array([i for i,c in enumerate(classes) if np.any(labels[groups]==c)],int)
  self.pools={}
  for i in self.available:
   ids=groups[labels[groups]==classes[i]]
   studies=sorted(set(ref["study"][ids]))
   probabilities=np.array([1/(len(studies)*np.sum(ref["study"][ids]==ref["study"][j])) for j in ids])
   self.pools[i]=(ids,probabilities)
  self.B=ref["beta"][:,self.ix].copy()
  self.n=patient["sites"][:,self.ix].astype(np.int32)
  self.imputation=features["imputation"];self.device=device
  self.generator=torch.Generator(device=device).manual_seed(seed)
  self.Bt=torch.as_tensor(np.nan_to_num(self.B,nan=0),device=device)
  self.validt=torch.as_tensor(np.isfinite(self.B),device=device)
  self.nt=torch.as_tensor(self.n,dtype=torch.float32,device=device)
  self.it=torch.as_tensor(self.imputation,device=device)
 def draw(self,n,sample=None):
  weights=mixture_weights(self.rng,n,self.available,len(self.classes))
  w=torch.as_tensor(weights,device=self.device)
  beta=torch.zeros((n,len(self.ix)),device=self.device);valid=torch.ones_like(beta,dtype=torch.bool)
  for k in self.available:
   ids,p=self.pools[k];chosen=self.rng.choice(ids,n,p=p)
   beta+=w[:,k,None]*self.Bt[chosen]
   valid &= self.validt[chosen] | (w[:,k,None]==0)
  pi=self.rng.integers(len(self.n),size=n) if sample is None else np.full(n,sample)
  counts=self.nt[pi].clone();counts[~valid]=0
  if self.training:
   retention=.35+.65*torch.rand((n,1),generator=self.generator,device=self.device)
   counts=torch.binomial(counts,retention.expand_as(counts),generator=self.generator)
   beta=(beta+.01*torch.randn(beta.shape,generator=self.generator,device=self.device)).clamp(0,1)
  methylated=torch.binomial(counts,beta.clamp(0,1),generator=self.generator)
  x=torch.where(counts>0,methylated/counts.clamp_min(1),self.it)
  return x,w,counts

class CompositionNet(nn.Module):
 def __init__(self,features,classes,method,hidden=128,dropout=.1):
  super().__init__();self.method=method;self.classes=list(classes)
  multiplier=1 if method=="value_only" else 3
  self.encoder=nn.Sequential(nn.Linear(features*multiplier,hidden),nn.LayerNorm(hidden),nn.GELU(),
    nn.Dropout(dropout),nn.Linear(hidden,hidden),nn.GELU(),nn.Dropout(dropout))
  if method=="coverage_hierarchy":
   self.parents=sorted(set(FINE_PARENT[c] for c in classes))
   self.parent=nn.Linear(hidden,len(self.parents))
   self.child_heads=nn.ModuleList([nn.Linear(hidden,sum(FINE_PARENT[c]==p for c in classes)) for p in self.parents])
   self.indices=[torch.tensor([i for i,c in enumerate(classes) if FINE_PARENT[c]==p]) for p in self.parents]
  else:self.output=nn.Linear(hidden,len(classes))
 def forward(self,x,n):
  if self.method!="value_only":
   # Missingness is explicit; counts encode measurement strength without inventing calls.
   x=torch.cat([torch.where(n>0,x,.5), (n>0).to(x.dtype), torch.log1p(n.clamp(max=100))/math.log(101)],dim=1)
  z=self.encoder(x)
  if self.method!="coverage_hierarchy":return torch.softmax(self.output(z),dim=1)
  parent=torch.softmax(self.parent(z),dim=1)
  result=torch.zeros((len(z),len(self.classes)),device=z.device)
  for i,head in enumerate(self.child_heads):
   result[:,self.indices[i].to(z.device)]=parent[:,i,None]*torch.softmax(head(z),dim=1)
  return result

def predict(model,x,n,device):
 model.eval();output=[]
 with torch.inference_mode():
  for k in range(0,len(x),128):
   xx=torch.as_tensor(x[k:k+128],dtype=torch.float32,device=device)
   nn_=torch.as_tensor(n[k:k+128],dtype=torch.float32,device=device)
   output.append(model(xx,nn_).cpu().numpy())
 return np.concatenate(output)

def fit(ref,patient,task,method,fold,seed,args):
 labels=ref[task];classes=sorted(set(labels[(ref["role"]=="train")&(labels!="")]))
 outer,_=groups_for(ref,labels,fold)
 train,inner=inner_groups(ref,labels,outer,seed)
 features=select_features(ref,labels,classes,train,hierarchical=method=="coverage_hierarchy")
 name=f"{task}_{method}_fold{fold}_seed{seed}";folder=BASE/"models"/name;folder.mkdir(parents=True,exist_ok=True)
 identity=dict(reference=sha(BASE/"inputs/references.npz"),patient=sha(BASE/"inputs/patients.npz"),
   script=sha(__file__),common=sha(Path(__file__).with_name("refined_common.py")),policy=sha(BASE/"inputs/policy.json"),
   task=task,method=method,fold=fold,seed=seed,max_steps=args.max_steps,batch_size=args.batch_size,features=features["ix"].tolist(),
   train_groups=sorted(set(ref["group"][train])),validation_groups=sorted(set(ref["group"][inner])))
 receipt=folder/"training.json";device=args.device
 torch.manual_seed(seed)
 model=CompositionNet(len(features["ix"]),classes,method).to(device)
 if receipt.exists():
  old=json.loads(receipt.read_text())
  if old["inputs"]!=identity:raise ValueError("Completed model identity changed: "+name)
  verify(old["weights"]);verify(old["feature_file"]);model.load_state_dict(torch.load(folder/"weights.pt",weights_only=True,map_location=device))
  return dict(model=model,features=features,classes=classes,folder=folder,train=train,inner=inner)
 train_sim=Simulator(ref,patient,labels,classes,train,features,seed,device,True)
 val_sim=Simulator(ref,patient,labels,classes,inner,features,seed+100000,device,False)
 vx,vy,vn=val_sim.draw(512)
 good=((vn>0).sum(1)>=50)&(vn.sum(1)>=100)
 if good.sum()<8:raise ValueError("Insufficient donor-separated inner validation")
 vx,vy,vn=[a[good].cpu().numpy() for a in [vx,vy,vn]]
 optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
 scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.max_steps,eta_min=.00003)
 best=np.inf;best_state=None;best_step=0;stale=0;history=[];started=time.monotonic()
 for step in range(1,args.max_steps+1):
  x,y,n=train_sim.draw(args.batch_size);good=((n>0).sum(1)>=50)&(n.sum(1)>=100)
  if good.sum()<2:continue
  model.train();optimizer.zero_grad(set_to_none=True)
  p=model(x[good],n[good]);loss=-(y[good]*torch.log(p.clamp_min(1e-8))).sum(1).mean()
  loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step();scheduler.step()
  if step%250==0 or step==args.max_steps:
   pred=predict(model,vx,vn,device);tv=np.abs(pred-vy).sum(1)/2
   score=float(-(vy*np.log(np.clip(pred,1e-8,1))).sum(1).mean())
   history.append(dict(step=step,train_loss=float(loss.detach().cpu()),inner_cross_entropy=score,
    inner_median_TV=float(np.median(tv)),inner_cases=len(vy),seconds=time.monotonic()-started))
   if score<best-1e-4:
    best=score;best_step=step;stale=0;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
   else:stale+=1
   write_tsv(folder/"learning_curve.tsv",history)
   status("training_refined",model=name,step=step,max_steps=args.max_steps,inner_median_TV=float(np.median(tv)))
   print(name,step,"inner donor TV",round(float(np.median(tv)),4),flush=True)
   if step>=2000 and stale>=12:break
 if best_state is None:raise RuntimeError("No valid training updates")
 model.load_state_dict(best_state);torch.save(best_state,folder/"weights.pt")
 np.savez_compressed(folder/"features.npz",**{k:features[k] for k in ["ix","A","imputation","supported"]},classes=np.array(classes))
 write_tsv(folder/"marker_selection.tsv",features["reasons"])
 write_json(receipt,dict(status="complete",completed_at=now(),inputs=identity,weights=stamp(folder/"weights.pt"),
  feature_file=stamp(folder/"features.npz"),classes=classes,best_step=best_step,steps=step,
  inner_validation_is_separate_donors_or_studies=True,training_simulation_not_real_mixture_truth=True,
  supervised_profiles=len(train),inner_validation_profiles=len(inner),seconds=time.monotonic()-started))
 del train_sim,val_sim
 return dict(model=model,features=features,classes=classes,folder=folder,train=train,inner=inner)

def baseline(A,x,n):
 valid=(n>0)&np.isfinite(A).all(1)
 if valid.sum()<50 or n[valid].sum()<100:return None
 weights=np.sqrt(np.minimum(n[valid],20))
 try:coefficients=nnls(A[valid]*weights[:,None],x[valid]*weights,maxiter=10000)[0]
 except RuntimeError:return None
 return coefficients/coefficients.sum() if coefficients.sum()>0 else None

def load_model(folder,device):
 receipt=json.loads((folder/"training.json").read_text());verify(receipt["weights"]);verify(receipt["feature_file"])
 z=load_npz(folder/"features.npz");model=CompositionNet(len(z["ix"]),z["classes"],receipt["inputs"]["method"]).to(device)
 model.load_state_dict(torch.load(folder/"weights.pt",weights_only=True,map_location=device))
 return dict(model=model,features=z,classes=z["classes"].tolist(),receipt=receipt,folder=folder)

def evaluate(ref,patient,args):
 rows=[];per_class=[]
 for task in ["broad","fine"]:
  labels=ref[task];classes=sorted(set(labels[(ref["role"]=="train")&(labels!="")]))
  methods=["coverage_flat"] if task=="broad" else ["value_only","coverage_flat","coverage_hierarchy"]
  for fold in range(3):
   outer,test=groups_for(ref,labels,fold)
   models={method:load_model(BASE/"models"/f"{task}_{method}_fold{fold}_seed{20261122+fold}",args.device) for method in methods}
   # Shared attempted mixtures and raw masks; different methods may use different markers.
   control=select_features(ref,labels,classes,outer,hierarchical=task=="fine")
   new_published=select_features(ref,labels,classes,outer,published_only=True)
   legacy=outer[np.isin(ref["study"][outer],["GSE87196","GSE186458","GSE167998"])]
   old_published=select_features(ref,labels,classes,legacy,published_only=True)
   feature_sets={"NNLS_expanded_markers":control,"NNLS_expanded_references":new_published,"NNLS_initial_reference_studies":old_published}
   feature_sets.update({key:value["features"] for key,value in models.items()})
   # Exactly the same features, reference donors and study balancing as each network.
   feature_sets.update({"NNLS_matched_"+key:value["features"] for key,value in models.items()})
   union=np.unique(np.concatenate([value.get("ix") for value in feature_sets.values()]))
   A=node_means(ref,labels,classes,outer)[union]
   supported=np.isfinite(A).any(0)
   impute=np.nanmean(A,axis=1);impute=np.where(np.isfinite(impute),impute,.5).astype(np.float32)
   simulator=Simulator(ref,patient,labels,classes,test,dict(ix=union,imputation=impute),20261122+900000+fold,args.device,False)
   lookup={int(v):i for i,v in enumerate(union)}
   for pi,sid in enumerate(patient["samples"]):
    x,y,n=[a.cpu().numpy() for a in simulator.draw(args.mixtures,pi)]
    for method,features in feature_sets.items():
     sub=np.array([lookup[int(v)] for v in features["ix"]])
     xx=x[:,sub];nn_=n[:,sub].copy()
     if method not in models:
      valid_class=np.isfinite(features["A"]).any(0)
      usable=np.isfinite(features["A"][:,valid_class]).all(1)
      nn_[:,~usable]=0
     # Missing entries use each method's training-reference imputation.
     xx=np.where(nn_>0,xx,features["imputation"])
     if method in models:pred=predict(models[method]["model"],xx,nn_,args.device)
     else:
      valid_class=np.isfinite(features["A"]).any(0)
      pred=np.full((len(x),len(classes)),np.nan)
      for j in range(len(x)):
       v=baseline(features["A"][:,valid_class],xx[j],nn_[j])
       if v is not None:pred[j]=0;pred[j,valid_class]=v
     for j in range(len(x)):
      enough=(nn_[j]>0).sum()>=50 and nn_[j].sum()>=100
      represented=not np.any((y[j]>0)&~features["supported"])
      reason="heldout_class_missing_in_training" if not represented else "insufficient_observed_evidence" if not enough else "numerical_failure" if not np.isfinite(pred[j]).all() else ""
      tv=float(np.abs(pred[j]-y[j]).sum()/2) if not reason else 1.
      rows.append(dict(task=task,fold=fold,coverage_sample=str(sid),replicate=j,method=method,
        evaluable=not bool(reason),reason=reason,total_variation=tv,observed_regions=int((nn_[j]>0).sum()),simulated_CpGs=int(nn_[j].sum())))
      for k,c in enumerate(classes):
       per_class.append(dict(task=task,fold=fold,coverage_sample=str(sid),replicate=j,method=method,cell_type=c,
         true_fraction=float(y[j,k]),predicted_fraction=float(pred[j,k]) if np.isfinite(pred[j,k]) else None,
         evaluable=not bool(reason)))
   del simulator,models
   print("Evaluated",task,"fold",fold,flush=True)
 write_tsv(BASE/"source_data/heldout_mixtures.tsv",rows)
 write_tsv(BASE/"source_data/heldout_cell_types.tsv",per_class)
 summaries=[]
 for task in ["broad","fine"]:
  for method in sorted({r["method"] for r in rows if r["task"]==task}):
   rr=[r for r in rows if r["task"]==task and r["method"]==method]
   error=np.array([r["total_variation"] for r in rr]);shared=[r["total_variation"] for r in rr if r["reason"]!="heldout_class_missing_in_training"]
   summaries.append(dict(task=task,method=method,attempted=len(rr),evaluable=sum(r["evaluable"] for r in rr),
     median_TV=float(np.median(error)),p90_TV=float(np.quantile(error,.9)),mean_TV=float(error.mean()),
     shared_class_median_TV=float(np.median(shared)) if shared else None,
     structurally_unrepresented=sum(r["reason"]=="heldout_class_missing_in_training" for r in rr)))
 write_tsv(BASE/"source_data/method_comparison.tsv",summaries)
 support=[]
 for task in ["broad","fine"]:
  for method in sorted({r["method"] for r in per_class if r["task"]==task}):
   for cell in sorted({r["cell_type"] for r in per_class if r["task"]==task}):
    rr=[r for r in per_class if r["task"]==task and r["method"]==method and r["cell_type"]==cell]
    pos=[r for r in rr if r["evaluable"] and r["true_fraction"]>0]
    neg=[r for r in rr if r["evaluable"] and r["true_fraction"]==0]
    mae=float(np.mean([abs(r["predicted_fraction"]-r["true_fraction"]) for r in pos])) if pos else None
    fp=float(np.mean([r["predicted_fraction"]>.05 for r in neg])) if neg else None
    folds=len({r["fold"] for r in pos})
    support.append(dict(task=task,method=method,cell_type=cell,evaluable_positive=len(pos),folds=folds,
      positive_MAE=mae,false_positive_rate=fp,supported=bool(len(pos)>=30 and folds>=2 and mae is not None and mae<=.10 and fp is not None and fp<=.10)))
 write_tsv(BASE/"source_data/class_support.tsv",support)
 return summaries,support

def project(ref,patient,args,support):
 rows=[];external=[];challenge=[]
 for task in ["broad","fine"]:
  labels=ref[task];methods=["coverage_flat"] if task=="broad" else ["value_only","coverage_flat","coverage_hierarchy"]
  for method in methods:
   models=[load_model(BASE/"models"/f"{task}_{method}_fold-1_seed{20261222+i}",args.device) for i in range(3)]
   predicted=[];cover=[]
   for model in models:
    ix=model["features"]["ix"];xx=patient["X"][:,ix];n=patient["sites"][:,ix]
    xx=np.where(np.isfinite(xx),xx,model["features"]["imputation"])
    predicted.append(predict(model["model"],xx,n,args.device));cover.append(((n>0).sum(1),n.sum(1)))
   pp=np.stack(predicted);mean=pp.mean(0);classes=models[0]["classes"]
   supported={r["cell_type"]:r["supported"] for r in support if r["task"]==task and r["method"]==method}
   for i,sid in enumerate(patient["samples"]):
    nr=min(x[0][i] for x in cover);nc=min(x[1][i] for x in cover);adequate=nr>=50 and nc>=100
    for j,cell in enumerate(classes):
     rows.append(dict(sample=str(sid),task=task,method=method,cell_type=cell,parent=FINE_PARENT.get(cell,cell),
       percent=float(mean[i,j]*100) if adequate else None,raw_model_percent=float(mean[i,j]*100),
       seed_min_percent=float(pp[:,i,j].min()*100),seed_max_percent=float(pp[:,i,j].max()*100),
       observed_regions_min=int(nr),observed_CpGs_min=int(nc),supported=supported.get(cell,False),
       status="exploratory_normal_reference_allocation" if adequate else "insufficient_observed_evidence"))
   # Untouched sorted-cell study and separately labelled leukemia challenge.
   # Report one ensemble result per biological profile, not three seed replicates.
   for role in ["external_sorted_test","leukemia_challenge"]:
    ids=np.flatnonzero((ref["role"]==role)&((ref[task]!="") if role=="external_sorted_test" else True))
    if not len(ids):continue
    results=[];coverage=[]
    for model in models:
     ix=model["features"]["ix"];X=ref["beta"][ids][:,ix];finite=np.isfinite(X)
     # Array probe presence is a binary mask, never treated as sequencing depth.
     n=finite.astype(np.int32);xx=np.where(finite,X,model["features"]["imputation"])
     results.append(predict(model["model"],xx,n,args.device));coverage.append(finite.sum(1))
    mean=np.mean(results,axis=0);observed=np.min(coverage,axis=0)
    for ii,ri in enumerate(ids):
     truth=str(ref[task][ri])
     if role=="external_sorted_test":
      valid=truth in classes and observed[ii]>=50
      tv=1-float(mean[ii,classes.index(truth)]) if valid else 1.
      external.append(dict(sample=str(ref["id"][ri]),study=str(ref["study"][ri]),task=task,method=method,
       seed="three_seed_mean",truth=truth,evaluable=valid,total_variation=tv,
       predicted_class=classes[int(mean[ii].argmax())],observed_regions=int(observed[ii]),
       independent_study=True,platform="450k array; binary coverage mask; not ONT validation"))
     else:
      for k,cell in enumerate(classes):
       challenge.append(dict(sample=str(ref["id"][ri]),study=str(ref["study"][ri]),task=task,method=method,
        cell_type=cell,percent=float(mean[ii,k]*100),observed_regions=int(observed[ii]),
        phenotype=str(ref["fine"][ri]),donor_group=str(ref["group"][ri]),
        interpretation="AML sorted-state normal-reference allocation; no blast-fraction truth"))

 write_tsv(BASE/"source_data/patient_candidates.tsv",rows)
 write_tsv(BASE/"source_data/external_sorted_test.tsv",external)
 if challenge:write_tsv(BASE/"source_data/leukemia_challenge.tsv",challenge)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--device",default="cuda:0");p.add_argument("--threads",type=int,default=4)
 p.add_argument("--max-steps",type=int,default=15000);p.add_argument("--batch-size",type=int,default=128)
 p.add_argument("--mixtures",type=int,default=48);p.add_argument("--stage",choices=["all","train","evaluate"],default="all")
 a=p.parse_args();torch.set_num_threads(a.threads)
 if a.device.startswith("cuda"):torch.cuda.set_per_process_memory_fraction(.33)
 ref=load_npz(BASE/"inputs/references.npz");patient=load_npz(BASE/"inputs/patients.npz")
 ref["fold"]=ref["fold"].astype(int)
 if a.stage in ["all","train"]:
  for task in ["broad","fine"]:
   methods=["coverage_flat"] if task=="broad" else ["value_only","coverage_flat","coverage_hierarchy"]
   for fold in [0,1,2,-1]:
    seeds=[20261122+fold] if fold>=0 else [20261222,20261223,20261224]
    for method in methods:
     for seed in seeds:
      result=fit(ref,patient,task,method,fold,seed,a);del result
      if a.device.startswith("cuda"):torch.cuda.empty_cache()
 if a.stage in ["all","evaluate"]:
  summaries,support=evaluate(ref,patient,a);project(ref,patient,a,support)
  write_json(BASE/"provenance/model_assessment.json",dict(status="complete",completed_at=now(),script=stamp(__file__),
    policy=stamp(BASE/"inputs/policy.json"),inputs=[stamp(BASE/"inputs/references.npz"),stamp(BASE/"inputs/patients.npz")],
    outputs=[stamp(p) for p in sorted((BASE/"source_data").glob("*.tsv"))],
    figures_changed=False,classification_improvement_requires_external_review=True,
    independent_clinical_validation=False,methods=summaries))
  status("model_assessment_complete",figure4_changed=False)
if __name__=="__main__":main()
