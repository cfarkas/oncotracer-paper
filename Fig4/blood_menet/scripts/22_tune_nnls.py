#!/usr/bin/env python3
"""Tune reference-based NNLS on nested training groups; preserve the current figure.

Outer folds have been inspected in earlier development, so this is a development
comparison, not a newly independent validation. No patient diagnosis is fitted.
"""
import argparse, collections, json, os, resource, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from retraining_common import *
import nnls_refit_model as fits

EXPERIMENT = BASE
DEFAULT_OUTPUT = ROOT / "blood_menet/nnls_refit_20261123"
API = module("11_train_refined_models.py", "nnls_frozen_api")


def state(out, stage, **kwargs):
    write_json(out/"status.json", dict(updated_at=now(),stage=stage,**kwargs))


def metric(stats, x, y, n, recipe, exact_baseline=False):
    if exact_baseline:
        supported=stats["supported"]
        valid=(n>0)&np.isfinite(stats["A"][:,supported]).all(1)
        nr=int(valid.sum());nc=int(n[valid].sum())
        q=API.baseline(stats["A"][:,supported],x,n)
        pred=None if q is None else np.zeros(len(supported))
        if q is not None:pred[supported]=q
    else:pred,nr,nc=fits.fit(stats,x,n,recipe)
    represented=not np.any((y>0)&~stats["supported"])
    reason=("heldout_class_missing_in_training" if not represented else
            "insufficient_observed_evidence" if nr<50 or nc<100 else
            "numerical_failure" if pred is None else "")
    error=float(np.abs(pred-y).sum()/2) if not reason else 1.
    return pred, dict(evaluable=not bool(reason),reason=reason,total_variation=error,
                      observed_regions=nr,simulated_CpGs=nc)


def simulate(ref,patient,labels,classes,groups,ix,seed,mixtures):
    sim=API.Simulator(ref,patient,labels,classes,groups,
                      dict(ix=ix,imputation=np.full(len(ix),.5,np.float32)),seed,"cpu",False)
    for i,sid in enumerate(patient["samples"]):
        x,y,n=[a.cpu().numpy() for a in sim.draw(mixtures,i)]
        yield str(sid),x,y,n


def saved_features(task, fold):
    path=EXPERIMENT/"models"/f"{task}_coverage_flat_fold{fold}_seed{20261122+fold}"
    receipt=json.loads((path/"training.json").read_text());verify(receipt["feature_file"])
    data=load_npz(path/"features.npz")
    return data,receipt,path


def evaluate(ref,patient,args):
    rows=[];cells=[];inner_scores=[];selected=[];receipts=[]
    for task in ["broad","fine"]:
        labels=ref[task];classes=sorted(set(labels[(ref["role"]=="train")&(labels!="")]))
        for fold in range(3):
            state(args.output,"inner_validation",task=task,fold=fold,completed_folds=len(selected),total_folds=6)
            outer,test=API.groups_for(ref,labels,fold)
            features,receipt,folder=saved_features(task,fold)
            if classes!=features["classes"].tolist():raise ValueError("Changed class order")
            training_groups=set(receipt["inputs"]["train_groups"])
            validation_groups=set(receipt["inputs"]["validation_groups"])
            fit=outer[np.isin(ref["group"][outer],sorted(training_groups))]
            inner=outer[np.isin(ref["group"][outer],sorted(validation_groups))]
            if len(fit)+len(inner)!=len(outer):raise ValueError("Outer partition no longer matches training receipt")
            if set(ref["group"][test])&(training_groups|validation_groups):raise ValueError("Leaked outer group")
            if training_groups&validation_groups:raise ValueError("Leaked inner group")
            ix=features["ix"]
            stats=fits.reference_statistics(ref,labels,classes,fit,ix)
            if not np.allclose(stats["A"],features["A"],atol=2e-7,equal_nan=True):
                raise ValueError("Rebuilt inner reference differs from frozen training signature")
            scores=collections.defaultdict(list)
            for sid,x,y,n in simulate(ref,patient,labels,classes,inner,ix,20261123+fold+1000,args.inner_mixtures):
                for recipe in fits.RECIPES:
                    for j in range(len(x)):
                        _,m=metric(stats,x[j],y[j],n[j],recipe)
                        scores[recipe].append(m["total_variation"])
            for recipe,errors in scores.items():
                inner_scores.append(dict(task=task,fold=fold,recipe=recipe,attempts=len(errors),
                    mean_TV=float(np.mean(errors)),median_TV=float(np.median(errors))))
            choice=min(fits.RECIPES,key=lambda r:np.mean(scores[r]))
            selected.append(dict(task=task,fold=fold,recipe=choice,inner_mean_TV=float(np.mean(scores[choice])),
                                 rule="Minimum mean inner-validation total variation; fixed recipe order breaks ties"))
            print(f"{task} fold {fold}: inner selection {choice}",flush=True)
            # Refit selected reference summaries using all eligible outer-training groups.
            full=fits.reference_statistics(ref,labels,classes,outer,ix)
            path=args.output/"models"/f"{task}_fold{fold}.npz"
            np.savez_compressed(path,**full,ix=ix,classes=np.array(classes))
            meta=dict(task=task,fold=fold,source=stamp(folder/"training.json"),features=stamp(folder/"features.npz"),
                      selected_recipe=choice,train_groups=sorted(set(ref["group"][outer])),
                      inner_fit_groups=sorted(training_groups),inner_validation_groups=sorted(validation_groups),
                      heldout_groups=sorted(set(ref["group"][test])),refit_profiles=len(outer),
                      marker_reselection=False,signature=stamp(path))
            write_json(path.with_suffix(".json"),meta);receipts.append(stamp(path.with_suffix(".json")))
            state(args.output,"outer_evaluation",task=task,fold=fold,selected_recipe=choice,completed_folds=len(selected)-1,total_folds=6)
            methods=[("current_NNLS",features,"refit_NNLS",True)]
            methods += [(r,full,r,False) for r in fits.FIXED_COMPARATORS]
            methods += [("tuned_NNLS",full,choice,False)]
            for sid,x,y,n in simulate(ref,patient,labels,classes,test,ix,20261123+fold+900000,args.mixtures):
                for method,model,recipe,exact in methods:
                    for j in range(len(x)):
                        pred,m=metric(model,x[j],y[j],n[j],recipe,exact)
                        key=dict(task=task,fold=fold,coverage_sample=sid,replicate=j,method=method)
                        rows.append(dict(**key,recipe=recipe,**m))
                        for k,cell in enumerate(classes):
                            cells.append(dict(**key,cell_type=cell,true_fraction=float(y[j,k]),
                                predicted_fraction=float(pred[k]) if pred is not None else None,evaluable=m["evaluable"]))
            write_tsv(args.output/"source_data/inner_validation.tsv",inner_scores)
            write_tsv(args.output/"source_data/selected_recipes.tsv",selected)
            print(f"{task} fold {fold}: outer evaluation complete",flush=True)
    write_tsv(args.output/"source_data/heldout_mixtures.tsv",rows)
    write_tsv(args.output/"source_data/heldout_cell_types.tsv",cells)
    return pd.DataFrame(rows),pd.DataFrame(cells),pd.DataFrame(inner_scores),receipts


def projections(ref,patient,inner,args):
    output=[];models=[];choices=[]
    for task in ["broad","fine"]:
        labels=ref[task];classes=sorted(set(labels[(ref["role"]=="train")&(labels!="")]))
        ids=np.flatnonzero((ref["role"]=="train")&(labels!=""))
        ranking=inner[inner.task==task].groupby("recipe").mean_TV.mean()
        choice=min(fits.RECIPES,key=lambda r:ranking[r])
        choices.append(dict(task=task,recipe=choice,selection="Mean of three inner-validation scores only"))
        predictions=collections.defaultdict(list);counts=[]
        for seed in [20261222,20261223,20261224]:
            folder=EXPERIMENT/"models"/f"{task}_coverage_flat_fold-1_seed{seed}"
            receipt=json.loads((folder/"training.json").read_text());verify(receipt["feature_file"])
            features=load_npz(folder/"features.npz");ix=features["ix"]
            if classes!=features["classes"].tolist():raise ValueError("Different final taxonomy")
            full=fits.reference_statistics(ref,labels,classes,ids,ix)
            model_path=args.output/"models"/f"{task}_final_seed{seed}.npz"
            np.savez_compressed(model_path,**full,ix=ix,classes=np.array(classes))
            models.append(stamp(model_path))
            n=patient["sites"][:,ix];x=np.where(n>0,patient["X"][:,ix],features["imputation"])
            for method,model,recipe,exact in [("current_NNLS",features,"refit_NNLS",True),
                                              ("refit_NNLS",full,"refit_NNLS",False),
                                              ("tuned_NNLS",full,choice,False)]:
                values=[]
                for i in range(len(x)):
                    pred,m=metric(model,x[i],np.zeros(len(classes)),n[i],recipe,exact)
                    values.append(pred if pred is not None else np.full(len(classes),np.nan))
                predictions[method].append(values)
            counts.append(((n>0).sum(1),n.sum(1)))
        for method,pp in predictions.items():
            pp=np.asarray(pp);mean=pp.mean(0)
            for i,sid in enumerate(patient["samples"]):
                for k,cell in enumerate(classes):
                    good=np.isfinite(pp[:,i,k]).all()
                    output.append(dict(sample=str(sid),task=task,method=method,
                        recipe=choice if method=="tuned_NNLS" else "refit_NNLS",cell_type=cell,
                        fraction=float(mean[i,k]) if good else None,
                        reference_fit_min=float(pp[:,i,k].min()) if good else None,
                        reference_fit_max=float(pp[:,i,k].max()) if good else None,
                        observed_regions_min=int(min(c[0][i] for c in counts)),
                        observed_CpGs_min=int(min(c[1][i] for c in counts)),
                        status="exploratory_conditional_normal_reference_allocation" if good else "not_assessable",
                        clinical_cell_fraction_accuracy_validated=False))
    write_tsv(args.output/"source_data/patient_projections.tsv",output)
    write_tsv(args.output/"source_data/final_recipes.tsv",choices)
    return models


def summarize(df,cell,args):
    rows=[];paired=[];support=[]
    for (task,method),g in df.groupby(["task","method"]):
        shared=g[g.reason!="heldout_class_missing_in_training"]
        rows.append(dict(task=task,method=method,attempts=len(g),evaluable=int(g.evaluable.sum()),
            median_TV=float(g.total_variation.median()),mean_TV=float(g.total_variation.mean()),
            p90_TV=float(g.total_variation.quantile(.9)),shared_class_median_TV=float(shared.total_variation.median()),
            structurally_unrepresented=int((g.reason=="heldout_class_missing_in_training").sum()),
            numerical_failures=int((g.reason=="numerical_failure").sum())))
        base=df[(df.task==task)&(df.method=="current_NNLS")]
        matched=g.merge(base,on=["task","fold","coverage_sample","replicate"],suffixes=("_new","_base"),validate="one_to_one")
        both=matched.evaluable_new&matched.evaluable_base
        paired.append(dict(task=task,method=method,mean_paired_improvement=float((matched.total_variation_base-matched.total_variation_new).mean()),
            both_evaluable=int(both.sum()),both_evaluable_mean_improvement=float((matched.loc[both,"total_variation_base"]-matched.loc[both,"total_variation_new"]).mean())))
    for (task,method,label),g in cell.groupby(["task","method","cell_type"]):
        pos=g[g.evaluable&(g.true_fraction>0)];neg=g[g.evaluable&(g.true_fraction==0)]
        mae=float((pos.predicted_fraction-pos.true_fraction).abs().mean()) if len(pos) else None
        fpr=float((neg.predicted_fraction>.05).mean()) if len(neg) else None
        support.append(dict(task=task,method=method,cell_type=label,positive_MAE=mae,false_positive_rate=fpr,
            evaluable_positive=len(pos),folds=int(pos.fold.nunique()),
            supported=bool(len(pos)>=30 and pos.fold.nunique()>=2 and mae is not None and mae<=.1 and fpr is not None and fpr<=.1)))
    write_tsv(args.output/"source_data/method_comparison.tsv",rows)
    write_tsv(args.output/"source_data/paired_comparison.tsv",paired)
    write_tsv(args.output/"source_data/class_support.tsv",support)
    decisions=[]
    for task in ["broad","fine"]:
        current=next(r for r in rows if r["task"]==task and r["method"]=="current_NNLS")
        tuned=next(r for r in rows if r["task"]==task and r["method"]=="tuned_NNLS")
        improvement=1-tuned["median_TV"]/current["median_TV"]
        decisions.append(dict(task=task,relative_median_improvement=improvement,
            passes=bool(tuned["median_TV"]<=.15 and tuned["p90_TV"]<=.30 and improvement>=.10)))
    write_json(args.output/"acceptance_decision.json",dict(decisions=decisions,figure4_changed=False,
        clinical_accuracy_validated=False,independent_new_validation=False))
    return rows,paired,support,decisions


def report(df,cell,rows,decisions,args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"pdf.fonttype":42,
                         "axes.labelcolor":"black","xtick.color":"black","ytick.color":"black"})
    labels={"current_NNLS":"Current NNLS", "refit_NNLS":"Refitted references", "refit_simplex":"Sum-to-one fit",
            "reliability_NNLS":"Reliability weights", "reliability_simplex":"Reliability + sum-to-one",
            "median_simplex":"Median signatures + sum-to-one", "tuned_NNLS":"Inner-selected recipe"}
    output=args.output/"figures/NNLS_reference_refit_assessment.pdf"
    confusion=[];accuracies=[]
    with PdfPages(output) as pdf:
        fig,axs=plt.subplots(1,2,figsize=(14,5.7),layout="constrained")
        for ax,task in zip(axs,["broad","fine"]):
            data={r["method"]:r for r in rows if r["task"]==task}
            for i,method in enumerate(labels):
                value=data[method]["median_TV"]*100
                ax.barh(i,value,color="#2876A8" if task=="broad" else "#8064A2")
                ax.text(value+1,i,f"{value:.1f}",va="center",fontweight="bold")
            ax.set_yticks(range(len(labels)),list(labels.values()));ax.invert_yaxis();ax.set_xlim(0,108)
            ax.set_xlabel("Median mixture error (percentage points)")
            ax.set_title("Broad lineages" if task=="broad" else "Fine reference states",fontweight="bold",fontsize=16)
            ax.spines[["top","right"]].set_visible(False)
        pdf.savefig(fig);fig.savefig(output.with_suffix(".png"),dpi=180);plt.close(fig)
        keys=["fold","coverage_sample","replicate"]
        for task in ["broad","fine"]:
            g=cell[(cell.task==task)&(cell.method=="tuned_NNLS")]
            classes=sorted(g.cell_type.unique());names=classes+["Not assessable"]
            cm=np.zeros((len(classes),len(names)),int)
            for key,case in g.groupby(keys):
                if case.true_fraction.max()<.99999:continue
                truth=case.loc[case.true_fraction.idxmax(),"cell_type"]
                pred=case.loc[case.predicted_fraction.idxmax(),"cell_type"] if case.evaluable.all() else "Not assessable"
                cm[classes.index(truth),names.index(pred)]+=1
            total=int(cm.sum());accuracy=float(np.trace(cm[:,:len(classes)])/total) if total else None
            accuracies.append(dict(task=task,method="tuned_NNLS",pure_simulated_examples=total,accuracy=accuracy,
                                   not_assessable=int(cm[:,-1].sum())))
            for i,true in enumerate(classes):
                for j,pred in enumerate(names):confusion.append(dict(task=task,true_class=true,predicted_class=pred,count=int(cm[i,j])))
            norm=cm/np.maximum(cm.sum(1,keepdims=True),1)
            fig,ax=plt.subplots(figsize=(12,10),layout="constrained")
            ax.imshow(norm,vmin=0,vmax=1,cmap="Blues" if task=="broad" else "Purples")
            ax.set_xticks(range(len(names)),names,rotation=55,ha="right",fontsize=9)
            ax.set_yticks(range(len(classes)),classes,fontsize=9)
            for i in range(len(classes)):
                for j in range(len(names)):
                    if cm[i,j]:ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontweight="bold",fontsize=9,
                                      color="white" if norm[i,j]>.6 else "black")
            ax.set_title(f"{task.capitalize()} · tuned NNLS · simulated pure-reference cases",fontweight="bold",fontsize=15)
            ax.set_xlabel("Predicted reference class");ax.set_ylabel("Simulated reference class")
            pdf.savefig(fig);plt.close(fig)
    write_tsv(args.output/"source_data/confusion_matrices.tsv",confusion)
    write_tsv(args.output/"source_data/pure_reference_accuracy.tsv",accuracies)
    text=("NNLS reference refitting and nested tuning\n\n"
          "Thirteen fitting recipes were compared on inner study/donor groups. Each selected recipe was refitted on all outer training groups. "
          "Frozen feature sets came only from inner-fitting groups. Outer groups were excluded from reference learning and recipe selection.\n"
          "The outer folds have been inspected in earlier development. This is a development comparison, not newly independent validation. "
          "CPU simulations use fresh seeded methylation draws shared by all methods; these are not numerically identical to the earlier GPU draws.\n"
          "No NNLS training epochs exist. The learned objects are reference signatures, marker reliability weights and the inner-selected fit recipe. "
          "The published MEnet model and Nanomix LLSE are separate methods.\n\n"
          +pd.DataFrame(rows).to_string(index=False)+"\n\nAcceptance decisions\n"+json.dumps(decisions,indent=2)+"\n\n"
          "Total variation is half the sum of absolute mixture-fraction errors. Missing true reference classes, insufficient coverage and solver failures "
          "receive error 1; these failures remain in denominators. A better mixture fit does not establish clinical cell percentages.\n"
          "Pure-reference confusion matrices use synthetic cases with one reference state; their accuracy is distinct from mixture-fraction accuracy. "
          "Repeated simulations are not independent donors. No clinical diagnoses or AML challenge labels are used for training or selection.\n"
          "Final clinical predictions are conditional on the normal reference set. They are exploratory, not blast fractions, and do not replace Figure 4. "
          "Reference-fit ranges are not confidence intervals. More independent references are still required for cell states absent from training folds.\n")
    (args.output/"assessment_summary.txt").write_text(text)
    (args.output/"figures/NNLS_reference_refit_assessment_legend.txt").write_text(text)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=DEFAULT_OUTPUT)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--mixtures",type=int,default=48)
    p.add_argument("--inner-mixtures",type=int,default=16)
    args=p.parse_args();args.output=args.output.resolve()
    if (args.output/"completed.json").exists():raise SystemExit("Completed results already exist; use a new --output for another experiment")
    for name in ["inputs","models","source_data","figures","provenance","logs"]:(args.output/name).mkdir(parents=True,exist_ok=True)
    started=time.monotonic();torch.set_num_threads(args.threads)
    for item in json.loads((EXPERIMENT/"provenance/model_assessment.json").read_text())["inputs"]:verify(item)
    dependencies=[stamp(Path(__file__)),stamp(Path(__file__).with_name("nnls_refit_model.py")),
                  stamp(Path(__file__).with_name("11_train_refined_models.py"))]
    preserved=[stamp(ROOT/name) for name in ["Figure_4.pdf","Figure_4.svg","Figure_4.png","Supplementary_Table_Figure_4.csv"]]
    config=dict(started_at=now(),pid=os.getpid(),threads=args.threads,GPU_used=False,
        outer_folds=3,outer_mixtures_per_mask=args.mixtures,inner_mixtures_per_mask=args.inner_mixtures,
        configurations=fits.CONFIGS,selection="Inner mean total variation; same recipe order for ties",
        outer_folds_previously_inspected=True,new_independent_validation=False,clinical_truth_available=False,
        signature_learning="Equal-weight study means or medians; training-only biological-variance marker weights",
        donor_study_groups_disjoint=True,epochs_not_applicable=True,
        variance_floor_grid=[.0025,.01,.04],coverage_cap_grid=[5,20,100],
        no_L1_penalty=True,reason="L1 is constant under nonnegative sum-to-one constraints",
        dependencies=dependencies,preserved_figure=preserved,
        source_experiment=str(EXPERIMENT),inputs=[stamp(EXPERIMENT/"inputs"/name) for name in ["references.npz","patients.npz"]],
        software=dict(numpy=np.__version__,torch=torch.__version__),
        documentation=["https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.nnls.html",
                       "https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html"])
    write_json(args.output/"inputs/policy.json",config)
    ref=load_npz(EXPERIMENT/"inputs/references.npz");ref["fold"]=ref["fold"].astype(int)
    patient=load_npz(EXPERIMENT/"inputs/patients.npz")
    df,cell,inner,receipts=evaluate(ref,patient,args)
    state(args.output,"final_reference_refit")
    model_files=projections(ref,patient,inner,args)
    rows,paired,support,decisions=summarize(df,cell,args)
    report(df,cell,rows,decisions,args)
    for item in dependencies+preserved:verify(item)
    ru=resource.getrusage(resource.RUSAGE_SELF)
    result=dict(status="complete",completed_at=now(),elapsed_seconds=time.monotonic()-started,
        peak_RSS_GiB=ru.ru_maxrss/(1024**2),cpu_seconds=ru.ru_utime+ru.ru_stime,threads=args.threads,GPU_used=False,
        reference_receipts=receipts,final_models=model_files,decisions=decisions,
        figure4_changed=False,inputs=stamp(args.output/"inputs/policy.json"),
        source_data=[stamp(path) for path in sorted((args.output/"source_data").glob("*.tsv"))],
        report=stamp(args.output/"assessment_summary.txt"),figure=stamp(args.output/"figures/NNLS_reference_refit_assessment.pdf"))
    write_json(args.output/"completed.json",result)
    state(args.output,"complete",results=str(args.output/"assessment_summary.txt"),decisions=decisions)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)


if __name__ == "__main__":main()
