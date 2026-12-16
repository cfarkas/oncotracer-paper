#!/usr/bin/env python3
"""Audit completed NNLS tuning, disjoint groups, mixture arithmetic and frozen figure parity."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from refined_common import ROOT, stamp, verify, write_json, write_tsv, now


def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,default=ROOT/"blood_menet/nnls_refit_20261123")
    out=p.parse_args().output.resolve();done=json.loads((out/"completed.json").read_text())
    policy=json.loads((out/"inputs/policy.json").read_text());checks=[]
    def check(name,value):
        checks.append(dict(check=name,passed=bool(value)))
        if not value:raise AssertionError(name)
    check("Completed CPU experiment",done["status"]=="complete" and not done["GPU_used"])
    for item in [done["inputs"],done["report"],done["figure"],*done["reference_receipts"],*done["final_models"],
                 *done["source_data"],*policy["inputs"],*policy["dependencies"],*policy["preserved_figure"]]:
        verify(item);check("Recorded content identity "+item["path"],True)
    data=out/"source_data"
    summary=pd.read_csv(data/"method_comparison.tsv",sep="\t")
    mixtures=pd.read_csv(data/"heldout_mixtures.tsv",sep="\t")
    cells=pd.read_csv(data/"heldout_cell_types.tsv",sep="\t")
    inner=pd.read_csv(data/"inner_validation.tsv",sep="\t")
    selected=pd.read_csv(data/"selected_recipes.tsv",sep="\t")
    check("All inner recipes and outer splits retained",len(inner)==13*6 and len(selected)==6)
    for _,r in selected.iterrows():
        scores=inner[(inner.task==r.task)&(inner.fold==r.fold)]
        winner=scores[scores.recipe==r.recipe].iloc[0]
        check(f"{r.task} {r.fold} chose an inner-score minimum",abs(winner.mean_TV-scores.mean_TV.min())<1e-12)
        meta=json.loads((out/"models"/f"{r.task}_fold{r.fold}.json").read_text())
        verify(meta["source"]);verify(meta["features"]);verify(meta["signature"])
        fit=set(meta["inner_fit_groups"]);val=set(meta["inner_validation_groups"]);test=set(meta["heldout_groups"])
        check(f"{r.task} {r.fold} excludes outer and inner held-out groups",not(fit&val or fit&test or val&test)
              and set(meta["train_groups"])==fit|val)
    check("Complete paired outer simulations",len(mixtures)==2*3*12*policy["outer_mixtures_per_mask"]*7)
    keys=["task","fold","coverage_sample","replicate","method"]
    check("No duplicate per-method attempts",not mixtures.duplicated(keys).any())
    check("No duplicate cell rows",not cells.duplicated(keys+["cell_type"]).any())
    check("All attempted truths conserve one unit of reference mass",
          np.allclose(cells.groupby(keys).true_fraction.sum(),1,atol=3e-7))
    good=cells[cells.evaluable]
    check("Evaluable fitted mixtures conserve nonnegative proportions",
          (good.predicted_fraction>=-1e-10).all() and np.allclose(good.groupby(keys).predicted_fraction.sum(),1,atol=1e-8))
    errors=(good.assign(delta=(good.predicted_fraction-good.true_fraction).abs())
            .groupby(keys).delta.sum().rename("recomputed_TV")/2).reset_index()
    matched=mixtures[mixtures.evaluable].merge(errors,on=keys,validate="one_to_one")
    check("Primary evaluable errors independently recompute from fractions",
          len(matched)==int(mixtures.evaluable.sum()) and np.allclose(matched.total_variation,matched.recomputed_TV,atol=1e-12))
    check("Failures remain as maximum primary error",(mixtures.loc[~mixtures.evaluable,"total_variation"]==1).all())
    for _,r in summary.iterrows():
        group=mixtures[(mixtures.task==r.task)&(mixtures.method==r.method)]
        check(r.task+" "+r.method+" summary denominator and errors match attempts",
              len(group)==r.attempts and int(group.evaluable.sum())==r.evaluable
              and abs(group.total_variation.median()-r.median_TV)<1e-12
              and abs(group.total_variation.mean()-r.mean_TV)<1e-12)
    patient=pd.read_csv(data/"patient_projections.tsv",sep="\t")
    current=patient[(patient.task=="fine")&(patient.method=="current_NNLS")]
    figure=pd.read_csv(ROOT/"source_data/blood_model_update/patient_projections.tsv",sep="\t")
    paired=current.merge(figure,on=["sample","cell_type"],validate="one_to_one")
    check("All 204 current clinical NNLS values exactly match Figure 4C",
          len(paired)==204 and np.allclose(paired.fraction,paired.nnls_fraction,atol=1e-12))
    check("Patient projections retain normal-reference caveat",
          not patient.clinical_cell_fraction_accuracy_validated.any())
    check("Previously inspected outer folds disclosed",policy["outer_folds_previously_inspected"] and not policy["new_independent_validation"])
    fold=[]
    for (task,method,i),g in mixtures.groupby(["task","method","fold"]):
        base=mixtures[(mixtures.task==task)&(mixtures.method=="current_NNLS")&(mixtures.fold==i)]
        joined=g.merge(base,on=["coverage_sample","replicate"],suffixes=("_new","_base"),validate="one_to_one")
        fold.append(dict(task=task,method=method,fold=int(i),median_TV=float(g.total_variation.median()),
                         mean_TV=float(g.total_variation.mean()),
                         mean_paired_improvement=float((joined.total_variation_base-joined.total_variation_new).mean())))
    write_tsv(data/"fold_comparison.tsv",fold)
    write_json(out/"validation.json",dict(status="passed",completed_at=now(),checks=checks,
        script=stamp(__file__),completed=stamp(out/"completed.json"),fold_results=stamp(data/"fold_comparison.tsv"),
        numerical_and_provenance_checks=True,clinical_accuracy_validated=False))
    print(f"PASS: {len(checks)} NNLS numerical/provenance checks; current Figure 4 remains intact.")


if __name__=="__main__":main()
