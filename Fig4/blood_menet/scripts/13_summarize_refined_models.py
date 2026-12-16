#!/usr/bin/env python3
"""Summarize prespecified improvement gates without automatically replacing Figure 4."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from refined_common import *

def gate(summary,baseline_summary,policy):
 p=policy["validation"]
 relative=(baseline_summary["median_TV"]-summary["median_TV"])/max(baseline_summary["median_TV"],1e-12)
 return dict(relative_median_improvement=float(relative),
  passes=bool(summary["median_TV"]<=p["median_TV_target"] and
   summary["p90_TV"]<=p["p90_TV_target"] and relative>=p["relative_improvement_over_matched_NNLS"]))

def report():
 policy=json.loads((BASE/"inputs/policy.json").read_text())
 rows=pd.read_csv(BASE/"source_data/method_comparison.tsv",sep="\t")
 cases=pd.read_csv(BASE/"source_data/heldout_mixtures.tsv",sep="\t")
 external=pd.read_csv(BASE/"source_data/external_sorted_test.tsv",sep="\t")
 support=pd.read_csv(BASE/"source_data/class_support.tsv",sep="\t")
 coverage=pd.read_csv(BASE/"source_data/marker_coverage_expansion.tsv",sep="\t")
 admitted=pd.read_csv(BASE/"source_data/reference_admission.tsv",sep="\t")
 decisions=[];paired=[]
 for task in ["broad","fine"]:
  table=rows[rows.task==task].set_index("method")
  for method in ["value_only","coverage_flat","coverage_hierarchy"]:
   if method not in table.index:continue
   result=gate(table.loc[method],table.loc["NNLS_matched_"+method],policy)
   passed=support[(support.task==task)&(support.method==method)&(support.supported==True)].cell_type.tolist()
   decisions.append(dict(task=task,method=method,**result,supported_cell_types=passed))
   a=cases[(cases.task==task)&(cases.method==method)]
   b=cases[(cases.task==task)&(cases.method=="NNLS_matched_"+method)]
   m=a.merge(b,on=["task","fold","coverage_sample","replicate"],suffixes=("_model","_baseline"),validate="one_to_one")
   # Aggregate repeated synthetic mixtures within each fold/coverage stratum.
   difference=m.total_variation_baseline-m.total_variation_model
   for (fold,sample),ii in m.groupby(["fold","coverage_sample"]).groups.items():
    paired.append(dict(task=task,method=method,fold=int(fold),coverage_sample=sample,
     mean_TV_improvement=float(difference.loc[ii].mean()),attempts=len(ii),
     interpretation="descriptive paired simulated errors; repeated mixtures are not independent donors"))
 write_tsv(BASE/"source_data/paired_model_improvement.tsv",paired)
 write_tsv(BASE/"source_data/publication_gates.tsv",[{**d,"supported_cell_types":";".join(d["supported_cell_types"])} for d in decisions])
 ex=[]
 for (task,method),g in external.groupby(["task","method"]):
  ex.append(dict(task=task,method=method,profiles=len(g),median_TV=float(g.total_variation.median()),
   top_label_accuracy=float((g.predicted_class==g.truth).mean()),independent_studies=g.study.nunique(),
   interpretation="untouched sorted-cell array study; one seed-ensemble result per profile, not clinical ONT truth"))
 write_tsv(BASE/"source_data/external_sorted_summary.tsv",ex)
 molecule=pd.read_csv(BASE/"source_data/celfie_ish_heldout_patterns.tsv",sep="\t") if (BASE/"source_data/celfie_ish_heldout_patterns.tsv").exists() else pd.DataFrame()
 celfie_summary=[]
 if len(molecule):
  for (method,min_cpg),g in molecule.groupby(["method","minimum_CpGs"]):
   celfie_summary.append(dict(method=method,minimum_CpGs=int(min_cpg),samples=len(g),
    median_improvement_nats_per_CpG=float(g.improvement_over_matched_NNLS_per_CpG.median()),
    samples_positive_interval=int((g.improvement_bootstrap_lower>0).sum()),
    converged_full_fits=int(g.full_fit_converged.sum()),
    interpretation="held-out native read prediction, not proven composition accuracy"))
  write_tsv(BASE/"source_data/celfie_ish_summary.tsv",celfie_summary)
 lines=[
  "Sparse blood/marrow refinement assessment",
  "",
  "Scope: curated independent references, expanded lineage-specific markers, coverage/missingness inputs, hierarchical composition, native within-read CelFiE-ISH.",
  "Models are custom MEnet-inspired regressors trained from scratch. No transfer learning, voting or patient-diagnosis supervision.",
  "",
  "REFERENCE ADMISSION",
  admitted.to_string(index=False),
  "",
  "OBSERVED REGION / CpG EXPANSION",
  coverage.to_string(index=False),
  "This is wider use of existing accepted native calls, not recovery of new methylation calls.",
  "A consistent whole-CpG containment rule excludes legacy edge-straddling CpGs. Interior methylated/total counts match exactly; exclusions are tabulated.",
  "",
  "DONOR/STUDY HELD-OUT COMPARISON",
  rows.to_string(index=False),
  "TV is total variation (0 to 1); missing training classes and inadequate evidence incur an error of 1 in the primary comparison.",
  "Each NNLS_matched comparator uses exactly the network's training references and selected features.",
  "Original-vs-expanded NNLS ablations retain the same published feature universe where specified.",
  "",
  "PRESPECIFIED GATES",
  json.dumps(decisions,indent=2),
  "",
  "UNTOUCHED SORTED-CELL STUDY",
  pd.DataFrame(ex).to_string(index=False),
  "The external array study assesses cross-study generalization; it does not establish ONT clinical composition accuracy.",
  "",
  "NATIVE WITHIN-READ ASSESSMENT",
  pd.DataFrame(celfie_summary).to_string(index=False) if celfie_summary else "No sample had enough matched molecules.",
  "All methods use the same observed per-CpG atlas intersection. Whole reads are kept intact across training/test.",
  "Whole-body reference categories remain available; blood fractions are not forcibly renormalized.",
  "",
  "LEUKEMIA AND SINGLE-CELL LIMITS",
  "GSE63409 AML stem/blast profiles are a separate challenge, excluded from normal-reference training. Their outputs are reference affinities, not blast fractions.",
  "GSE106957 contains cord-blood HSCs and is excluded from adult marrow training. It has not been counted as an independent adult validation dataset.",
  "The earlier one-donor Amethyst single-cell check remains available in expanded_20261121; its methylation-derived labels are not independent truth.",
  "",
  "FIGURE STATUS",
  "Figure 4 has not been automatically replaced. Passing a simulated-data gate supports further assessment, not a clinical cell-count claim."
 ]
 (BASE/"assessment_summary.txt").write_text("\n".join(lines)+"\n")
 write_json(BASE/"publication_decision.json",dict(status="complete",completed_at=now(),decisions=decisions,
  figure4_changed=False,clinical_validation_available=False,source_report=stamp(BASE/"assessment_summary.txt")))
 make_plot(rows,coverage,external,molecule)
 print("\n".join(lines),flush=True)

def make_plot(rows,coverage,external,molecule):
 import matplotlib
 matplotlib.use("Agg")
 import matplotlib.pyplot as plt
 plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.titleweight":"bold","axes.labelcolor":"black",
  "text.color":"black","xtick.color":"black","ytick.color":"black","pdf.fonttype":42})
 fig,axes=plt.subplots(2,2,figsize=(13,9),layout="constrained")
 ax=axes[0,0];x=np.arange(len(coverage));w=.38
 ax.bar(x-w/2,coverage.original_CpGs/1000,w,label="Published MEnet regions",color="#718096")
 ax.bar(x+w/2,coverage.observed_CpGs/1000,w,label="Expanded candidate regions",color="#167EAB")
 ax.set_xticks(x,coverage["sample"],rotation=60,ha="right");ax.set_ylabel("Observed CpGs (thousands)")
 ax.set_title("A  Wider use of existing native calls",loc="left",fontsize=14);ax.legend(fontsize=9)
 ax=axes[0,1];fine=rows[rows.task=="fine"].copy()
 names=["value_only","coverage_flat","coverage_hierarchy"];colors=["#D67832","#247EA4","#734C9E"]
 for i,(name,color) in enumerate(zip(names,colors)):
  row=fine[fine.method==name].iloc[0];baseline=fine[fine.method=="NNLS_matched_"+name].iloc[0]
  ax.plot([i,i],[baseline.median_TV*100,row.median_TV*100],color="#777777",lw=2)
  ax.scatter(i,baseline.median_TV*100,s=65,color="#A6A6A6",marker="s",label="Matched NNLS" if i==0 else None)
  ax.scatter(i,row.median_TV*100,s=90,color=color)
 ax.set_xticks(range(3),["Methylation only","Coverage aware","Hierarchical"])
 ax.set_ylabel("Median held-out mixture error (pp)");ax.set_ylim(0,100);ax.legend(fontsize=9)
 ax.set_title("B  Fine-type model comparison",loc="left",fontsize=14)
 ax=axes[1,0]
 for i,(name,color) in enumerate(zip(names,colors)):
  vals=external[(external.task=="fine")&(external.method==name)].total_variation.to_numpy()*100
  jitter=np.random.default_rng(12).uniform(-.15,.15,len(vals))
  ax.scatter(i+jitter,vals,s=40,alpha=.65,color=color)
  ax.plot([i-.22,i+.22],[np.median(vals)]*2,lw=3,color="black")
 ax.set_xticks(range(3),["Methylation only","Coverage aware","Hierarchical"])
 ax.set_ylabel("Sorted-cell allocation error (pp)");ax.set_ylim(0,100)
 ax.set_title("C  Untouched external study",loc="left",fontsize=14)
 ax=axes[1,1]
 if len(molecule):
  for i,name in enumerate(["CelFiE_ISH_native","CelFiE_ISH_whole_molecule"]):
   g=molecule[(molecule.method==name)&(molecule.minimum_CpGs==2)]
   vals=g.improvement_over_matched_NNLS_per_CpG.to_numpy()
   ax.scatter(i+np.random.default_rng(13).uniform(-.12,.12,len(vals)),vals,s=65,color=["#247EA4","#734C9E"][i])
   if len(vals):ax.plot([i-.2,i+.2],[np.median(vals)]*2,color="black",lw=3)
  ax.set_xticks([0,1],["Published read-window","Whole-molecule extension"])
 else:ax.text(.5,.5,"Insufficient matched molecules",ha="center",transform=ax.transAxes)
 ax.axhline(0,color="#777777",ls="--");ax.set_ylabel("Held-out prediction gain (nats / CpG)")
 ax.set_title("D  CelFiE-ISH read-pattern evidence",loc="left",fontsize=14)
 for ax in axes.flat:
  ax.spines[["top","right"]].set_visible(False)
 out=BASE/"figures";out.mkdir(exist_ok=True)
 fig.savefig(out/"Refined_blood_assessment.pdf");fig.savefig(out/"Refined_blood_assessment.png",dpi=180);plt.close(fig)

if __name__=="__main__":report()
