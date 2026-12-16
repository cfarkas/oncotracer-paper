"""Internal single-layer diagnostic experiments. Run single_layer_variants.py before this script."""
from collections import Counter
from itertools import permutations, product
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

PAPER=Path(__file__).resolve().parents[2]
OUT=PAPER/"analyses/single_layer_diagnosis"
ABSTAIN="No call"
BLOOD_CLASSES=("ALL","AML","Control")
STRICT="sequence_panel"
FUSION_NAMES=("BCR::ABL1","ETV6::RUNX1","TCF3::PBX1","KMT2A::AFF1","PML::RARA",
              "RUNX1::RUNX1T1","CBFB::MYH11","DEK::NUP214","RBM15::MRTFA")
# Support is searched in either breakpoint orientation. Display preserves canonical
# fusion nomenclature (e.g. BCR::ABL1, not alphabetical order).
DISEASE_FUSIONS={tuple(sorted(pair.split("::"))) for pair in FUSION_NAMES}


def read(name):
    return pd.read_csv(PAPER/name,sep="\t")


def registry():
    inv=read("Fig2/source_data/library_inventory.tsv").set_index("library_id",verify_integrity=True)
    diag=inv.clinical_diagnosis.str.lower()
    groups=np.select([diag.str.contains("acute lymphoblastic leukemia"),diag.str.contains("acute myeloid leukemia"),
                      inv.analysis_role.eq("control")],BLOOD_CLASSES,default="")
    inv=inv.assign(group=groups)
    blood=inv[inv.collection.eq("ONT") & inv.group.ne("")].copy().sort_index()
    assert blood.biological_unit.is_unique and blood.group.value_counts().to_dict()=={"Control":7,"ALL":6,"AML":3}
    intake=json.loads((PAPER/"run_settings/ont_nov2026_pool/state/paper_complete.json").read_text())["samples"]
    blood["november"]=blood["sample"].isin(intake)
    assert blood.november.sum()==4
    return inv,blood


def native_copy():
    data=read("Fig1/source_data/ont_broad_regions.tsv").dropna(subset=["log2_ratio"]).copy()
    data["chrom"]=data.region.str.extract(r"^(\d+)[pq]?$")[0].astype(int)
    # The underlying screen normalises raw read counts against GC-/mappability-matched
    # bins on the other chromosomes of the SAME specimen. It never uses clinical role.
    grouped=data.groupby(["library_id","chrom"])[["observed_reads","expected_reads"]].sum()
    return np.log2(grouped.observed_reads/grouped.expected_reads).unstack().reindex(columns=range(1,23))


def native_arms():
    r=read("Fig1/source_data/ont_broad_regions.tsv").dropna(subset=["log2_ratio"])
    return r.pivot(index="library_id",columns="region",values="log2_ratio")


def measured_methylation(blood):
    # Equal weight per CpG in fixed 5-Mb windows. Count coverage only to decide if
    # the beta value is measurable; neither depth nor a missingness flag enters.
    root=PAPER/"Fig4/blood_menet/refined_20261121/cache/reads"
    fasta=json.loads((PAPER/"Fig2/inputs/config.json").read_text())["reference"]
    contigs=[line.split("\t")[0] for line in Path(fasta+".fai").read_text().splitlines()]
    lookup=np.array([int(c[3:])-1 if c in {f"chr{i}" for i in range(1,23)} else -1 for c in contigs])
    bins={}
    for r in blood.itertuples():
        with np.load(root/r.sample/"molecule_CpG_counts.npz",allow_pickle=False) as z:
            flags=z["flags"]
            confident=((flags>>2)&1).astype(bool)
            idx=z["cpg_idx"][confident];coords=z["cpg_coordinate"]
            count=np.bincount(idx,minlength=len(coords))
            mod=np.bincount(idx,weights=(flags[confident]>>3)&1,minlength=len(coords))
            chrom=lookup[(coords>>32).astype(np.int64)]
            valid=(chrom>=0)&(count>0)
            positions=(coords[valid]&np.uint64(0xffffffff)).astype(np.int64)
            win=chrom[valid]*64+positions//5_000_000
            n=np.bincount(win,minlength=22*64)
            sums=np.bincount(win,weights=mod[valid]/count[valid],minlength=22*64)
            bins[r.Index]=np.divide(sums,n,out=np.full(n.shape,np.nan),where=n>=10)
    return pd.DataFrame.from_dict(bins,orient="index")


def illumina_copy():
    windows=read("Fig1/source_data/genome_windows.tsv")
    with np.load(PAPER/"Fig1/source_data/genome_profiles.npz") as source:
        profiles=pd.DataFrame(source["log2"],index=source["library_id"])
    # Fixed 1 Mb windows from the library's own primary profile, rather than display rows
    # that can use the other platform of a matched specimen.
    return profiles.T.groupby(windows.chrom.to_numpy()).median().T


def eb50():
    cols=["panel","record_type","method","component","sample","consensus_fraction"]
    table=pd.read_csv(PAPER/"Fig4/Supplementary_Table_Figure_4.csv",usecols=cols,low_memory=False)
    t=table[(table.panel=="C") & (table.record_type=="composition_segment") & (table.method=="encoder_BRM_consensus")]
    x=t.pivot(index="sample",columns="component",values="consensus_fraction")
    assert x.shape==(16,17) and np.allclose(x.sum(axis=1),1,atol=1e-6)
    x.index="ONT:"+x.index
    return x


def sequence_panel(scan, relaxed=False):
    cfg=json.loads((PAPER/"Fig2/inputs/config.json").read_text())
    calls=read("analyses/single_layer_diagnosis/sequence_alternates.tsv")
    if not relaxed:
        calls=calls[calls.stringent.eq(1)]
    matrix=pd.DataFrame(np.nan,index=scan.index,columns=cfg["genes"])
    for key,rows in calls.groupby("library_id"):
        # An observed alternate can be a constitutional allele. An unobserved allele
        # at this depth supplies no evidence to label a person as a healthy control.
        distribution=Counter()
        for names in rows.genes:
            overlapping=names.split(";")
            for gene in overlapping:
                distribution[gene]+=1/len(overlapping)
        matrix.loc[key]=[distribution[g]/len(rows) for g in matrix.columns]
    return matrix


def variant_spectra(inv):
    # Unpaired, caller-filtered substitution compositions. No coverage, burdens, CNA,
    # imputation, accession or specimen metadata enter the model.
    order=["C>A","C>G","C>T","T>A","T>C","T>G"]
    comp=str.maketrans("ACGT","TGCA")
    rows={}
    for r in inv.itertuples():
        if r.collection not in ("FFPE","Illumina_fresh"):
            continue
        v=pd.read_csv(r.somatic_table,sep="\t",usecols=["chrom","ref","alt","somatic_filter","somatic_DP","somatic_AD"])
        v=v[v.chrom.isin({f"chr{i}" for i in range(1,23)}) & v.ref.isin(list("ACGT")) & v.alt.isin(list("ACGT"))
            & v.ref.ne(v.alt) & v.somatic_filter.eq("PASS") & pd.to_numeric(v.somatic_DP,errors="coerce").ge(10)]
        alleles=v.somatic_AD.str.extract(r"^\d+,(\d+)$")[0]
        v=v[pd.to_numeric(alleles,errors="coerce").ge(3)]
        counts=Counter()
        for ref,alt in v[["ref","alt"]].itertuples(index=False,name=None):
            if ref in "AG": ref,alt=ref.translate(comp),alt.translate(comp)
            counts[f"{ref}>{alt}"]+=1
        total=sum(counts.values())
        rows[r.Index]=[counts[k]/total if total else np.nan for k in order]
    return pd.DataFrame.from_dict(rows,orient="index",columns=order)


def direct_sequence_spectra(libraries):
    """Six autosomal substitution proportions from directly called genotypes on each platform."""
    import pysam

    autosomes = {f"chr{i}" for i in range(1, 23)}
    complement = str.maketrans("ACGT", "TGCA")
    bases = ("C>A", "C>G", "C>T", "T>A", "T>C", "T>G")
    policies = {"native_sbs6_strict": (10, 3), "native_sbs6": (3, 2)}
    rows = []
    features = {method: {} for method in policies}
    for library, sample in libraries.iterrows():
        counts = {method: Counter() for method in policies}
        with pysam.VariantFile(sample.germline_vcf) as source:
            if len(source.header.samples) != 1:
                raise ValueError(f"Expected one directly genotyped sample in {library}")
            sample_name = next(iter(source.header.samples))
            for record in source:
                if record.contig not in autosomes or "PASS" not in record.filter:
                    continue
                if len(record.ref) != 1 or not record.alts or len(record.alts) != 1:
                    continue
                ref, alt = record.ref, record.alts[0]
                if ref not in {"A","C","G","T"} or alt not in {"A","C","G","T"} or alt == ref:
                    continue
                genotype = record.samples[sample_name]
                depth, support, quality = genotype.get("DP"), genotype.get("AD"), genotype.get("GQ")
                if (quality or 0) < 20 or not depth or not support or len(support) != 2 or support[1] is None or 1 not in (genotype.get("GT") or ()):
                    continue
                if ref in "AG":
                    ref, alt = ref.translate(complement), alt.translate(complement)
                for method, (min_depth, min_alt) in policies.items():
                    if depth >= min_depth and support[1] >= min_alt:
                        counts[method][f"{ref}>{alt}"] += 1
        for name, counter in counts.items():
            total = sum(counter.values())
            # A small number of isolated observations cannot support a six-category profile.
            # Treat it as missing; sample depth, genotype burden, and reference calls are never predictors.
            features[name][library] = [counter[b] / total for b in bases] if total >= 20 else [np.nan] * 6
            rows.append(dict(library_id=library, platform=sample.collection, policy="strict" if name.endswith("_strict") else "low_depth", observed_snvs=total, meets_20_snvs=int(total>=20),
                             **{b:counter[b] for b in bases}))
    return ({k:pd.DataFrame.from_dict(v,orient="index",columns=bases) for k,v in features.items()},pd.DataFrame(rows))


def transformed(x_train,x_test):
    # Compare observed features present across the training examples and in this
    # specimen. No imputation of missing CNA as neutral or a SNV as wild type.
    use=np.isfinite(x_train).all(axis=0) & np.isfinite(x_test)
    if not use.any():
        return None
    train=x_train[:,use];test=x_test[use]
    mean=train.mean(axis=0);sd=train.std(axis=0)
    keep=sd>1e-10
    if not keep.any():
        return None
    return (train[:,keep]-mean[keep])/sd[keep],(test[keep]-mean[keep])/sd[keep]


def call(x_train,y_train,x_test,classes,estimator):
    observed=np.isfinite(x_train).any(axis=1)
    labels=y_train[observed]
    if set(labels)!=set(classes) or not np.isfinite(x_test).any():
        return ABSTAIN
    fit=transformed(x_train[observed],x_test)
    if fit is None:
        return ABSTAIN
    train,test=fit
    if estimator=="ridge_logistic":
        model=LogisticRegression(C=1.0,class_weight="balanced",solver="lbfgs",max_iter=1000)
        return str(model.fit(train,labels).predict(test[None,:])[0])
    distances=np.array([np.mean((train[labels==c].mean(axis=0)-test)**2) for c in classes])
    best=np.isclose(distances,distances.min(),rtol=1e-10,atol=1e-12)
    return str(classes[np.argmin(distances)]) if best.sum()==1 else ABSTAIN


def predict(x,clinical,method,cohort,estimator="centroid",holdout=None):
    x=x.reindex(clinical.index).to_numpy(dtype=float)
    y=clinical.group.to_numpy(); classes=np.unique(y)
    rows=[]
    tests=np.arange(len(y)) if holdout is None else np.flatnonzero(holdout)
    for i in tests:
        train=np.arange(len(y))!=i if holdout is None else ~np.asarray(holdout)
        guess=call(x[train],y[train],x[i],classes,estimator)
        rows.append(dict(cohort=cohort,method=method,estimator=estimator,library_id=clinical.index[i],
                         sample=clinical["sample"].iloc[i],truth=y[i],prediction=guess,training_n=int(train.sum())))
    return rows


def metrics(rows):
    result=[]
    for (cohort,method,estimator),g in rows.groupby(["cohort","method","estimator"],sort=False):
        called=g.prediction.ne(ABSTAIN);success=g.prediction.eq(g.truth)
        recalls={};f1=[]
        for k,d in g.groupby("truth"):
            tp=int((d.prediction==k).sum()); fp=int(((g.truth!=k)&(g.prediction==k)).sum())
            recalls[k]=tp/len(d);f1.append(2*tp/(len(d)+tp+fp))
        total=len(g);hits=int(success.sum()); n=int(called.sum())
        result.append(dict(cohort=cohort,method=method,estimator=estimator,total=total,called=n,correct=hits,
            accuracy_all_if_full=hits/total if n==total else np.nan,
            accuracy_among_calls=hits/n if n else np.nan,balanced_recall_all=np.mean(list(recalls.values())) if n else np.nan,
            macro_f1_all=np.mean(f1) if n else np.nan,
            by_class=";".join(f"{k}={int((v.prediction==k).sum())}/{len(v)}" for k,v in g.groupby("truth"))))
    return pd.DataFrame(result)


def conditional_permutation(clinical,feature):
    # Account for confounding by compartment and November intake. With this cohort
    # only the historical peripheral-blood stratum has exchangeable diagnosis labels.
    groups=[g.to_numpy() for g in clinical.reset_index(drop=True).groupby(["specimen_compartment","november"]).groups.values()]
    matrix=feature.reindex(clinical.index).to_numpy(dtype=float)
    y=clinical.group.to_numpy().copy();classes=np.unique(y);folds=[]
    for i in range(len(y)):
        use=np.arange(len(y))!=i;f=transformed(matrix[use],matrix[i])
        assert f is not None
        folds.append((use,*f))
    def score(labels):
        guesses=[]
        for use,train,test in folds:
            dist=np.array([np.mean((train[labels[use]==c].mean(axis=0)-test)**2) for c in classes])
            tied=np.isclose(dist,dist.min(),rtol=1e-10,atol=1e-12).sum()>1
            guesses.append(ABSTAIN if tied else classes[dist.argmin()])
        correct=np.array(guesses)==labels
        return np.mean([correct[labels==c].mean() for c in classes])
    observed=score(y); exceed=0;count=0
    options=[sorted(set(permutations(y[ix]))) for ix in groups]
    for perm in product(*options):
        shuffled=y.copy()
        for ix,vals in zip(groups,perm):shuffled[ix]=vals
        exceed+=score(shuffled)>=observed-1e-12;count+=1
    return dict(permutations=count,observed_balanced_recall=observed,p_one_sided=exceed/count)


def probability_experiment(clinical,features):
    # Endpoint is agreement with the three recorded groups on ONT, not diagnosis
    # across tumor entities on both platforms. Same held-out donor and prior per fold.
    classes=np.array(BLOOD_CLASSES); y=clinical.group.to_numpy()
    rows=[]
    for i,lib in enumerate(clinical.index):
        keep=np.arange(len(y))!=i
        prior=np.array([(y[keep]==c).mean() for c in classes])
        observed_class=np.flatnonzero(classes==y[i]).item()
        baseline=-np.log2(prior[observed_class])
        for name,feature in {"prior_only":None,**features}.items():
            prob=prior.copy() if feature is None else np.full(len(classes),np.nan)
            if feature is not None:
                x=feature.reindex(clinical.index).to_numpy(dtype=float)
                supported=keep & np.isfinite(x).any(axis=1)
                if set(y[supported])==set(classes) and np.isfinite(x[i]).any():
                    pair=transformed(x[supported],x[i])
                    if pair is not None:
                        train,test=pair
                        model=LogisticRegression(C=1.0,solver="lbfgs",max_iter=1000)
                        model.fit(train,y[supported])
                        fitted=dict(zip(model.classes_,model.predict_proba(test[None,:])[0]))
                        prob=np.array([fitted[c] for c in classes])
            loss=-np.log2(prob[observed_class]) if np.isfinite(prob[observed_class]) else np.nan
            rows.append(dict(library_id=lib,truth=y[i],method=name,p_ALL=prob[0],p_AML=prob[1],
                        p_control=prob[2],log_loss_bits=loss,prior_loss_bits=baseline,gain_bits=baseline-loss))
    honest=pd.DataFrame(rows)
    scores=honest.groupby("method",sort=False).agg(donors_scored=("log_loss_bits","count"),
              mean_loss_bits=("log_loss_bits","mean"),gain_bits_per_donor=("gain_bits","mean")).reset_index()
    return honest,scores


def frozen_clinical(clinical):
    registered=read("Fig1/source_data/figure_methylome_rows.tsv")
    mar=registered[(registered.model=="MARLIN") & registered.status.eq("completed")].set_index("library_id").loc[clinical.index]
    # Only the top classes actually present in this cohort are mapped. A normal-cell
    # reference is not a diagnosis of a healthy person in mixed blood.
    lineage={"HeH":"ALL","DUX4-r":"ALL","Ph/Ph-like":"ALL","KMT2A-r B-ALL":"ALL","HOX Grp 4":"AML","AMKL_mixed":"AML"}
    normal={"PB controls","BM controls","T-Cells","B-Cells"}
    assert set(mar.top_class)<=set(lineage)|normal
    rows=[]
    for r in mar.itertuples():
        mapped=lineage.get(r.top_class,"Normal reference")
        reason="below_threshold" if r.top_score<.8 else "normal_reference" if mapped=="Normal reference" else "leukemia_lineage"
        rows.append(dict(library_id=r.Index,sample=clinical.at[r.Index,"sample"],truth=clinical.at[r.Index,"group"],
                    published_model="MARLIN",top_class=r.top_class,score=r.top_score,interpretation=reason,
                    lineage_call=mapped if reason=="leukemia_lineage" else ABSTAIN))
    brain=registered[(registered.model=="Sturgeon") & registered.status.eq("completed")].copy()
    clinical_cns=read("Fig1/source_data/CNS_review_results.tsv").set_index("library_id")
    expected={"Pilocytic astrocytoma":{"Other glioma - LGG PA - PA"}}
    unresolved={"Spinal cord tumor, unspecified","NF2; schwannoma / ependymoma recorded",
                "Disseminated craniospinal leptomeningeal neoplasm","Intramedullary cervical tumor at C6","Pineal tumor",
                "CNS tumor, bulbomedullary region","CNS tumor, midbrain","Brain tumor, histology unspecified"}
    for r in brain.itertuples():
        name=clinical_cns.at[r.library_id,"clinical_annotation"]
        if name in unresolved:
            reason="no_unique_recorded_entity"
        elif name not in expected:
            raise ValueError(f"Review new registry annotation against the atlas before scoring: {name}")
        elif r.top_score<.8:
            reason="below_threshold"
        else:
            reason="recorded_entity_concordant" if r.top_class in expected[name] else "recorded_entity_discordant"
        rows.append(dict(library_id=r.library_id,sample=r.library_id.removeprefix("ONT:"),truth=name,published_model="Sturgeon",
                         top_class=r.top_class,score=r.top_score,interpretation=reason,lineage_call=r.top_class if r.top_score>=.8 else ABSTAIN))
    return pd.DataFrame(rows)


def save(df,name):
    tmp=OUT/(name+".tmp")
    df.to_csv(tmp,sep="\t",index=False,float_format="%.10g",na_rep="NA")
    tmp.replace(OUT/name)


def main():
    inv,blood=registry()
    scan=read("analyses/single_layer_diagnosis/sequence_coverage.tsv").set_index("library_id")
    chrom=native_copy(); methyl=eb50();seq=sequence_panel(scan);relaxed=sequence_panel(scan,True)
    illumina=illumina_copy(); spectra=variant_spectra(inv)
    pairs=pd.read_table(PAPER/"Fig2/source_data/cross_platform_concordance.tsv")[["sample","illumina_library","ont_library"]].drop_duplicates().sort_values("sample")
    assert len(pairs)==7
    direct_sbs, spectrum_counts = direct_sequence_spectra(pd.concat([blood, inv.loc[pairs.illumina_library]]))
    save(spectrum_counts,"direct_substitution_counts.tsv")
    feats=dict(cnv_chromosomes=chrom,sequence_panel=seq,methyl_eb50=methyl,native_sbs6=direct_sbs["native_sbs6"])
    assert chrom.loc[blood.index].notna().sum(axis=1).min()>=15
    assert methyl.loc[blood.index].notna().all().all()
    rows=[]
    for method,feat in feats.items():
        rows+=predict(feat,blood,method,"blood_3class")
        rows+=predict(feat,blood,method,"november_holdout",holdout=blood.november)
        tumors=blood[blood.group!="Control"]
        rows+=predict(feat,tumors,method,"leukemias_only")
        pb=blood[blood.specimen_compartment.eq("Peripheral blood") & ~blood.group.eq("AML")]
        rows+=predict(feat,pb,method,"peripheral_all_controls")
        if method!=STRICT: rows+=predict(feat,blood,method,"blood_3class","ridge_logistic")
    for method,feat in (("cnv_arms",native_arms()),("native_sbs6_strict",direct_sbs["native_sbs6_strict"]),("methyl_measured_5mb",measured_methylation(blood))):
        rows+=predict(feat,blood,method,"blood_3class")
        rows+=predict(feat,blood,method,"november_holdout",holdout=blood.november)
    rows+=predict(relaxed,blood,"sequence_panel_relaxed","blood_3class")
    # Two technologies in the exact same seven specimens; the held-out specimen is
    # absent from each technology-specific fit. No cross-platform feature pooling.
    for method,feat in {**feats,"illumina_cnv":illumina,"illumina_sequence_panel":seq,"illumina_sbs6":spectra,"illumina_observed_sbs6":direct_sbs["native_sbs6"]}.items():
        arm="illumina_library" if method.startswith("illumina") else "ont_library"
        shared=inv.loc[pairs[arm]].copy()
        shared["sample"]=pairs["sample"].to_numpy()
        assert shared.group.value_counts().to_dict()=={"ALL":5,"Control":2}
        rows+=predict(feat,shared,method,"paired_all_controls")
    # Archival FFPE blocks have an independent pathology label but no patient registry
    # establishing independence between blocks. Report block-level estimates only.
    archive=inv[inv.collection.eq("FFPE") & inv.pathology_family.isin(("Hodgkin lymphoma","Large B-cell lymphoma"))].copy()
    archive["group"]=archive.pathology_family.map({"Hodgkin lymphoma":"Hodgkin","Large B-cell lymphoma":"Large B"})
    assert archive.group.value_counts().to_dict()=={"Large B":13,"Hodgkin":4}
    for method,feat in (("illumina_cnv",illumina),("illumina_sbs6",spectra)):
        rows+=predict(feat,archive,method,"ffpe_lymphoma_blocks")
    predictions=pd.DataFrame(rows)
    save(predictions,"predictions.tsv")
    probs,scores=probability_experiment(blood,feats)
    save(probs,"probabilities.tsv");save(scores,"probabilistic_scores.tsv")
    summary=metrics(predictions);save(summary,"metrics.tsv")
    frozen=frozen_clinical(blood);save(frozen,"published_model_calls.tsv")
    source=read("Fig2/source_data/sample_variant_audit.tsv").set_index("library_id").loc[blood.index]
    fusion=pd.read_csv(PAPER/"Supp1/results/latest/sample_fusion_candidates.csv",usecols=["library_id","gene_a","gene_b","gene_pair","unique_templates","split_templates","strong_candidate"],low_memory=False)
    fusion=fusion[fusion.library_id.isin(blood.index)].copy()
    named=fusion[[tuple(sorted(pair)) in DISEASE_FUSIONS for pair in fusion[["gene_a","gene_b"]].itertuples(index=False,name=None)]]
    strong=fusion[fusion.strong_candidate.astype(str).str.lower().isin(["1","true"])]
    if not named.empty:
        save(named[["library_id","gene_pair","unique_templates","split_templates","strong_candidate"]],"canonical_fusion_matches.tsv")
    confirmed={m:conditional_permutation(blood,f) for m,f in feats.items() if m!=STRICT and f.reindex(blood.index).notna().any(axis=1).all()}
    score=summary.query("cohort=='blood_3class' and estimator=='centroid'").set_index("method")
    for m,r in confirmed.items():assert np.isclose(r["observed_balanced_recall"],score.at[m,"balanced_recall_all"])
    receipt=dict(classes=BLOOD_CLASSES,independent_blood_units=len(blood),unknown_excluded=[],
        design="Fixed standardized nearest class centroid for all three single-layer experiments. One entire biological unit is withheld. Training folds determine means, SDs and usable features; accessions, compartment, depth and run identifiers are excluded as predictor features. No hyperparameter search. Additional fixed balanced logistic regression for CNV and methylation. Sequence-only abstains without alternate evidence; absence of reads is never a negative test.",
        methylation_inputs="17 frozen EB50 fractions computed only from methylation and an external cell atlas. The clinical diagnoses of these 16 donors were never used to fit EB50; historical coverage patterns were previously used without clinical labels. Only the downstream diagnostic fits use the labels of the other donors.",
        copy_inputs="Autosome-level ratios from label-free within-library Nanopore regional counts. Illumina secondary fits use its own 1-Mb primary profile by chromosome.",
        sequence_inputs="29 prespecified Figure 2 genes; equal independent-template review in cases and controls. Heterogeneous, unpaired source calls are not a truth standard. Illumina whole-genome substitution spectra (six fractions) are secondary experimental features, not a mutational signature or a driver assay. Nanopore also has a uniform non-imputed Clair3 call set for all 16 donors. Compare six substitution proportions from only biallelic autosomal PASS variants with GQ>=20 and >=20 admissible SNVs: DP>=3, ALT>=2, and a stringent DP>=10, ALT>=3 sensitivity analysis. These can include constitutional variants and assay effects. The same direct-genotype filters were applied to the matched Illumina libraries as a separate paired sensitivity analysis. The number of variants itself is excluded as a predictor.",
        strong_fusion_events=len(strong),canonical_fusion_pairs_any_support=len(named),canonical_fusion_pairs=list(FUSION_NAMES),
        probability_model="Independent unweighted L2 logistic classifier, C=1, same 16 leave-one-donor-out folds. Empirical class frequencies in each training fold supply the intercept-only baseline. Loss in base 2, compared on the same held-out donor. Probabilities lack external calibration.",
        original_ont_somatic_caller_completed=int(source.somatic_status.eq("complete").sum()),source_read_supported_coding_snv=int(source.read_supported_coding_snvs.sum()),
        targeted_bases=int(scan.target_bp.iloc[0]),ont_callable_bp10=int(scan.loc[blood.index,"coding_bp_dp10"].sum()),
        ont_relaxed_alternate_observations=int(scan.loc[blood.index,"alternates_dp3_alt2_two_strands"].sum()),permutation=confirmed,
        limits="Only three AML donors; all controls peripheral blood. Conditional permutations preserve compartment and November intake. The temporal subset has one ALL, three controls and no AML. CNS verification uses the precise recorded diagnosis when available; linked samples are not independent. Case-level independence of the FFPE blocks is not established.")
    t=OUT/"design.json.tmp";t.write_text(json.dumps(receipt,indent=2)+"\n");t.replace(OUT/"design.json")
    print(summary.query("cohort in ['blood_3class','november_holdout','paired_all_controls','ffpe_lymphoma_blocks']")[["cohort","method","estimator","correct","called","total","balanced_recall_all","by_class"]].to_string(index=False))


if __name__=="__main__":
    main()

