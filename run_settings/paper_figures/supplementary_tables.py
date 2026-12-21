"""Build one panel-indexed data table per main or supplementary figure."""
import argparse
import fcntl
import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

PAPER=Path(__file__).resolve().parents[2]
OUTPUT=PAPER/"Supplementary_Tables"


def read(relative,fields=None,sep="\t"):
    frame=pd.read_csv(PAPER/relative,sep=sep,encoding="utf-8-sig",keep_default_na=False,low_memory=False)
    if fields:
        return frame.loc[:,fields.split()].copy()
    return frame


def verify_donor_tests(tests,fractions,group_column):
    """Recalculate the numbered test table from the published individual fractions."""
    members=fractions[fractions.panel.eq("C") & fractions[group_column].ne("")].copy()
    members["percent"]=pd.to_numeric(members.percent,errors="raise")
    references=tests.set_index("cell_type",verify_integrity=True)
    for cell,values in members.groupby("component"):
        controls=values.loc[values[group_column].eq("control"),"percent"]
        cases=values.loc[values[group_column].ne("control"),"percent"]
        row=references.loc[cell]
        test=ttest_ind(cases,controls,equal_var=True)
        if (row.control_n!=len(controls) or row.case_n!=len(cases)
                or not np.allclose([row.control_mean_pct,row.case_mean_pct,row.difference_pp,row.raw_p_value],
                                   [controls.mean(),cases.mean(),cases.mean()-controls.mean(),test.pvalue],
                                   rtol=1e-8,atol=1e-9)):
            raise ValueError("Published fractions disagree with the test for "+cell)
    if set(members.component)!=set(tests.cell_type):
        raise ValueError("Donor fractions and tests cover different cell types")


def ranked_cpg_effects(plotted_types):
    """Place the five highest-ranked gene-overlapping sites per plotted contrast first."""
    sources=[
        ("G","all_vs_controls_cpg_influence","ALL, all specimen compartments versus blood controls","all_donors",plotted_types),
        ("","peripheral_blood_cpg_influence","Peripheral-blood leukemia versus controls","leukemia_donors",["Monocyte"]),
    ]
    contrasts=[]
    for panel,filename,comparison,donor_column,types in sources:
        sites=read("Fig4/source_data/"+filename+".tsv").rename(columns={donor_column:"case_donors"})
        if "cell_type" not in sites:
            sites.insert(0,"cell_type","Monocyte")
        if set(types)!=set(sites.cell_type) or sites.duplicated(["cell_type","chrom","position_hg38_1based"]).any():
            raise ValueError("CpG sites do not match the contrasts in panel "+panel)
        sites.insert(0,"comparison",comparison)
        sites.insert(0,"figure_panel",panel)
        for cell in types:
            group=sites.loc[sites.cell_type.eq(cell)].sort_values("absolute_influence_pp",ascending=False,kind="stable").copy()
            genic=group.genes.ne("")
            group.insert(3,"site_rank",range(1,len(group)+1))
            group.insert(4,"gene_overlap_rank",genic.cumsum().astype("Int64").where(genic))
            contrasts.append(group)
    ranked=pd.concat(contrasts,ignore_index=True)
    highlighted=ranked.figure_panel.eq("G") & ranked.gene_overlap_rank.le(5).fillna(False)
    return pd.concat([ranked[highlighted],ranked[~highlighted]],ignore_index=True)


def core_data():
    """Assemble the checks that link the plotted cohorts, variants and cell fractions."""
    cohort=read("Fig1/source_data/cna_summary.tsv",
                "library_id collection sample specimen_id analysis_role specimen_compartment clinical_diagnosis assessment accepted_events altered_mb genome_fraction_altered").rename(
                    columns={"assessment":"primary_copy_number_assessment","accepted_events":"primary_accepted_events","altered_mb":"primary_altered_mb","genome_fraction_altered":"primary_genome_fraction_altered"})
    selected=read("Fig1/source_data/selected_coverage.tsv","selected_library_id sequencing_technology mean_depth_x")
    illumina=selected[selected.sequencing_technology.eq("Illumina")].rename(columns={"selected_library_id":"library_id"})
    rendering=json.loads((PAPER/"Fig4/provenance/rendering.json").read_text())
    depth_source=rendering["depth_source"]["path"]
    native=read(depth_source,"library_id mean_depth_x").assign(sequencing_technology="Oxford Nanopore")
    coverage=pd.concat([illumina,native],ignore_index=True)
    if set(coverage.library_id)!=set(cohort.library_id): raise ValueError("Missing library depth")
    t1=cohort.merge(coverage,on="library_id",validate="one_to_one")
    f1row=read("Fig1/source_data/figure_display_rows.tsv","selected_library_id display_panel final_cna_assessment cna_call_count")
    t1=t1.merge(f1row.rename(columns={"selected_library_id":"library_id","display_panel":"selected_display_panel","cna_call_count":"displayed_cna_calls"}),
                on="library_id",how="left",validate="one_to_one")
    calls=read("Fig1/source_data/ont_methylome_calls.tsv","library_id MARLIN_status MARLIN_top_class MARLIN_top_score MARLIN_covered_probes Sturgeon_status Sturgeon_top_class Sturgeon_top_score Sturgeon_covered_probes")
    # Figure 1C displays the updated CpG recall where available. Preserve
    # the primary pipeline calls alongside it to make changes traceable.
    displayed=read("Fig1/source_data/figure_methylome_rows.tsv")
    calls=calls.set_index("library_id",verify_integrity=True)
    for model in ["MARLIN","Sturgeon"]:
        z=displayed[displayed.model.eq(model)].set_index("library_id",verify_integrity=True)
        z=z[z.recall_applied.astype(str).str.lower().eq("true") & z.top_score.ne("")]
        assert z.index.isin(calls.index).all()
        calls[model+"_recall_applied"]=calls.index.isin(z.index)
        for k in ["status","covered_probes","top_class","top_score"]:
            col=model+"_"+k
            calls["original_"+col]=calls[col]
            calls[col]=calls[col].astype(object)
            calls.loc[z.index,col]=z[k]
    calls=calls.reset_index()
    t1=t1.merge(calls,on="library_id",how="left",validate="one_to_one")
    cna_map=read("Fig1/source_data/ffpe_cna_map.tsv","library_id tSNE1 tSNE2").rename(
        columns={"tSNE1":"copy_number_tsne_1","tSNE2":"copy_number_tsne_2"})
    t1=t1.merge(cna_map,on="library_id",how="left",validate="one_to_one")
    # Retain one row per library, including samples without an evaluable comparison.
    rel = read("Fig1/source_data/relative_cna_decisions.tsv")
    sens = read("Fig1/source_data/relative_cna_sensitivity.tsv")
    paired = read("Fig1/source_data/relative_cna_paired.tsv")
    # The paired output rounds the ratio, so join on identifiers and verify the values separately.
    rel = rel.merge(sens,validate="1:1").merge(
        paired.rename(columns={"log2_relative":"checked_ratio"}),how="left",
        on=["sample","scale","region","decision"],validate="1:1")
    linked = rel.source_library_id.notna()
    assert linked.sum() == len(paired) and np.allclose(
        pd.to_numeric(rel.loc[linked,"log2_relative"],errors="coerce"),
        pd.to_numeric(rel.loc[linked,"checked_ratio"],errors="coerce"),equal_nan=True)
    rel["library_id"] = "ONT:" + rel["sample"]
    rel["stable"] = ((rel.decision == "gain") & (rel.panels_gain == 7)) | ((rel.decision == "loss") & (rel.panels_loss == 7))
    keep = rel[rel.decision.isin(["gain","loss"])]
    for scale, v in keep.groupby("scale"):
        block = v.groupby("library_id").agg(retained=("region","size"), stable=("stable","sum"),
                                             paired_concordant=("same_direction_015",lambda t: pd.to_numeric(t,errors="coerce").sum(min_count=1) if t.notna().any() else np.nan))
        t1 = t1.merge(block.add_prefix(scale+"_"), on="library_id", how="left", validate="1:1")
        for c in ["retained","stable"]:
            ok = t1.library_id.isin(rel.loc[rel.decision.ne("insufficient") & rel.scale.eq(scale),"library_id"])
            t1.loc[ok,scale+"_"+c] = t1.loc[ok,scale+"_"+c].fillna(0)
    assert t1[["arm_retained","arm_stable","arm_paired_concordant","window_retained","window_stable","window_paired_concordant"]].sum().tolist()==[105,100,40,414,405,127]
    yield 1, [("A–C", "libraries", t1)]
    audit=read("Fig2/source_data/sample_variant_audit.tsv")
    events=read("Fig2/source_data/gene_alteration_matrix.tsv","library_id gene cna_state cna_assessment")
    event_rows=events[events.cna_state.ne("")].copy()
    event_rows["gene_event"]=event_rows.gene+" ("+event_rows.cna_state+")"
    audit=audit.merge(event_rows.groupby("library_id",sort=False).gene_event.agg(", ".join).rename("gene_overlapping_copy_number_changes"),
                      on="library_id",how="left",validate="one_to_one")
    candidates=read("Fig2/source_data/coding_candidates.tsv",
                    "library_id chrom pos ref alt genes caller caller_filter caller_dp caller_alt read_dp read_ref read_alt alt_forward alt_reverse read_supported somatic_origin")
    if candidates.duplicated(["library_id","chrom","pos","ref","alt"]).any():
        raise ValueError("Duplicate library–allele in coding candidates")
    totals=candidates.groupby("library_id").read_supported.sum().reindex(audit.library_id,fill_value=0)
    if list(totals)!=list(audit.read_supported_coding_snvs):
        raise ValueError("Read-supported candidate totals disagree with the library audit")
    t2=audit.merge(candidates,on="library_id",how="left",validate="one_to_many")
    yield 2, [("A, C–D","coding_variants",t2), ("B","genotype_concordance",read("Fig2/source_data/cross_platform_concordance.tsv"))]
    hist=read("Fig3/source_data/cases.tsv","sample case_code diagnosis specimen_organ n_sections sequenced_block_match patient_independence")
    t4=read("Fig3/source_data/vus_counts.tsv").merge(hist,on="sample",validate="one_to_one")
    # Use the original, fully adjusted test results. Never recompute q on the plotted subset.
    clinical = "analyses/clinical_associations/results/"
    tests = pd.read_csv(PAPER/(clinical+"tests.csv.gz"),low_memory=False)
    histology = tests[(tests.family == "H&E") & tests.p_r.notna()].copy()
    assert len(histology)==78
    cases = t4.merge(read(clinical+"lymphoma.tsv"),on="sample",suffixes=("","_check"),validate="1:1")
    for name in [c for c in cases if c.endswith("_check")]:
        assert cases[name].equals(cases[name[:-6]])
        cases = cases.drop(columns=name)
    yield 3, [
        ("A–B, E","lymphoma_cases",cases),
        ("C","consequences",read("Fig3/source_data/vus_cancer_effect_summary.tsv")),
        ("D","reviewed_variants",read("Fig3/source_data/vus_targeted_review.tsv",
         "sample case_code variant_id genes clinvar_preferred_protein population_AF_max evidence_status bam_template_depth bam_ref_templates bam_alt_templates bam_alt_fraction")),
        ("E","histology_tests",histology["exposure feature n_low n_high r p_r q_r partial_r partial_p adjustment".split()])]
    # Summaries keep the denominators for all families while retaining the associations shown.
    blast = tests.exposure.str.endswith("_blasts",na=False)
    regional_hits = (tests.family.eq("Site stratified") | (tests.family.eq("Site external") & blast)) & (tests.q < .05)
    selected = regional_hits | tests.panel.fillna("").str.startswith("6_")
    regional = tests.loc[selected, "family exposure feature split n_low n_high mean_low mean_high difference ci_low ci_high p q r p_r q_r q_all q_r_all".split()]
    # Keep the family and exposure denominators, without duplicating the full clinical screen.
    del tests
    master=read("Fig4/Supplementary_Table_Figure_4.csv",sep=",")
    mapped=read("Fig4/source_data/figure4_methylation_landscape.tsv",
                "sample domain specimen source_specimen_compartment clinical_group display_group x y observed_regions mean_observed_beta")
    status=master[master.panel.eq("A")&master.record_type.isin(["embedding_point","unavailable_estimate"])][["sample","domain","specimen","source_specimen_compartment","clinical_diagnosis","mean_ONT_depth_x","display_status","interpretation"]]
    t6=status.merge(mapped.drop(columns=["domain","specimen","source_specimen_compartment"]),on="sample",how="left",validate="one_to_one").rename(columns={"x":"tsne_1","y":"tsne_2"})
    cols="panel record_type sample domain specimen sample_index component method reference fraction percent denominator display_status lower90 upper90 observed_CpGs_min reference_subtype_id reference_fit_min reference_fit_max".split()
    comp=master[master.panel.isin(list("BCDEF")) & master.record_type.isin(["composition_segment","comparison_point","unavailable_estimate","cns_subtype_projection"])][cols]
    comp=comp.copy()
    selected=comp.panel.eq("C") & comp.record_type.eq("composition_segment")
    for source,field in [("peripheral_blood_donor_fractions","peripheral_leukemia_group"),
                         ("all_vs_controls_donor_fractions","all_donor_group")]:
        observed=read("Fig4/source_data/"+source+".tsv").rename(columns={"cell_type":"component"})
        values=comp.loc[selected,["sample","component","percent"]].merge(
            observed[["sample","component","percent","group"]],on=["sample","component"],how="right",
            suffixes=("_displayed","_donor"),validate="one_to_one")
        displayed=pd.to_numeric(values.percent_displayed,errors="coerce")
        if displayed.isna().any() or (displayed-values.percent_donor).abs().max()>1e-6:
            raise ValueError("A plotted donor fraction differs from its statistical input")
        groups=observed[["sample","group"]].drop_duplicates().set_index("sample")["group"]
        comp[field]=""
        comp.loc[selected,field]=comp.loc[selected,"sample"].map(groups).fillna("")
    peripheral=read("Fig4/source_data/all_vs_controls_donor_fractions.tsv","sample specimen_compartment")
    samples=set(peripheral.loc[peripheral.specimen_compartment.eq("Peripheral blood"),"sample"])
    comp["peripheral_all_group"]=comp.all_donor_group.where(selected & comp["sample"].isin(samples),"")
    plotted_types=rendering["all_comparison_targets"]
    positions={cell:i for i,cell in enumerate(plotted_types,1)}
    tests=[]
    sources=[
        ("all_vs_controls_cell_type_tests","ALL, all specimen compartments versus blood controls","all","all_donor_group"),
        ("all_vs_controls_peripheral_blood_sensitivity","Peripheral-blood ALL versus blood controls","all","peripheral_all_group"),
        ("peripheral_blood_cell_type_tests","Peripheral-blood leukemia versus controls","leukemia","peripheral_leukemia_group"),
    ]
    for filename,comparison,group,field in sources:
        frame=read("Fig4/source_data/"+filename+".tsv")
        frame=frame.rename(columns={group+"_n":"case_n",group+"_mean_pct":"case_mean_pct",group+"_sd_pct":"case_sd_pct"})
        verify_donor_tests(frame,comp,field)
        order=frame.cell_type.map(positions if field=="all_donor_group" else {}).astype("Int64")
        frame.insert(0,"comparison",comparison)
        frame.insert(0,"plot_order",order)
        frame.insert(0,"figure_panel",np.where(order.notna(),"G",""))
        tests.append(frame.sort_values(["plot_order","raw_p_value","cell_type"],kind="stable"))
    effects = ranked_cpg_effects(plotted_types)
    lead = effects[effects.figure_panel.eq("G") & effects.gene_overlap_rank.le(5).fillna(False)]
    comp["display_status"] = comp.display_status.replace({"Supplementary Table 8":"Supplementary Table 4"})
    calib = "analyses/eb50_calibration/source_data/"
    lineage = read(calib+"b_lineage_scores.tsv").melt(id_vars=["sample","group","specimen_compartment"],
                              var_name="method",value_name="b_lineage_fraction")
    assert len(lineage)==39 and not lineage.duplicated(["sample","method"]).any()
    yield 4, [("A","methylation_map",t6),("B–F","fractions",comp),
              ("G","donor_tests",pd.concat(tests,ignore_index=True)), ("G","leading_cpgs",lead),
              ("G","b_lineage_score",lineage),("G","b_lineage_rank",read(calib+"diagnosis_associations.tsv"))]
    yield 5, motif_data(regional)
    yield 6, case_data(keep)
    junc=read("Supp1/results/latest/strong_fusion_candidates.csv","event_id library_id collection sample gene_pair chrom_a breakend_a_min_1based breakend_a_max_1based chrom_b breakend_b_min_1based breakend_b_max_1based unique_templates split_templates discordant_pair_templates support_class review_flags",sep=",")
    from human_genes import symbol
    junc["gene_pair_hgnc"]=junc.gene_pair.map(lambda pair:" / ".join(symbol(v) for v in pair.split("--")))
    atlas=json.loads((PAPER/"Supp1/strong_fusions/figure_manifest.json").read_text())
    panels=pd.DataFrame(atlas["overview_panels"])[["panel","event_id"]].rename(columns={"panel":"figure_panel"})
    if set(junc.event_id)!=set(panels.event_id):
        raise ValueError("Rearrangement table does not match the atlas")
    yield 7, [("A–N","junctions",panels.merge(junc,on="event_id",validate="one_to_one").sort_values("figure_panel"))]
    def s2(name, columns=None):
        return read("Supp2/source_data/"+name+".tsv",columns)
    variants = s2("candidate_observations","library_id sample chrom pos ref alt genes category classification review_stars evidence_status direct_read_supported clinvar_id consequence read_dp read_alt read_vaf read_qc_pass imputation_pass")
    yield 8, [("A","coding_coverage",s2("coding_coverage")),
              ("B","filtering",s2("filtering_summary").query("category == 'P/LP'")),
              ("C","panel_variants",variants[variants.category=="P/LP"]),
              ("D","shown_templates",s2("plotted_read_examples","library_id chrom pos ref alt genes read_dp read_ref read_alt read_other read_vaf"))]
    yield 9, mixture_data()
    yield 10, [("A","recall_curve",read("Supp4/source_data/recall_by_cutoff.tsv")),
               ("B, D","per_cell_type",read("Supp4/source_data/cell_type_detection.tsv")),
               ("C–D","confusion",read("Supp4/Supplementary_Table_Figure_S4.csv",sep=","))]
    yield 11, platform_data()
    yield 12, depth_data()


def platform_data():
    bench="analyses/single_layer_diagnosis/"
    metrics=read(bench+"metrics.tsv").assign(record_type="classification_summary")
    donors=read(bench+"predictions.tsv").assign(record_type="held_out_prediction")
    prob=read(bench+"probabilistic_scores.tsv").assign(record_type="log_loss_summary",cohort="blood_3class")
    per_donor=read(bench+"probabilities.tsv").assign(record_type="held_out_probability",cohort="blood_3class")
    for frame in (prob,per_donor):
        frame["estimator"]=np.where(frame.method.eq("prior_only"),"training_group_frequencies","unweighted_ridge_logistic")
    coverage=read(bench+"sequence_coverage.tsv").assign(record_type="targeted_coding_coverage",method="sequence_panel")
    def relevant(df):
        return df[df.cohort.isin(["blood_3class","paired_all_controls"])]
    blocks = [("B–C, E","classification_summary",relevant(metrics)),
              ("B–C, E","held_out_prediction",relevant(donors)),
              ("D","log_loss_summary",prob),("D","held_out_probability",per_donor),
              ("E","targeted_coding_coverage",coverage)]
    root="analyses/depth_benchmark/paired/"
    for name in ["performance","draw_scores","comparisons"]:
        blocks.append(("F–G", name, read(root+name+".tsv")))
    for name in ("augmentation", "augmentation_draws", "augmentation_recall",
                 "binary_metrics", "binary_tests", "confusion"):
        blocks.append(("F–G" if name == "confusion" else "G", name, read(root + name + ".tsv")))
    public = "analyses/external_methylomes/results/"
    blocks.append(("G", "external_cases", read(public + "transfer_summary.tsv")))
    blocks.append(("G", "external_predictions", read(public + "transfer.tsv")))
    return blocks


def assay_evidence():
    """Detailed assay diagnostics are local analysis inputs, separate from Figure S5."""
    rates=read("Fig5/source_data/rates.tsv")
    counts=rates[(rates.design=="balanced") & (rates.context=="CpG") & rates.mark.isin(["5mC","5hmC"])].assign(record_type="whole_library_rate")
    assert len(counts)==54
    diagnostic_root = "analyses/multimodal_diagnosis/"
    diagnostic_files = {
        "cellular_cohort": "cellular_cohort_membership",
        "additional_scores": "fixed_assay_score",
        "additional_predictions": "fixed_donor_prediction",
        "platform_tests": "exact_platform_comparison",
        "assay_validation": "within_assay_diagnosis",
        "scores": "multimodal_cross_validation",
    }
    diagnostic = [read(diagnostic_root + stem + ".tsv").assign(record_type=kind)
                  for stem, kind in diagnostic_files.items()]
    predictions = read(diagnostic_root + "predictions.tsv")
    donor_scores = (predictions.groupby(["cohort", "platform", "model", "donor", "truth"], sort=False)
                    [["p_true", "loss_bits", "brier", "correct"]].mean().reset_index())
    donor_scores["record_type"] = "donor_mean_across_held_out_fits"
    donor_scores["geometric_p_true"] = 2 ** -donor_scores.loss_bits
    # The omitted-input models compare the same donors with and without one input.
    scores = diagnostic[-1]
    ont = scores.loc[(scores.cohort == "ONT blood and marrow") & (scores.platform == "ONT")]
    full = ont.loc[ont.model == "All ONT layers", "balanced_loss_bits"].item()
    effects = ont.loc[ont.model.str.startswith("Omit "), ["cohort","platform","model","donors","folds"]].copy()
    effects["record_type"] = "input_contribution"
    effects["input"] = effects.model.str.removeprefix("Omit ")
    effects["input_gain_bits"] = ont.loc[effects.index, "balanced_loss_bits"] - full
    assert effects.input.nunique() == 5
    counts = pd.concat([*diagnostic, donor_scores, effects, counts], ignore_index=True, sort=False)
    first = ["record_type", "cohort", "subset", "platform", "model", "donor", "specimen", "design", "sample", "mark", "context"]
    return counts[first + [c for c in counts if c not in first]].replace({"":np.nan})


def motif_data(regional):
    def tf(name):
        return read("Fig5/source_data/"+name+".tsv")
    def reg(name):
        return read("analyses/regulatory_context/results/"+name+".tsv")
    def ext(name):
        return read("analyses/external_methylomes/results/"+name+".tsv")

    plots = read("analyses/clinical_associations/results/plots.tsv")
    plots = plots[plots.panel.str.startswith("6_")].drop(columns="panel").rename(columns={"source":"study"})
    examples = reg("examples")
    clinical = pd.concat([plots, examples],ignore_index=True,sort=False)
    clinical["study"] = clinical.study.replace({"local":"This Study","external":"GSE280090"})
    points = tf("motif_patient_means")
    # The displayed quantity is the positive drop from flanking DNA to the motif.
    points = points[["cohort","group","center_pct","flank_pct","delta_pp"]].copy()
    points["flank_minus_center_pp"] = -points.pop("delta_pp")
    assert len(points) == 45 and np.allclose(points.flank_minus_center_pp,points.flank_pct-points.center_pct)
    tests = tf("cancer_contrasts")
    assert len(tests)==6032 and len(tests.matrix.unique())==754
    local = tf("tf_cohort_tests")
    windows = read("analyses/clinical_associations/results/lineage.csv.gz",sep=",")
    hits = windows[windows.q.lt(.05)].copy()
    hits["direction"] = np.where(hits.difference.gt(0),"Higher","Lower")
    hits["selected"] = hits.transfer_set.ne("")
    directions = hits.groupby("direction",as_index=False).agg(
        passing_windows=("feature","size"), nonoverlapping=("selected","sum"))
    directions["tested_windows"] = len(windows)
    directions["comparison"] = "GSE280090 B-ALL versus AML"
    # Report the whole primary testing family, so the reader can inspect the null contrasts.
    tests = tests.sort_values(["mark","first","second","p","matrix"])
    # The IDs used during discovery predate the final figure numbering.
    assert len(clinical)==200 and tests.q.min() >= .05
    return [
        ("A–B","tf_coverage",tf("tf_coverage")),
        ("B","variant_context",tf("tf_allele_context")),
        ("B","allele_support",tf("tf_allele_support")),
        ("C, G","tf_cohort_tests",local[local.scope.isin(["All cores","Center","Center minus flanks"])]),
        ("C, G","donor_values",tf("tf_cohort_values").query("cohort != 'Control'")),
        ("D","replication",ext("motif_summary")),
        ("D","motifs",ext("motifs")),
        ("D","profiles",reg("profiles")),
        ("E","cancer_contrasts",tests),
        ("F","aligned_calls",tf("cancer_calls")),
        ("H","motif_transfer",reg("motif_transfer")),
        ("H","motif_point_means",points),
        ("H","motif_group_tests",tf("motif_group_tests")),
        ("I","zeb_tests",tf("tf_zeb_tests")),
        ("I","zeb_loci",tf("tf_zeb_loci")),
        ("J","clinical_points",clinical),
        ("J","regional_tests",regional),
        ("J","region_directions",directions),
        ("J","screen_totals",read("analyses/clinical_associations/results/summary.tsv")),
        ("J","blast_assays", read("analyses/clinical_associations/results/by_exposure.tsv").query("family=='Site external'")),
    ]


def case_data(retained):
    def case(name, columns=None):
        return read("Fig6/source_data/"+name+".tsv",columns)
    def ext(name):
        return read("analyses/external_methylomes/results/"+name+".tsv")
    cases=case("case_summary")
    changes=retained[retained["sample"].isin(cases["sample"])]
    columns="sample scale region chrom start end log2_relative decision panels_tested panels_gain panels_loss"
    curves=case("case_curves")
    curves["top"]=curves.winner.eq(curves.label)
    scores=curves.groupby(["sample","model","label","retained_pct"],as_index=False).agg(
        draws=("score","size"),top_draws=("top","sum"),median_score=("score","median"),
        q25=("score",lambda v:v.quantile(.25)),q75=("score",lambda v:v.quantile(.75)),
        median_alternative=("alternative_score","median"))
    # Each eligible mask contributes one nuclear and one annular measurement.
    cells=case("stain_nuclei","sample series field nucleus_id status gene marker roi mean_marker background_marker marker_clipped_fraction dapi_clipped_fraction")
    cells["corrected_mfi"]=cells.mean_marker-cells.background_marker
    cells=cells[cells.status.eq("included") & cells.marker_clipped_fraction.eq(0)].copy()
    # An unsaturated marker contributes even if the other stain for this mask is missing.
    region=["sample","series","field","nucleus_id"]
    assert not cells.duplicated(region+["roi"]).any()
    cells["complete_pair"]=cells.groupby(region).roi.transform("size").eq(2)
    # Match the stain and field, since the same marker occurs in several acquisitions.
    group=["sample","series","field","marker","roi"]
    cells["field_median_mfi"]=cells.groupby(group).corrected_mfi.transform("median")
    if not cells.field_median_mfi.gt(0).all():
        raise ValueError("A nonpositive field median cannot serve as a fluorescence reference")
    cells["relative_mfi"]=cells.corrected_mfi/cells.field_median_mfi
    hox=case("hox_pairs")
    hox=hox[(hox.CTCF==48602758) & (hox.support==2) &
            ((hox["sample"].eq("LocalStudy6f449086d666035d") & hox.gene.eq("HOXB6")) |
             (hox["sample"].eq("LocalStudya2d6a6a8276176f8") & hox.gene.eq("HOXB5")))]
    assert len(hox)==2
    pairs=case("stain_pairs")
    associations=case("stain_associations")
    assert len(cells)==pairs.nuclei.sum()==1021
    assert cells.complete_pair.sum()==2*associations.nuclei.sum()==834
    intensities = case("marrow_intensity")
    assert len(intensities) == 6 and intensities.marker.is_unique
    assert intensities.median_mfi.is_monotonic_increasing
    assert intensities.loc[intensities.marker.eq("ZEB2"), "series"].item() == "CD20-ZEB2"
    keys = ["sample", "series", "marker", "roi"]
    panel = intensities[keys]
    marrow = case("marrow_objects").merge(panel, on=keys, validate="many_to_one")
    eligible = marrow[marrow.status.eq("included")].copy()
    # Excluded regions have an empty call. Parse True/False only after filtering.
    calls = eligible.image_positive.astype(str)
    assert calls.isin(["True","False"]).all()
    eligible["image_positive"] = calls.eq("True")
    assert not eligible[["dapi_clipped", "marker_clipped"]].any().any()
    assert not eligible.duplicated(["series", "field", "nucleus_id", "marker"]).any()
    summary = case("marrow_signals").merge(panel, on=keys, validate="one_to_one")
    for r in summary.itertuples():
        observed = eligible[(eligible.series==r.series)&(eligible.marker==r.marker)]
        assert len(observed)==r.n and observed.above_p99.sum()==r.above_count
        assert np.isclose(observed.corrected_mfi.median(), r.median_mfi)
        assert observed.image_positive.sum()==r.positive_count and np.isclose(100*r.positive_count/r.n,r.positive_pct)
    eligible = eligible.merge(intensities[keys + ["threshold_mfi"]], on=keys,
                              how="left", validate="many_to_one")
    assert eligible.threshold_mfi.notna().all()
    eligible["intensity_group"] = np.where(
        eligible.corrected_mfi >= eligible.threshold_mfi, "High", "Low")
    for r in intensities.itertuples():
        obs = eligible[(eligible.series == r.series) & (eligible.marker == r.marker)]
        assert len(obs) == r.n and obs.intensity_group.eq("High").sum() == r.high_n
        assert np.isclose(r.median_mfi, obs.corrected_mfi.median())
        assert obs.intensity_group.eq("Low").sum() == r.low_n
    excluded = marrow.groupby(["sample","series","marker","status"],as_index=False).size()
    excluded.rename(columns={"size":"n_objects"},inplace=True)
    return [
        ("A, G","case_summary",cases),
        ("A, G","copy_number",changes[columns.split()]),
        ("A, G","classifier_curves",scores),
        ("G","lineage_intervals",case("case_lineage_intervals")),
        ("H","paired_read_percentages",case("centered_pairs","sample molecule stratum distance TSS_pct CTCF_pct").query("sample=='LocalStudya2d6a6a8276176f8'")),
        ("B, H","centered_profiles",case("centered_profiles")),
        ("C, I","paired_donors",case("paired_donors")),
        ("C, I","paired_tests",case("paired_tests")),
        ("C, I","external_validation",ext("within_locus")),
        ("C, I","ctcf_tests",read("analyses/regulatory_context/results/ctcf_tests.tsv")),
        ("C, I","ctcf_bisulfite",read("analyses/regulatory_context/results/ctcf_bisulfite.tsv")),
        ("C, I","ctcf_acetylation",read("analyses/regulatory_context/results/ctcf_acetylation.tsv")),
        ("C, I","hox_tests",case("hox_tests")),
        ("C, I","hox_examples",hox),
        ("D, J","joint_masks",case("joint_masks").query("k == 100")),
        ("D, J","marker_effects",case("marker_effects")),
        ("D, J","marker_studies",case("marker_studies")),
        ("D, J","cluster_masks",case("cluster_masks")),
        ("D, J","mask_sensitivity",case("mask_sensitivity")),
        ("D, J","aif1_check",case("aif1_check")),
        ("D, J","leading_windows",case("windows").query("rank <= 5")),
        ("S6H","flow_sensitivity",case("flow_sensitivity").query("sample in ['LocalStudy6f449086d666035d','LocalLocal2a9e7f04d339fba9','LocalStudy581b0c2270ee518b','LocalStudy3298ea3d4d3e2f97','LocalStudya5b177f093cfd0fa']")),
        ("E, S6H","flow_markers",case("flow_markers","sample marker threshold_linear n_positive positive_percent_parent n_acquired n_total_singlets median_fluorescence_linear")),
        ("E","quadrants",case("flow_quadrants").query("sample=='LocalStudy6f449086d666035d' and x_marker=='CD13'")),
        ("F","marrow_signals",summary),
        ("F","marrow_intensity",intensities),
        ("F","marrow_intensity_checks",case("marrow_intensity_checks")),
        ("F","marrow_cd20_fit",case("marrow_cd20_fit")),
        ("F","marrow_counts",excluded),
        ("F","marrow_crops",case("marrow_crops")),
        ("F","marrow_nuclei",eligible.drop(columns=["status","dapi_clipped","marker_clipped"])),
        ("K","image_fields",case("microscopy_fields").drop(columns="sha256")),
        ("K","stain_pairs",pairs), ("K","stain_associations",associations),
        ("K","stain_nuclei",cells),
    ]


def mixture_data():
    spec=json.loads((PAPER/"Supp3/provenance/rendering.json").read_text())
    example=spec["benchmark_example"]
    design=spec["training_design"]
    numbers=pd.DataFrame([{key:value for key,value in design.items() if isinstance(value,(int,float))}])
    architecture=example["architecture"]
    numbers["ED_hidden_units"]=" / ".join(map(str,architecture["encoder_units"]))
    numbers["ED_parent_groups"]=architecture["parent_groups"]
    numbers["XAttn_heads"]=architecture["attention_heads"]
    illustrated=pd.DataFrame(example["groups"])[["state","label","known","encoder_decoder","BRM","estimated"]]
    assert np.allclose(illustrated.estimated, (illustrated.encoder_decoder+illustrated.BRM)/2)
    fractions=pd.DataFrame({"cell_type":example["states"],"known":example["known"],
                            **example["components"],"estimated":example["estimated"]})
    assert len(fractions)==17 and np.allclose(fractions.estimated,(fractions.encoder_decoder+fractions.BRM)/2)
    assert np.isclose(50*(fractions.known-fractions.estimated).abs().sum(),example["error_pp"])
    counts=pd.DataFrame(example["counts"]).iloc[:3].rename(columns={"meth":"modified","calls":"total"})
    counts.insert(0,"example_region",range(1,4))
    illustrated["error_pp"]=example["error_pp"]
    scores=read("Supp3/Supplementary_Table_Figure_S3.csv",sep=",")
    partitions=["outer_pooled","GSE35069_independent_study","GSE184269_unseen_donors"]
    blood=scores[scores.method.isin(spec["blood_results_shortlist"]) & scores.partition.isin(partitions)
                 & scores.panel.eq("Blood · 17 states")]
    brain=scores[scores.panel.isin(["CNS · Tian7","CNS · Zhou38"]) & scores.partition.eq("within_atlas_evaluation")
                 & scores.method.isin(design["cns_methods"])]
    fields="panel partition method method_acronym mixtures assessable classes_tested classes_with_positives macro_f1 macro_precision macro_recall mean_TV_pp".split()
    calib="analyses/eb50_calibration/source_data/"
    trials=read(calib+"performance.tsv")
    tuned=trials[trials.method.eq("EB50_temperature") & trials.partition.isin(partitions)].copy()
    tuned["panel"]="Blood · 17 states"
    tuned["method_acronym"]="Tuned EB50"
    assert (len(blood),len(tuned),len(brain))==(21,3,4)
    history=read("Supp3/source_data/panel_B_learning_curves.tsv","method acronym partition stage metric epoch value")
    grid=read(calib+"calibration_grid.tsv","partition t_ed t_brm mixtures macro_f1 mean_TV_pp")
    return [("A","training_design",numbers),("A","held_out_example",illustrated),
            ("A","cell_type_fractions",fractions),("A","illustrated_counts",counts),
            ("B","learning_curves",history),("C","blood_benchmarks",pd.concat([blood,tuned])[fields]),
            ("C","temperature_tuning",grid),("D","brain_benchmarks",brain[fields])]


def depth_data():
    def d(name):
        return read("Fig5/source_data/"+name+".tsv")
    def ext(name):
        return read("analyses/external_methylomes/results/"+name+".tsv")
    chrom=d("chromosome_marks").query("covered")
    agreement=[]
    for (sample,group,specimen,depth),v in chrom.groupby(["sample","group","specimen","depth"]):
        for k,mark in zip(["m","h"],["5mC","5hmC"]):
            agreement.append(dict(sample=sample,group=group,specimen=specimen,depth=depth,mark=mark,
                                  chromosomes=len(v),r=v["first_"+k+"_pct"].corr(v["second_"+k+"_pct"])))
    neurons=d("sorted_two_marks").groupby(["donor","feature_set","true_glu"],as_index=False).agg(
        replicates=("replicate","size"),mean_error_pp=("error_pp","mean"),mean_estimated_glu=("estimated_glu","mean"))
    splits=ext("split")
    splits=splits[splits.groupby(["study","sample","mark"]).budget.transform("size")==6].copy()
    splits["study"]=splits.study.replace({"ONT 2026.11":"Public EPI2ME"})
    # Barcoded_WGS_barcodes.csv uses this mapping only for the first multiplex run.
    first_run = {"REP1_barcode01": "VQL", "REP1_barcode02": "6RC",
                 "REP1_barcode03": "FLU", "REP1_barcode04": "CAF"}
    external = splits.study.eq("Public EPI2ME")
    assert set(splits.loc[external, "sample"]) == set(first_run)
    splits.loc[external, "epi2me_specimen"] = splits.loc[external, "sample"].map(first_run)
    signature=d("all_signature")
    signature["observed_paired_pct"]=100*signature.normal_beta+signature.difference_pp
    return [("A–B","mixture_scores",d("mixture_scores")),
            ("B","clinical_depth",d("clinical_depth")[["sample","depth","replicate","TV_pp","correlation","sites","calls"]]),
            ("C","chromosome_agreement",pd.DataFrame(agreement)),("D","neuron_mixtures",neurons),
            ("D","sorted_contrasts",d("sorted_contrasts")),("E","all_signature",signature),
            ("E","signature_tests",d("signature_tests")),("F","external_markers",ext("markers").query("study=='GSE280090'")),
            ("G","read_splits",splits)]


TITLES = [
    "Sequencing depth, copy number and methylation classifiers",
    "Coding variants and matched genotype concordance",
    "Lymphoma histology and uncertain variants",
    "Cell fractions and leukemia comparisons",
    "Methylation at regulatory motifs and clinical associations",
    "Case profiles, promoter methylation and cultured cells",
    "Candidate DNA rearrangements and split templates",
    "Coding coverage and pathogenic variant evidence",
    "Training, calibration and mixture benchmarks",
    "Detection thresholds, confusion counts and accuracy",
    "Clinical classification by molecular layer and platform",
    "Coverage, agreement between read subsets and external reference data",
]

GUIDE = [
    "One row per library. The primary copy-number calls and secondary control-relative gains or losses are separate. Stable intervals passed all seven control-removal tests. Original classifier results carry an original_ prefix.",
    "Coding evidence is listed by library and allele. A library without a coding candidate has blank allele fields. Panel B compares jointly assessable loci. Rearrangements in E are in Table 7.",
    "Histology and variant counts use the same 17 cases. The 78 Pearson correlations retain the original false discovery rates. Template counts refer to the selected variants.",
    "Fractions and bootstrap limits use a 0–1 scale. G reports unadjusted two-sided Student tests for all 17 cell types, sensitivity analyses and the five leading gene-overlapping CpGs per displayed comparison. B-lineage ranking is retrospective.",
    "Center values use 200-bp windows. The E contrasts include all 6,032 tests. Read states 1, 2 and 3 indicate unmodified cytosine, 5mC and 5hmC. J retains plotted measurements, selected regional comparisons and complete family totals. All adjusted values use the original testing families.",
    "Each culture came from one specimen. S6H uses flow_sensitivity with four thresholds per marker, expressed as percentages of unstained events. Panel F shows cultured LocalStudy6f449086d666035d cells. In marrow_intensity, rows follow increasing median_mfi in detector units. High and low divide eligible regions at the cut minimizing within-group squared error in corrected MFI for each marker and scan. Actin and the ZEB2 channel paired with MYC appear only in images. All panel F ZEB2 statistics use the CD20 scan. In marrow_intensity_checks, high_all_n applies the refitted threshold to all eligible regions and held_out_agree_n counts unchanged assignments on the omitted tile. Display maxima apply only to images. G gives the 5th and 95th percentiles of four Tian fractions in 100 joint whole-read bootstraps. H lists modified CpG percentages within 500 bp of each anchor and separation in bp. For comparison, positive_pct uses the separate background or mixture rule specified in image_rule. CD20 bright requires signal above background and at least 0.95 membership in the brighter of two Gaussian components fitted to corrected_mfi. In marrow_cd20_fit, omitted_tile 0 denotes all rings, other rows omit one tile. The thresholds are exploratory, without matched negative stains. Each series has 16 tiles. The detector column identifies the channel used for each measurement. In the CD3–Ki-67 scan, green measures nuclear Ki-67 and red measures perinuclear CD3. In marrow_signals, pct_above uses the 99th percentile of tile background. pct_p975 and pct_p995 use 97.5 and 99.5%. Counts reflect technical thresholds. A saturated antibody region or DAPI nucleus is excluded from F. Use series, field, nucleus_id and marker to match observations. For the LocalStudya2d6a6a8276176f8 culture in K, subtract the field background from the mean antibody intensity in the nucleus or its 3-µm ring. Boxplots use the median, quartiles and 5th and 95th percentiles divided by 1,000. Match by series, field and nucleus_id. For within-field comparisons, relative_mfi divides corrected_mfi by the median for that marker and field. A saturated antibody pixel excludes that region. Associations require two unsaturated regions (complete_pair). In K only, low and high denote the bottom and top nuclear quartiles of complete pairs in each field.",
    "Each row is one specimen and gene pair. Breakends are one-based. The same candidates are shown in Figure 2E.",
    "Depth counts refer to coding bases. The P/LP subset comprises pathogenic and likely pathogenic annotations. Template support alone cannot establish germline origin.",
    "Three grouped folds and GSE35069 informed selection. Panel A shows a held-out GSE184269 mixture. The estimated fraction is the mean of the encoder–decoder and BRM columns. Counts refer to its first three observed regions. Fraction error is half the summed absolute error across cell types in percentage points.",
    "The known threshold is 5%. In the curve only the call threshold varies. Positive and negative counts refer to cell-type calls within mixtures. Precision, recall and F1 use a 0–1 scale.",
    "F uses paired specimens from five patients with ALL and two controls. G tests local participants after local training or addition of GSE280090 cases. Scores are percentages averaged across 12 draws at 0.03×. Recall and native-depth rates are proportions. Changes use percentage points. Paired tests swap all calls per participant. External cases test local fits only. No external controls.",
    "Depth is in genome equivalents. Correlations compare chromosome-level rates. Clinical samples are subsampled 12 times per depth. Sorted neuron mixtures use GSE339321. Public EPI2ME identifies the first batch from run 1. The specimen codes are VQL (B-cell non-Hodgkin lymphoma), 6RC (oligodendroglioma), FLU (astrocytoma) and CAF (meningioma).",
]


def publish(check=False):
    """Write all twelve CSVs only after every panel block has passed its checks."""
    OUTPUT.mkdir(exist_ok=True)
    with (PAPER/"run_settings/paper_figures/.supplementary_tables.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with tempfile.TemporaryDirectory(dir=OUTPUT) as directory:
            tmp=Path(directory)
            lines=["Source data for Figures 1–8 and Supplementary Figures 1–7", "",
                   "Figure_7_source_data.xlsx gives the data for panels A–K, including four pooled EPI2ME tumors.",
                   "Figure_8_source_data.xlsx covers leukemia scores, blast measurements and factor methylation. Supplementary_Figure_7_source_data.xlsx covers the domain analyses.",
                   "Tables 1–5 support Figures 1–5. Table 6 supports Figure 6 and S6H. Tables 7–12 support Supplementary Figures 1–6.", "",
                   "Filter by section and source_panel. Blank cells indicate unavailable values or fields used by another section. Percentages use pct, percentage-point differences use pp. The workbook groups each panel under its own column headings.", ""]
            for n, blocks in core_data():
                assert len(set(b[1] for b in blocks))==len(blocks)
                parts=[]
                for panel,section,df in blocks:
                    if df.empty or not df.columns.is_unique:
                        raise ValueError(f"Invalid block {n} {section}")
                    block=df.copy()
                    block.insert(0,"section",section)
                    block.insert(0,"source_panel",panel)
                    parts.append(block)
                frame=pd.concat(parts,ignore_index=True,sort=False)
                name=f"Supp_Table{n}.csv"
                frame.replace({"NA":"","nan":""}).to_csv(tmp/name,index=False,encoding="utf-8-sig",lineterminator="\n",float_format="%.15g")
                label="Figure "+str(n) if n<=6 else "Supplementary Figure "+str(n-6)
                lines += [f"{name}  |  {label}  |  {TITLES[n-1]}. Rows: {len(frame):,}.", GUIDE[n-1],
                          "  ".join(f"{p}  {s} ({len(v):,})" for p,s,v in blocks), ""]
                print(label,len(frame),flush=True)
            assert n==len(TITLES)==12
            (tmp/"Contents.txt").write_text("\n".join(lines)+"\n")
            for source in sorted(tmp.iterdir()):
                dest=OUTPUT/source.name
                if dest.is_file() and source.read_bytes()==dest.read_bytes():
                    continue
                if check:
                    raise ValueError("Outdated or missing "+str(dest))
                source.replace(dest)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    publish(p.parse_args().check)
