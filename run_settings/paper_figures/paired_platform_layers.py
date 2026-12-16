"""Observed layer yield in exactly matched libraries from both sequencing platforms."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parents[2]
SOURCE = PAPER/"analyses/paired_platform_layers.tsv"


def paired_layers(paper=PAPER):
    shared = pd.read_table(paper/"Fig2/source_data/cross_platform_concordance.tsv")
    keys = ["sample", "illumina_library", "ont_library"]
    pairs = shared[keys].drop_duplicates()
    if pairs.duplicated("sample").any() or pairs.duplicated("ont_library").any() or pairs.duplicated("illumina_library").any():
        raise ValueError("Cross-platform comparison needs one library per platform and specimen")
    registry = pd.read_csv(paper/"Supplementary_Tables/Supp_Table1.csv").set_index("library_id", verify_integrity=True)
    coverage = pd.read_csv(paper/"Supp2/source_data/coding_coverage.tsv",sep="\t").set_index("library_id",verify_integrity=True)
    broad = pd.read_csv(paper/"Fig1/source_data/ont_broad_summary.tsv",sep="\t").set_index("library_id",verify_integrity=True)
    cpg = pd.read_csv(paper/"Fig1/source_data/figure_methylome_rows.tsv",sep="\t")
    rows = []
    for sample, ill_id, ont_id in pairs.itertuples(index=False, name=None):
        ill, ont = registry.loc[ill_id], registry.loc[ont_id]
        if ill.specimen_id!=ont.specimen_id or ont.specimen_id!=sample or ill.clinical_diagnosis!=ont.clinical_diagnosis:
            raise ValueError(f"Unmatched specimen identity or diagnosis for {sample}")
        if (ill.sequencing_technology,ont.sequencing_technology)!=("Illumina","Oxford Nanopore"):
            raise ValueError("Unexpected technology for paired libraries")
        if not np.isnan(ill.MARLIN_covered_probes) or not cpg[cpg.library_id.eq(ill_id)].empty:
            raise ValueError("Native methylation measurement for the Illumina arm needs review")
        if ont.MARLIN_status!="completed" or not np.isfinite(ont.MARLIN_covered_probes):
            raise ValueError("The paired native classifier did not return a measurement")
        targets = coverage.loc[[ill_id,ont_id]]
        if targets.target_bp.nunique()!=1 or not np.allclose(targets.pct_dp10plus,100*targets.dp10plus/targets.target_bp):
            raise ValueError("Coding target or coverage calculation differs within pair")
        rows.append(dict(sample=sample,clinical_diagnosis=ont.clinical_diagnosis,clinical_role=ont.analysis_role,
                         illumina_library=ill_id,nanopore_library=ont_id,illumina_depth_x=ill.mean_depth_x,nanopore_depth_x=ont.mean_depth_x,
                         illumina_primary_cna=ill.primary_copy_number_assessment,nanopore_primary_cna=ont.primary_copy_number_assessment,
                         nanopore_broad_screen=broad.at[ont_id,"status"],coding_target_bp=int(targets.target_bp.iloc[0]),
                         illumina_coding_bp_10plus=int(targets.at[ill_id,"dp10plus"]),nanopore_coding_bp_10plus=int(targets.at[ont_id,"dp10plus"]),
                         illumina_methylation_assay="not measured",nanopore_methylation_assay=ont.MARLIN_status,
                         nanopore_covered_cpg_probes=int(ont.MARLIN_covered_probes)))
    result = pd.DataFrame(rows)
    if result.coding_target_bp.nunique()!=1:
        raise ValueError("Expected identical coding targets for all specimens")
    return result


def new_library_use(paper=PAPER):
    state = json.loads((paper/"run_settings/ont_nov2026_pool/state/paper_complete.json").read_text())
    new = set(state["samples"])
    routes = state["routes"]
    brain = {s for s in new if set(routes[s])=={"Tian7","Zhou38"}}
    blood = {s for s in new if routes[s]==["Blood17"]}
    def count(path, sep="\t", select=None):
        frame = pd.read_csv(paper/path,sep=sep)
        if select is not None: frame=frame.loc[select(frame)]
        return new & set(frame["sample"].dropna())
    if len(new)!=8 or len(brain)!=4 or len(blood)!=4 or brain|blood!=new:
        raise ValueError("The paper's new-library routes changed")
    for source in ("Fig1/source_data/library_metadata.tsv","Fig2/source_data/sample_variant_audit.tsv",
                   "Fig4/source_data/figure4_methylation_landscape.tsv","Supp2/source_data/coding_coverage.tsv"):
        assert count(source)==new,source
    assert not count("Fig3/source_data/cases.tsv")
    assert count("Supp1/results/latest/sample_status.csv",",",lambda f:f.status.eq("complete"))==new
    assert not count("Supp1/results/latest/strong_fusion_candidates.csv",",")
    for filename in ("tian_projections.tsv","clinical_projections.tsv"):
        assert count("Fig4/cns_fine/source_data/"+filename,select=lambda f:f.assessable)==brain
    assert count("Fig4/source_data/all_vs_controls_donor_fractions.tsv")==blood
    masks={}
    for panel in ("Tian7","Zhou38"):
        with np.load(paper/f"Fig4/cns_fine/source_data/{panel}_benchmark.npz") as bench:
            mask=bench["evaluation_mask"].astype(str)
            assert set(mask)&new==brain
            masks[panel]=int(np.isin(mask,sorted(brain)).sum())
    return dict(samples=sorted(new),blood=sorted(blood),brain=sorted(brain),evaluation_mixtures_using_new_cns_masks=masks)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,default=SOURCE)
    args=cli.parse_args()
    data=paired_layers()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    data.to_csv(args.output,sep="\t",index=False,float_format="%.12g")
    print(f"{len(data)} matched specimens; {len(new_library_use()['samples'])} new libraries audited")

