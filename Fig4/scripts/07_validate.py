"""Validate Figure 4 data, coordinates, counts, estimates and rendered exports."""

import argparse, collections, csv, subprocess, re, sys, xml.etree.ElementTree as ET
import numpy as np
import pysam
from common import *
from publication_sources import resolve_sources
PLOT_SOURCES, PLOT_CALLSET = resolve_sources(PAPER)
BLOOD_UPDATE = ROOT / "source_data/blood_model_update"
ADULT_BENCHMARK = ROOT / "blood_strategies/adult_bulk_vae/run_20261201"


def comparator_value(row):
    return float(row.get("comparison_fraction", row.get("neural_fraction")))


def verify_donor_plots(svg_ids, render, all_donors, check):
    from fontTools.pens.boundsPen import BoundsPen
    from fontTools.svgLib.path import parse_path
    from matplotlib.colors import to_hex, to_rgb

    svg = "{http://www.w3.org/2000/svg}"
    def path(key):
        return svg_ids[key].find(svg+"path")
    def coordinates(node):
        return np.array([float(v) for v in re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?",node.get("d"))]).reshape(-1,2)
    def diagnosis(row):
        if row["comparison_group"]=="control":
            return "Control"
        clinical=row["clinical_diagnosis"].lower()
        if "lymphoblastic leukemia" in clinical: return "ALL"
        if "myeloid leukemia" in clinical: return "AML"
        return "Other leukemia"

    colors=render["donor_diagnosis_colors"]
    check("Panel G uses only ALL and control colors",set(colors)=={"ALL","Control"})
    marker_diameters={}
    for cell in render["all_comparison_targets"]:
        prefix="g-"+cell.replace(" ","-").replace("/","-")
        rows=[r for r in all_donors if r["component"]==cell]
        counts=collections.Counter(diagnosis(r) for r in rows)
        check(f"G {cell} diagnosis counts match independent donor records",dict(counts)==render["donor_diagnosis_counts"]["G"])
        for group in {r["comparison_group"] for r in rows}:
            members=[r for r in rows if r["comparison_group"]==group]
            values=[float(r["percent"]) for r in members]
            mean=np.mean(values)
            group_counts=collections.Counter(diagnosis(r) for r in members)
            band_ids=[key for key in svg_ids if key.startswith(f"{prefix}-fill-{group}-")]
            check(f"{prefix} {group} has one band per observed diagnosis",len(band_ids)==len(group_counts))
            # The colored rectangles give the group mean directly. Derive both
            # extent and scale from them before testing every point and SD.
            boxes=[coordinates(path(key)) for key in band_ids]
            left=min(box[0,0] for box in boxes)
            right=max(box[2,0] for box in boxes)
            base,top=boxes[0][[0,2],1]
            scale=(base-top)/mean if mean else 0.
            whisker=path(f"{prefix}-sd-{group}")
            check(f"{prefix} {group} has borderless bars and one sample SD",
                  f"{prefix}-mean-{group}" not in svg_ids
                  and all("stroke:" not in path(key).get("style","") for key in band_ids)
                  and "stroke: #000000" in whisker.get("style")
                  and np.allclose(coordinates(whisker)[:,1],top+np.array([1,-1])*np.std(values,ddof=1)*scale,atol=2e-5,rtol=0))
            for label,count in group_counts.items():
                band=path(f"{prefix}-fill-{group}-{label.replace(' ','-')}")
                box=coordinates(band)
                fill=to_hex(.42+.58*np.array(to_rgb(colors[label])))
                check(f"{prefix} {group} {label} band has the donor count width and group mean height",
                      fill in band.get("style","") and np.isclose((box[1,0]-box[0,0])/(right-left),count/len(members),atol=1e-6)
                      and np.allclose(box[[0,2],1],[base,top],atol=2e-5,rtol=0))
            points=[]
            for row in members:
                use=svg_ids[f"{prefix}-donor-{row['sample']}"].find(".//"+svg+"use")
                color=colors[diagnosis(row)].lower()
                y=float(use.get("y"))
                check(f"{prefix} {row['sample']} has its registered diagnosis color and observed fraction",
                      color in use.get("style","") and color==row["color"].lower()
                      and np.isclose(y,base-scale*float(row["percent"]),atol=2e-5,rtol=0))
                marker=use.get("{http://www.w3.org/1999/xlink}href")[1:]
                if marker not in marker_diameters:
                    pen=BoundsPen(None)
                    parse_path(svg_ids[marker].get("d"),pen)
                    x0,y0,x1,y1=pen.bounds
                    marker_diameters[marker]=max(x1-x0,y1-y0)
                points.append((np.array([float(use.get("x")),y]),marker_diameters[marker]))
            check(f"{prefix} {group} donor symbols are individually visible",
                  all(np.linalg.norm(x-y)>(dx+dy)/2+.25 for i,(x,dx) in enumerate(points) for y,dy in points[:i]))


def science_paths():
    return sorted(
        list((ROOT / "source_data").glob("*.tsv"))
        + list((ROOT / "inputs").glob("*.tsv"))
        + list((ROOT / "inputs").glob("*.bed"))
        + [
            ROOT / "inputs/policy.json",
            ROOT / "inputs/atlas_manifest.json",
            ROOT / "inputs/environment_lock.json",
            PAPER / "Fig1/scripts/lib/coverage_data.py",
            PAPER / "Supplementary_Tables/Supp_Table4.csv",
        ]
        + [
            p
            for p in (ROOT / "scripts").glob("*.py")
            if not p.name.startswith(("06_", "07_"))
        ]
        + list((ROOT / "scripts").glob("*.R"))
        + list((ROOT / "tests").glob("*.py"))
        + list((ROOT / "benchmark/inputs").rglob("*.json"))
        + list((ROOT / "benchmark/inputs").rglob("*.tsv"))
        + list((ROOT / "benchmark/source_data").glob("*.tsv"))
        + list((ROOT / "benchmark/tests").glob("*.py"))
        + list((ROOT / "single_cell/inputs").rglob("*.json"))
        + list((ROOT / "single_cell/inputs").rglob("*.tsv"))
        + list((ROOT / "single_cell/inputs").glob("*.bed"))
        + list((ROOT / "single_cell/inputs").glob("*.gz"))
        + list((ROOT / "single_cell/source_data").glob("*.tsv"))
        + [ROOT / "integration/source_data" / name for name in
           ["joint_embedding.tsv", "joint_embedding_overlap.tsv", "joint_embedding_sensitivity.tsv", "sample_context.tsv"]]
        + list((ROOT / "modifications/source_data").glob("*"))
        + [ROOT / "read_attention/source_data" / name for name in ("decision.json","performance.tsv","blood_clinical_consensus.tsv","cohort_assignments.tsv","blood_ensemble_scores.tsv","blood_ensemble_weights.tsv")]
        + [ROOT/"read_attention"/name for name in ("cohort_policy.json","ensemble_protocol.json","score.py","calibrate_blood.py","blood_ensembles.py")]
        + list((ROOT/"read_attention/predictions/ensemble_calibration").glob("*.json"))
        + [ROOT/"constrained_benchmark"/n for n in ("protocol.json","method_scores.tsv","comparison.json","estimators.py","benchmark.py","known_cns_mixtures.zip")]
        + list((ROOT/"cns_fine/source_data").glob("*_benchmark.npz"))
        + [ROOT/"cns_fine/source_data/tian_projections.tsv",ROOT/"cns_fine/source_data/nnls_selection.json"]
        + [ROOT/"cns_fine/analyze.py", ROOT/"cns_fine/validation.json", ROOT/"cns_fine/source_data/clinical_projections.tsv"]
        + list((ROOT/"cns_fine/cache").glob("*/array_extraction.json"))
        + list((ROOT/"cns_fine/cache").glob("*/array_calls.npz"))
        + [ADULT_BENCHMARK / name for name in ("decision.json", "decision_rule.json", "performance.tsv",
           "paired_differences.tsv", "reference_preparation.json", "adult_reference_inventory.tsv",
           "adult_source_transfer.json", "adult_source_transfer.tsv", "upstream_methylvi/protocol.json",
           "upstream_methylvi/performance.tsv", "upstream_methylvi/completed.json")]
        + list(ROOT.glob("*.sh"))
        + [ROOT / "blood_menet/validation.json", ROOT / "blood_menet/model_comparison.csv"]
        + list((ROOT / "blood_menet/scripts").glob("*.py"))
        + list(BLOOD_UPDATE.glob("*.tsv"))
        + [ROOT / "provenance/blood_model_display.json", ROOT / "source_data/LocalStudyd3ccfdd7cbda6efe_2_assays.json"]
        + list(PLOT_SOURCES.values())
        + [Path(item["path"]) for item in PLOT_CALLSET["selection_files"]]
    )


def verify_science_snapshot():
    old = load_json(ROOT / "provenance/validation.json")
    for p in old["scientific_files"]:
        if sha(p["path"]) != p["sha256"]:
            raise ValueError(
                "Scientific input/code changed; run full make_figure4.sh: " + p["path"]
            )
    for sample in read_tsv(ROOT / "source_data/library_inventory.tsv"):
        oldbam = load_json(ROOT / "cache" / sample["sample"] / "extraction.json")[
            "bam_identity"
        ]
        if stamp(sample["bam"], False) != oldbam:
            raise ValueError("Original BAM identity changed: " + sample["sample"])
    comparison = PAPER / "Supp3/provenance/validation.json"
    if comparison.exists():
        subprocess.run(
            [
                sys.executable,
                str(PAPER / "Supp3/scripts/07_validate.py"),
                "--science-only",
            ],
            check=True,
        )
    print("Scientific snapshot verified for render-only rebuild", flush=True)


def validate():
    checks = []

    def check(label, condition):
        checks.append(dict(check=label, passed=bool(condition)))
        if not condition:
            raise AssertionError(label)

    application=set(PLOT_CALLSET.get('clinical_additions',[]))
    published_libraries=read_tsv(PLOT_SOURCES['library_inventory'])
    added={r['sample']:r for r in published_libraries if r['sample'] in application}
    inventory = read_tsv(ROOT / "source_data/library_inventory.tsv")
    summary = read_tsv(ROOT / "source_data/sample_summary.tsv")
    ids = [r["library_id"] for r in inventory]
    by = {r["sample"]: r for r in summary}
    original = {
        r["library_id"]
        for r in read_tsv(PAPER / "Fig1/source_data/methylation_status.tsv")
        if r["status"] == "completed" and r["library_id"].partition(":")[2] not in application
    }
    check(
        "All 19 included native ONT libraries represented exactly once",
        len(ids) == len(set(ids)) == 19 and set(ids) == original and len(summary) == 19,
    )
    check(
        "Cell-composition analysis uses Figure 4",
        ROOT.name == "Fig4"
        and load_json(ROOT / "provenance/summary.json")["figure"] == "Figure 4",
    )
    check(
        "No excluded library entered",
        not any(s in ids for s in ["ONT:LocalStudy2c3490f3a7fed0bf", "ONT:LocalStudy7aa439cf9df0489c"]),
    )
    depths = read_tsv(ROOT / "source_data/ont_depth.tsv")
    depth_by = {r["sample"]: r for r in depths}
    check(
        "Measured ONT depth covers every library exactly once",
        len(depths) == len(depth_by) == 19
        and {r["library_id"] for r in depths} == set(ids)
        and set(depth_by) == {r["sample"] for r in inventory},
    )
    depth_prov = load_json(ROOT / "provenance/ont_depth.json")
    for item in [
        depth_prov[k] for k in ["script", "scanner", "output", "input_inventory"]
    ] + depth_prov["receipts"]:
        check(
            "Depth provenance checksum " + item["path"],
            sha(item["path"]) == item["sha256"],
        )
    check(
        "Depth provenance records exact Figure 4 inputs",
        Path(depth_prov["output"]["path"]) == ROOT / "source_data/ont_depth.tsv"
        and Path(depth_prov["input_inventory"]["path"])
        == ROOT / "source_data/library_inventory.tsv",
    )
    expected_policy = dict(
        min_mapq=20,
        excluded_flags=3844,
        counted_cigar_operations=["M", "=", "X"],
        base_quality_filter="none",
    )
    check(
        "Depth policy counts primary MAPQ20 aligned bases",
        all(depth_prov["policy"][k] == v for k, v in expected_policy.items()),
    )
    for sample in inventory:
        sid = sample["sample"]
        row = depth_by[sid]
        receipt = load_json(row["depth_receipt"])
        check(
            sid + " ONT depth receipt checksum",
            sha(row["depth_receipt"]) == row["depth_receipt_sha256"],
        )
        check(
            sid + " depth uses its own original ONT library",
            row["library_id"] == receipt["library_id"] == sample["library_id"]
            and row["sequencing_technology"]
            == receipt["sequencing_technology"]
            == "ONT"
            and Path(row["original_modbam"]).resolve() == Path(sample["bam"]).resolve(),
        )
        bam = Path(sample["bam"]).resolve()
        stat = bam.stat()
        identity = dict(
            path=str(bam),
            bytes=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            ctime_ns=stat.st_ctime_ns,
            device=stat.st_dev,
            inode=stat.st_ino,
        )
        check(
            sid + " depth BAM identity unchanged", receipt["bam_identity"] == identity
        )
        check(
            sid + " depth scanner and policy current",
            receipt["policy"] == depth_prov["policy"]
            and receipt["helper_sha256"] == depth_prov["scanner"]["sha256"],
        )
        payload = {
            k: receipt[k]
            for k in ["bam_identity", "policy", "helper_sha256", "pysam_version"]
        }
        check(
            sid + " depth cache fingerprint", receipt["fingerprint"] == digest(payload)
        )
        chroms = receipt["chromosomes"]
        denom = sum(r["reference_bp"] for r in chroms)
        aligned = sum(r["aligned_bases"] for r in chroms)
        check(
            sid + " depth includes full hg38 autosomes",
            len(chroms) == 22
            and {r["chrom"] for r in chroms} == {"chr" + str(i) for i in range(1, 23)}
            and denom
            == receipt["autosomal_reference_bp"]
            == int(row["autosomal_reference_bp"])
            == 2875001522,
        )
        check(
            sid + " depth aligned-base totals reconcile",
            aligned == receipt["aligned_bases"] == int(row["aligned_bases"])
            and sum(r["retained_reads"] for r in chroms)
            == receipt["retained_reads"]
            == int(row["retained_reads"]),
        )
        value = float(row["mean_depth_x"])
        check(
            sid + " depth equals measured aligned bases per autosomal base",
            np.isfinite(value)
            and value >= 0
            and value == receipt["mean_depth_x"] == aligned / denom,
        )
        check(
            sid + " depth label preserves nonzero low coverage",
            row["depth_label"] == f"{value:.3g}"
            and (value == 0 or float(row["depth_label"]) > 0),
        )
    avail = read_tsv(ROOT / "source_data/LocalStudy50e53f19b747ad4e_006_availability.tsv")
    check(
        "LocalStudy50e53f19b747ad4e-006 availability explicitly documented",
        len(avail) == 6
        and [r["sample"] for r in avail if r["included_in_deconvolution"] == "False"]
        == ["LocalStudy0d60789243b80253"],
    )
    ref = pysam.FastaFile(str(REFERENCE))
    manifest = load_json(ROOT / "inputs/atlas_manifest.json")
    for name, info in manifest.items():
        rows, cells, A = atlas(name)
        check(
            name + " valid reference matrix",
            np.isfinite(A).all()
            and np.all((A >= 0) & (A <= 1))
            and len(rows) == info["markers"],
        )
        check(
            name + " unique marker IDs",
            len({r["marker_id"] for r in rows}) == len(rows),
        )
        check(
            name + " correct reference CpG endpoints",
            all(
                ref.fetch(r["chrom"], int(r["start"]), int(r["start"]) + 2).upper()
                == "CG"
                and ref.fetch(r["chrom"], int(r["end"]) - 2, int(r["end"])).upper()
                == "CG"
                for r in rows
            ),
        )
        check(
            name + " no overlapping markers",
            all(
                a["chrom"] != b["chrom"] or int(a["end"]) <= int(b["start"])
                for a, b in zip(rows, rows[1:])
            ),
        )
    ref.close()
    for sample in inventory:
        sid = sample["sample"]
        receipt = load_json(ROOT / "cache" / sid / "extraction.json")
        check(
            sid + " original BAM identity preserved",
            stamp(sample["bam"], False) == receipt["bam_identity"],
        )
        check(
            sid + " cached count checksums",
            all(sha(p["path"]) == p["sha256"] for p in receipt["outputs"]),
        )
        for name in models_for(sample):
            z = np.load(ROOT / "cache" / sid / f"{name}.npz")
            nmarkers = manifest[name]["markers"]
            check(
                sid + " " + name + " unique read/marker pairs",
                len(set(zip(z["read_idx"], z["marker_idx"]))) == len(z["read_idx"]),
            )
            check(
                sid + " " + name + " valid marker indices",
                np.all((z["marker_idx"] >= 0) & (z["marker_idx"] < nmarkers)),
            )
            for t in [70, 80, 90]:
                check(
                    sid + " " + name + f" valid counts {t}",
                    np.all(
                        (z["m" + str(t)] >= 0) & (z["m" + str(t)] <= z["n" + str(t)])
                    ),
                )
            check(
                sid + " " + name + " thresholds monotonically retain evidence",
                np.all(z["n70"] >= z["n80"]) and np.all(z["n80"] >= z["n90"]),
            )
    fractions = read_tsv(ROOT / "source_data/fractions_all_models.tsv")
    groups = collections.defaultdict(list)
    for r in fractions:
        groups[r["sample"], r["atlas"]].append(float(r["fraction"]))
    for key, w in groups.items():
        check(
            str(key) + " nonnegative simplex",
            np.all(np.isfinite(w))
            and min(w) >= 0
            and max(w) <= 1
            and abs(sum(w) - 1) < 1e-7,
        )
    for r in read_tsv(ROOT / "source_data/nanomix_likelihood_parity.tsv"):
        check(
            r["sample"] + " " + r["atlas"] + " native likelihood parity",
            float(r["absolute_difference"]) < 1e-6,
        )
    for r in read_tsv(ROOT / "source_data/bootstrap_intervals.tsv"):
        check(
            r["sample"] + " " + r["cell_type"] + " valid 200-read-bootstrap interval",
            0 <= float(r["lower95"]) <= float(r["upper95"]) <= 1 + 1e-9
            and int(r["valid_replicates"]) >= 190,
        )
    display = read_tsv(ROOT / "source_data/figure_composition.tsv")
    check(
        "Unavailable/sparse fits suppressed in plotted composition",
        all(
            r["display_composition"] == "False"
            for r in display
            if r["sample"] == "LocalStudy82fd026e552a04d5"
        ),
    )
    check(
        "Sparse LocalStudyf765fb1f1cd3b797 remains insufficient",
        by["LocalStudy82fd026e552a04d5"]["status"] == "not_interpretable"
        and "insufficient_data" in by["LocalStudy82fd026e552a04d5"]["flags"],
    )
    check(
        "Confirmed LocalLocal2a9e7f04d339fba9 marrow is included in the blood reference model",
        by["LocalLocal2a9e7f04d339fba9"]["domain"] == "blood"
        and by["LocalLocal2a9e7f04d339fba9"]["atlas"] == "blood6"
        and by["LocalLocal2a9e7f04d339fba9"]["status"] != "not_interpretable"
        and all(
            r["display_composition"] == "True" for r in display if r["sample"] == "LocalLocal2a9e7f04d339fba9"
        ),
    )
    check(
        "LocalLocal2a9e7f04d339fba9 specimen confirmation reaches the figure inventory",
        next(r for r in inventory if r["sample"] == "LocalLocal2a9e7f04d339fba9")["specimen_compartment"]
        == "Bone marrow",
    )
    sim = read_tsv(ROOT / "source_data/synthetic_mixture_recovery.tsv")
    check(
        "Sixty independent model simulations converge",
        len(sim) == 60 and all(r["converged"] == "True" for r in sim),
    )
    check(
        "Noiseless reference mixtures recover within 0.1 percentage points",
        max(float(r["noiseless_maximum_absolute_error"]) for r in sim) < 0.001,
    )
    check(
        "Noisy maximum-likelihood fits are at least as likely as generating weights",
        max(float(r["fitted_loss_minus_truth_loss"]) for r in sim) <= 1e-8,
    )
    for path in (ROOT / "inputs/references").glob("sources.json"):
        for r in load_json(path):
            check(
                "Reference checksum " + r["name"],
                sha(path.parent / r["name"]) == r["sha256"],
            )
    for stage in ["input_preparation", "fitting", "stability", "summary", "rendering"]:
        receipt = load_json(ROOT / "provenance" / f"{stage}.json")
        check(
            stage + " current script",
            sha(receipt["script"]["path"]) == receipt["script"]["sha256"],
        )
    render = load_json(ROOT / "provenance/rendering.json")
    depth_by = {r['sample']:r for r in read_tsv(PLOT_SOURCES['depth'])}
    check('Figure records the explicitly selected methylation callset',render['methylation_callset']==PLOT_CALLSET)
    check('Publication source resolver identity',sha(render['source_selector']['path'])==render['source_selector']['sha256'])

    check(
        "Figure text fits the page and follows its assigned color scheme",
        not render["clipped_text"] and not render["nonblack_text"],
    )
    for p in render["outputs"]:
        check("Rendered export " + Path(p["path"]).name, sha(p["path"]) == p["sha256"])
    svg = (ROOT / "Figure_4.svg").read_text()
    caption = (ROOT / "legends/Figure_4_caption.txt").read_text()
    check(
        "Both composition panels have current ONT depth columns",
        render["depth_columns"] == ["B", "D"]
        and render["depth_source"]["sha256"] == sha(PLOT_SOURCES["depth"])
        and render["depth_provenance"]["sha256"]
        == sha(PLOT_SOURCES["depth_provenance"]),
    )
    svg_root = ET.fromstring(svg)
    svg_ns = "{http://www.w3.org/2000/svg}"
    blood_samples = {r["sample"] for r in read_tsv(ROOT/"read_attention/source_data/cohort_assignments.tsv") if r["atlas"] == "Blood17"}
    if len(blood_samples) >= 14:
        ticks = [node for node in svg_root.iter() if re.fullmatch(r"blood-sample-tick-\d+-\d+-14", node.get("id", ""))]
        ntypes = len(read_tsv(BLOOD_UPDATE/"cell_palette.tsv"))
        check("Panel C prints sample 14 in every blood cell-type axis", len(ticks) == ntypes and
              all("14" in "".join(node.itertext()) for node in ticks))
    labels = [
        node
        for node in svg_root.iter()
        if (node.get("id") or "").startswith("ont-depth-")
    ]
    check(
        "One visible depth value for each of 19 samples",
        len(labels) == len(published_libraries)
        and {node.get("id") for node in labels} == {"ont-depth-" + s for s in depth_by},
    )
    for node in labels:
        sid = node.get("id").removeprefix("ont-depth-")
        texts = ["".join(t.itertext()).strip() for t in node.iter(svg_ns + "text")]
        check(
            sid + " rendered depth matches original ONT measurement",
            texts == [depth_by[sid]["depth_label"]],
        )
    check(
        "Depth units shown in both column headers",
        sum(
            "".join(t.itertext()).strip() == "Depth (×)"
            for t in svg_root.iter(svg_ns + "text")
        )
        == 2,
    )
    check(
        "Depth calculation explained in separate legend",
        ("same analysis modBAMs" if PLOT_CALLSET["selected"] else "same original modBAMs") in caption
        and "mean autosomal ONT sequencing depth" in caption
        and "three significant digits" in caption,
    )
    check(
        "Requested CNS pair order preserved",
        render["sample_order"].index("LocalStudy64b2f616913a1491") + 1
        == render["sample_order"].index("LocalStudyedcb7f25ddedac4a"),
    )
    check(
        "Methylation map and cohort-selected blood and CNS panels",
        render["mode"] == "cohort_selected_cell_type_projections"
        and set(render["composition_axes_bounds"])
        == {"blood_broad", "blood_fine", "CNS_broad", "CNS_fine"}
        and render["embedding_panels"] == 1
        and render["embedding_glyph"] == "plain circle",
    )
    emb = {
        r["sample"]: r
        for r in read_tsv(PLOT_SOURCES["embedding"])
    }
    check(
        "Main figure retains independent fits without Nanomix gating, HMM or joint adaptation",
        not render["nanomix_gates_menet"]
        and not render["hmm_used_for_figure4"]
        and not render["joint_adaptation_used_for_figure4"]
        and set(render["panel_methods"]) == set("ABCDEFG")
        and render["cohort_selection"] == load_json(ROOT/"read_attention/source_data/decision.json")
        and render["cohort_selection_displayed"],
    )
    check(
        "Requested landscape title and illustrative tilted guide",
        "A  Methylation landscape" in svg
        and "tsne-visual-separator" in svg
        and 0 <= render["tsne_separator"]["degrees_from_vertical"] <= 90
        and (PLOT_CALLSET['selected'] or (render['tsne_separator']['degrees_from_vertical']==15 and render['tsne_separator']['known_CNS_outlier']=='LocalStudy20879c1ee3b8323a'))
        and "dashed visual guide" in caption and not render["tsne_separator"]["used_for_classification"],
    )
    if PLOT_CALLSET['selected']:
        guide=render['tsne_separator'];ends=np.array(guide['endpoints_axes_fraction'])
        bounds=render['embedding_axes_bounds'];canvas=render['canvas_inches']
        physical=np.array([bounds[2]*canvas[0],bounds[3]*canvas[1]])
        delta=(np.array(guide['domain_medians_axes_fraction']['CNS'])-np.array(guide['domain_medians_axes_fraction']['blood']))*physical
        line=(ends[1]-ends[0])*physical
        angle=float(np.degrees(np.arctan2(abs(line[0]),abs(line[1]))))
        check('Illustrative guide stays in bounds and perpendicular to displayed medians',
            ((ends>=.05-1e-10)&(ends<=.95+1e-10)).all() and abs(np.dot(delta,line))<1e-8 and np.isclose(angle,guide['degrees_from_vertical'])
            and not guide['geometry_changes_embedding'] and not guide['used_for_classification'])
    check(
        "Joint t-SNE contains exactly the eligible libraries",
        len(render["embedding_points"]) == len(emb)
        and {r["sample"] for r in render["embedding_points"]} == set(emb),
    )
    check("Axes and full identifiers of all plotted libraries", "t-SNE 1" in svg and "t-SNE 2" in svg
          and all("map-label-"+sample in svg for sample in emb))
    svg_ids = {node.get("id"): node for node in svg_root.iter() if node.get("id")}
    for r in render["embedding_points"]:
        sid = r["sample"]
        color = r["color"].lower()
        label = svg_ids["map-label-" + sid].find(svg_ns + "text")
        dot = svg_ids["methylation-tsne-" + sid].find(".//" + svg_ns + "use")
        leader = svg_ids["map-leader-" + sid].find(svg_ns + "path")
        check(
            sid + " has a bold t-SNE label and a matching connector and marker",
            label.text == sid
            and "font-weight: 700" in label.get("style", "")
            and "fill: " + color in label.get("style", "")
            and "fill: " + color in dot.get("style", "")
            and "stroke: " + color in leader.get("style", "")
            and f"stroke-width: {render['typography']['map_leader_width']:g}" in leader.get("style", ""),
        )
        check(
            r["sample"] + " plotted t-SNE coordinates unchanged",
            float(r["x"]) == float(emb[r["sample"]]["x"])
            and float(r["y"]) == float(emb[r["sample"]]["y"]),
        )
    annotation = next(
        r for r in render["embedding_points"] if r["sample"] == "LocalStudy6f449086d666035d"
    )
    onco_context=next(r for r in read_tsv(PLOT_SOURCES['sample_context']) if r['sample']=='LocalStudy6f449086d666035d')
    check(
        "LocalStudy7bc361b8575837af methylation annotation equals its selected MARLIN result",
        annotation["display_group"] == "Acute myeloid leukemia"
        and annotation["classifier"] == "MARLIN"
        and annotation["methylation_class"] == onco_context['top_class']
        and np.isclose(float(annotation["methylation_score"]),float(onco_context['top_score'])),
    )
    check(
        "LocalStudy7bc361b8575837af clinical diagnosis corrected to AML",
        annotation["clinical_group"] == "Acute myeloid leukemia"
        and annotation["annotation_basis"]
        == "User-confirmed AML diagnosis, 2026-11-17",
    )
    check(
        "Classifier annotation not converted to tumor purity",
        "score measures class confidence" in caption and "blast burden were insufficient for quantitative validation" in caption,
    )
    check(
        "Landscape label and export names are current",
        "Joint methylation landscape" not in svg
        and "Joint methylation landscape" not in caption
        and (ROOT / "source_data/figure4_methylation_landscape.tsv").exists()
        and not (ROOT / "source_data/figure4_joint_embedding.tsv").exists(),
    )
    check(
        "One plain-circle t-SNE marker per eligible library",
        len(
            [
                n
                for n in svg_root.iter()
                if (n.get("id") or "").startswith("methylation-tsne-")
            ]
        )
        == len(emb),
    )
    for domain in ["blood", "CNS"]:
        b = render["composition_axes_bounds"][domain + "_broad"]
        f = render["composition_axes_bounds"][domain + "_fine"]
        check(
            domain + " broad/fine regions align by sample index",
            render["broad_orientation"] == "vertical"
            and render["fine_geometry"] == "cell_minibars_with_native_parent_background"
            and b[0] + b[2] < f[0],
        )
    for item in render["embedding_sources"]:
        check(
            "Current plotted embedding source " + item["path"],
            sha(item["path"]) == item["sha256"],
        )
    check(
        "All composition fills are solid",
        render["solid_fills"] and "<pattern" not in svg,
    )
    check(
        "Method comparison and support heatmap moved to supplement",
        "Methods compared on the same" not in svg
        and "Evidence for finer cell types" not in svg,
    )
    check(
        "Separate assessment PDF removed",
        not (ROOT / "Figure_4_method_assessment.pdf").exists(),
    )
    for item in render["composition_sources"]:
        check(
            "Current plotted composition source " + item["path"],
            sha(item["path"]) == item["sha256"],
        )
    from cohort_publication import CNS_PARENT
    selected = load_json(ROOT/"read_attention/source_data/decision.json")
    blood_src = read_tsv(BLOOD_UPDATE/"patient_projections.tsv")
    cns_src = read_tsv(ROOT/"cns_fine/source_data/tian_projections.tsv")
    lineage = collections.defaultdict(float)
    for r in blood_src:lineage[r["sample"],r["broad_lineage"]] += float(r["selected_fraction"])
    raw_cns = {(r["sample"],r["subtype"]):float(r["fraction"]) for r in cns_src if r["assessable"]=="True"}
    for (sid,cell),value in raw_cns.items():lineage[sid,CNS_PARENT[cell]] += value
    plotted = collections.defaultdict(float)
    for row in render["displayed_segments"]:
        plotted[row["sample"],row["level"],row["parent"]] += row["fraction"]
    check("Every selected parent occurs once in each cohort resolution",set(plotted)=={(sid,level,parent) for sid,parent in lineage for level in ["broad","fine"]})
    for (sid,parent),value in lineage.items():
        for level in ("broad","fine"):
            check(sid+" "+parent+" "+level+" equals selected child-state total",np.isclose(plotted[sid,level,parent],value,rtol=0,atol=1e-10))
    palette = read_tsv(BLOOD_UPDATE / "cell_palette.tsv")
    blood_predictions = {(r["sample"], r["cell_type"]): r
                         for r in read_tsv(BLOOD_UPDATE / "patient_projections.tsv")}
    display = load_json(ROOT / "provenance/blood_model_display.json")
    for item in [display["script"], display["acceptance_decision"], display["model_assessment"],
                 display["baseline_implementation"], *display["inputs"], *display["models"],
                 *display["evidence"], *display["outputs"]]:
        check("Blood display provenance " + item["path"], sha(item["path"]) == item["sha256"])
    promoted = display.get("status") in {"benchmark_selected","benchmark_promoted_exploratory"}
    comparison_method = display.get("comparison_export_method", "MEnet_inspired_coverage_flat")
    if promoted:
        from blood_model_selection import validate_display
        check("Promoted candidate passes recorded gates and exact source checks", validate_display(display, blood_predictions))
        check("Development promotion does not claim clinical accuracy",
              display["trained_model_accuracy_gate_passed"] and not display["clinical_cell_percentages_validated"]
              and render["blood_focused_model_promoted"] and render["blood_reference_projections_displayed"])
        fits = {(r["sample"], r["cell_type"]): float(r["fraction"]) for r in read_tsv(BLOOD_UPDATE/"nnls_per_reference_fit.tsv")}
        check("One final bar estimate for every displayed cell", set(fits) == set(blood_predictions))
        for key, row in blood_predictions.items():
            check("Bar matches its final fit " + str(key), np.isclose(float(row["nnls_fraction"]), fits[key], atol=1e-12))
    else:
        check("Current models displayed without claiming a passed accuracy gate",
              display["status"] == "exploratory_display_only"
              and not display["clinical_cell_percentages_validated"]
              and not display["trained_model_accuracy_gate_passed"]
              and render["blood_reference_projections_displayed"]
              and not render["blood_focused_model_promoted"]
              and render["blood_update"]["sha256"] == sha(ROOT / "provenance/blood_model_display.json"))
        candidates = {(r["sample"], r["cell_type"]): r for r in
                      read_tsv(Path(display["experiment"]) / "source_data/patient_candidates.tsv")
                      if r["task"] == "fine" and r["method"] == "coverage_flat"}
        nnls_fits = collections.defaultdict(list)
        for row in read_tsv(BLOOD_UPDATE / "nnls_per_reference_fit.tsv"):
            nnls_fits[row["sample"], row["cell_type"]].append(float(row["fraction"]))
        for key, row in blood_predictions.items():
            check("Exact completed neural projection " + str(key),
                  np.isclose(float(row["neural_fraction"]), float(candidates[key]["percent"])/100, atol=1e-12)
                  and row["neural_supported"] == "False" and row["nnls_supported"] == "False")
            check("NNLS mean of three matched reference fits " + str(key),
                  len(nnls_fits[key]) == 3
                  and np.isclose(float(row["nnls_fraction"]), np.mean(nnls_fits[key]), atol=1e-12))
    for sid in [r["sample"] for r in inventory if r["domain"] == "blood"]:
        for parent in {r["broad_lineage"] for r in palette}:
            members = [r["cell_type"] for r in palette if r["broad_lineage"] == parent]
            value = sum(float(blood_predictions[sid, c]["nnls_fraction"]) for c in members)
            check(sid + " " + parent + " fine parent equals its conditional components",
                  np.isclose(plotted[sid, "fine", parent], value, atol=1e-12))
    check("Both blood resolutions share the selected 17-state prediction",
          render["blood_broad_method"]==selected["blood"]==display["adopted_method"] and render["blood_broad_fine_same_prediction"] and
          all(r["method"]==selected["blood"] and r["atlas"]=="Blood17" for r in render["displayed_segments"] if r["domain"]=="blood"))
    check("Both Tian resolutions share the CNS selection",
          all(r["method"]==selected["CNS"] and r["atlas"]=="Tian7" for r in render["displayed_segments"] if r["domain"]=="CNS"))
    blood = load_json(ROOT / "blood_menet/validation.json")
    check("Donor-separated blood models verified without unsupported promotion",
          blood["status"] == "passed" and not blood["publication_promoted"]
          and (promoted or not render["blood_focused_model_promoted"])
          and render["blood_model_validation"]["sha256"] == sha(ROOT / "blood_menet/validation.json"))
    for candidate in [ROOT / "blood_menet", ROOT / "blood_menet/coarse8"]:
        result = load_json(candidate / "source_data/model_assessment.json")
        check("Failed candidate remains separate " + str(candidate),
              not result["passes_global_synthetic_gates"] and not result["publication_promoted"])
    totals = collections.defaultdict(float)
    for r in render["displayed_segments"]:
        sid = r["sample"]
        totals[sid, r["level"]] += r["fraction"]
        if r["level"] != "fine":
            continue
        if r["domain"] == "blood":
            expected = float(blood_predictions[sid, r["cell_type"]]["nnls_fraction"])
            method = display["display_method"]
            neural_fraction = comparator_value(blood_predictions[sid, r["cell_type"]])
            check("Black comparison point matches its source " + sid + r["cell_type"],
                  np.isclose(r["comparison_fraction"], neural_fraction, atol=1e-12)
                  and r["comparison_method"] == comparison_method
                  and 100*neural_fraction <= r["axis_maximum_percent"])
            check("Conditional blood denominator retained " + sid + r["cell_type"],
                  r["atlas"] == display.get("reference_label", "blood_17states_7studies") and not r["accuracy_validated"])
        else:
            expected = raw_cns[sid, r["cell_type"]]
            method = selected["CNS"]
        check(
            sid + " displayed cell projection matches source " + r["cell_type"],
            np.isclose(r["fraction"], expected, atol=1e-12) and r["method"] == method,
        )
    check(
        "All assessable projections conserve their respective reference denominators",
        set(totals)=={(sid,level) for sid,_ in lineage for level in ("broad","fine")} and all(np.isclose(v, 1, atol=1e-5) for v in totals.values()),
    )
    with (ROOT / "Supplementary_Table_Figure_4.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        csvrows = list(csv.DictReader(f))
    from scipy.stats import t as student_t
    donor_tests = {r["component"]:r for r in csvrows if r["record_type"] == "unpaired_donor_test"}
    donor_values = [r for r in csvrows if r["record_type"] == "donor_fraction"]
    expected_donors = {"LocalStudy060928eb5a618c90","LocalStudyad2047906bf9ee13","LocalStudyba5a4ba21eee0c65","LocalStudy65df3fbdd81bd81a","LocalStudy66703d0c97595303","LocalStudyd8764f3b397d5764","LocalStudya51dbaaebcef1685"}
    expected_donors.update(s for s,r in added.items() if r["specimen_compartment"]=="Peripheral blood" and
                           (r["analysis_role"]=="control" or "leukemia" in r["clinical_diagnosis"].lower()))
    check("Peripheral blood comparison includes all reference states and independent eligible donors",
          len(donor_tests) == 17 and len(donor_values) == len(expected_donors)*17 and {r["sample"] for r in donor_values} == expected_donors)
    influence = [r for r in csvrows if r["record_type"] == "cpg_ablation"]
    attribution = load_json(ROOT / "provenance/peripheral_blood_cpg_influence.json")
    table = ROOT / "source_data/peripheral_blood_cpg_influence.tsv"
    expected_monocytes = {r["sample"]: float(r["percent"]) for r in donor_values if r["component"]=="Monocyte"}
    baseline = attribution["baseline_monocyte_pct"]
    check("CpG ablations reproduce every donor's published monocyte estimate",
          set(baseline)==set(expected_monocytes) and all(abs(x-expected_monocytes[s])<3e-5 for s,x in baseline.items())
          and attribution["table_sha256"]==stamp(table)["sha256"])
    check("CpG ranking is exhaustive within the two-donor-per-group coverage criterion",
          len(influence)==attribution["eligible_cpgs"]==len(read_tsv(table)) and len(influence)>0
          and len({(r["chrom"],r["position_hg38_1based"]) for r in influence})==len(influence)
          and all(r["panel"]=="" and min(int(r["control_donors"]),int(r["leukemia_donors"]))>=2
                  and np.isclose(float(r["influence_pp"]),float(r["full_difference_pp"])-float(r["omitted_difference_pp"]),atol=1e-8)
                  and np.isclose(float(r["full_difference_pp"]),float(donor_tests["Monocyte"]["difference_pp"]))
                  for r in influence)
          and np.all(np.diff([float(r["absolute_influence_pp"]) for r in influence])<=1e-11))
    check("The pooled peripheral-blood leukemia contrast is supplementary only",
          len(donor_tests)==17 and all(r["panel"]=="" for r in [*donor_tests.values(),*donor_values]))
    if "LocalStudyd4d18d1dae85e9f0" in application:
        leukemia=added["LocalStudyd4d18d1dae85e9f0"]
        check("LocalStudyd4d18d1dae85e9f0 is marrow ALL in the blood model, outside the peripheral-blood donor test",
              leukemia["clinical_diagnosis"]=="Acute lymphoblastic leukemia"
              and leukemia["specimen_compartment"]=="Bone marrow" and leukemia["domain"]=="blood"
              and "LocalStudyd4d18d1dae85e9f0" not in {r["sample"] for r in donor_values}
              and "LocalStudyd4d18d1dae85e9f0 (C3) has acute lymphoblastic leukemia (ALL)" in caption)
    for cell, result in donor_tests.items():
        groups = [np.array([float(r["percent"]) for r in donor_values if r["comparison_group"] == group
                            and r["component"] == cell]) for group in ("control", "leukemia")]
        control, leukemia = groups
        df = len(control) + len(leukemia) - 2
        variance = sum((len(v)-1)*v.var(ddof=1) for v in groups)/df
        se = np.sqrt(variance*(1/len(control)+1/len(leukemia)))
        delta = leukemia.mean()-control.mean()
        margin = student_t.ppf(.975,df)*se
        actual = [float(result[k]) for k in ("difference_pp","ci95_low_pp","ci95_high_pp","raw_p_value")]
        check("Raw independent pooled-variance contrast for "+cell,
              np.allclose(actual, [delta,delta-margin,delta+margin,2*student_t.sf(abs(delta/se),df)])
              and all(np.isclose(float(r["fraction"]), float(blood_predictions[r["sample"],cell]["selected_fraction"]))
                      for r in donor_values if r["component"] == cell))
    all_values=[r for r in csvrows if r["record_type"]=="all_donor_fraction"]
    all_test={r["component"]:r for r in csvrows if r["record_type"]=="all_unpaired_test"}
    pb_test={r["component"]:r for r in csvrows if r["record_type"]=="all_peripheral_blood_sensitivity"}
    all_cpg=[r for r in csvrows if r["record_type"]=="all_cpg_ablation"]
    expected_all={r["sample"] for r in published_libraries if r["domain"]=="blood" and r["analysis_role"]=="tumor"
                  and "acute lymphoblastic leukemia" in r["clinical_diagnosis"].casefold()}
    ctrl={r["sample"] for r in donor_values if r["comparison_group"]=="control"}
    check("All molecularly assessable clinically diagnosed ALL cases and the original controls",
          {r["sample"] for r in all_values if r["comparison_group"]=="ALL"}==expected_all and
          {r["sample"] for r in all_values if r["comparison_group"]=="control"}==ctrl
          and len(all_values)==len(all_test)*(len(expected_all)+len(ctrl)) and len(all_test)==17)
    targets=render["all_comparison_targets"]
    all_ranked=sorted((c for c,r in all_test.items() if np.isfinite(float(r["raw_p_value"]))),
                      key=lambda c:(float(all_test[c]["raw_p_value"]),c))
    retained={c for c in all_ranked if float(all_test[c]["raw_p_value"])<.05} | {"Monocyte"}
    next_type=next((c for c in all_ranked if c not in retained),None)
    expect=[c for c in all_ranked if c in retained or c==next_type]
    check("Panel G includes all nominal differences, monocytes, and the next lowest raw P",targets==expect)
    order={c:i for i,c in enumerate(expect,1)}
    check("Only plotted ALL observations and tests have panel G and a display position",
          all(r["panel"]==("G" if r["component"] in order else "") and
              r["plot_order"]==str(order.get(r["component"],"")) for r in [*all_values,*all_test.values()])
          and all(r["panel"]=="" and not r["plot_order"] for r in pb_test.values())
          and all(r["panel"]=="G" and int(r["plot_order"])==order[r["component"]] for r in all_cpg))
    with (PAPER/"Supplementary_Tables/Supp_Table4.csv").open(encoding="utf-8-sig",newline="") as stream:
        source_rows=list(csv.DictReader(stream))
    table_tests=[r for r in source_rows if r["section"]=="donor_tests"]
    plotted_tests=[r for r in table_tests if r["figure_panel"]=="G"]
    check("Table 4 donor comparisons open with the plotted ALL tests, in left-to-right order",
          table_tests[:len(targets)]==plotted_tests and [r["cell_type"] for r in plotted_tests]==targets and
          all(int(r["plot_order"])==i and np.isclose(float(r["raw_p_value"]),float(all_test[r["cell_type"]]["raw_p_value"]))
              for i,r in enumerate(plotted_tests,1)))
    clips=load_json(ROOT/"provenance/subpanels.json")["panels"]
    boxes={p["panel"]:p["source_boxes_pt"][0] for p in clips}
    check("ALL comparisons occupy the final row",
          set(boxes)==set("ABCDEFG") and boxes["G"][0]==boxes["F"][0] and boxes["G"][2]==boxes["F"][2]
          and boxes["G"][1]==boxes["F"][3]
          and set(p.name for p in (ROOT/"subpanels").glob("Figure_4_*"))==
              {f"Figure_4_{letter}.{ext}" for letter in boxes for ext in ("png","pdf")}
          and not any(k in svg_ids for k in ("blood-donor-heading","blood-donor-monocyte-bars","blood-cpg-heading","all-cpg-heading")))
    panel_text=subprocess.check_output(["pdftotext","-layout",str(ROOT/"subpanels/Figure_4_G.pdf"),"-"],text=True)
    check("Standalone G gives the ALL comparison and each displayed raw P",
          panel_text.lstrip().startswith("G ") and "Acute lymphoblastic leukemia" in panel_text
          and "Monocyte" in panel_text and "AML" not in panel_text
          and all(f"{float(all_test[c]['raw_p_value']):.5f}" in panel_text for c in targets))
    visual_order=[]
    for cell in targets:
        slug=cell.replace(" ","-").replace("/","-")
        label=svg_ids["all-label-"+slug].find(svg_ns+"text")
        p_label=svg_ids["all-p-"+slug].find(svg_ns+"text")
        visual_order.append((round(float(label.get("y")),2),float(label.get("x")),cell))
        check("Printed P belongs to the correct ALL chart for "+cell,
              p_label.text==f"Raw p = {float(all_test[cell]['raw_p_value']):.5f}"
              and abs(float(p_label.get("x"))-float(label.get("x")))<12)
    check("Printed charts run left to right in increasing raw P",
          [c for _,_,c in sorted(visual_order)]==expect and len({y for y,_,_ in visual_order})==(len(targets)+6)//7)
    # The source files retain every deletion. Only the top genic sites appear in the manuscript.
    numbered=[r for r in source_rows if r["section"]=="leading_cpgs"]
    check("Table 4 includes the five leading genic sites per plotted contrast in order",
          [r["cell_type"] for r in numbered]==[cell for cell in targets for _ in range(5)])
    for panel,cell,source in [("G",cell,[r for r in all_cpg if r["component"]==cell]) for cell in targets]+[("","Monocyte",influence)]:
        original = read_tsv(ROOT/"source_data"/("all_vs_controls_cpg_influence.tsv" if panel else "peripheral_blood_cpg_influence.tsv"))
        ranked = sorted((r for r in original if r.get("cell_type","Monocyte")==cell), key=lambda r: -float(r["absolute_influence_pp"]))
        def same(a,b):
            return (len(a)==len(b) and all([r[k] for r in a]==[r[k] for r in b] for k in ("chrom","position_hg38_1based","genes"))
                    and all(np.allclose([float(r[k]) for r in a],[float(r[k]) for r in b],rtol=1e-12,atol=1e-12)
                            for k in ("full_difference_pp","omitted_difference_pp","influence_pp","absolute_influence_pp")))
        check(f"All site-level deletion effects match the analytical inputs for {panel} {cell}",same(ranked,source))
        if panel:
            shown=[r for r in numbered if r["cell_type"]==cell]
            check(f"Table 4 reproduces signed deletion effects and ranks for {cell}",
                  same(shown,[r for r in ranked if r["genes"]][:5]) and [int(r["gene_overlap_rank"]) for r in shown]==[1,2,3,4,5])
    verify_donor_plots(svg_ids,render,all_values,check)
    check("The donor rankings appear only in Supplementary Table 4",
          not any(r["record_type"]=="b_lineage_score" for r in csvrows) and
          not any(k.startswith("b-score-") for k in svg_ids) and "Supplementary Table 4" in caption)
    check("Clinical scores do not change the fitted composition",
          display["adopted_method"]=="encoder_BRM_consensus")
    all_attr=load_json(ROOT/"provenance/all_vs_controls_cpg_influence.json")
    check("ALL CpG receipt covers the distinct cohort",set(all_attr["targets"])==set(render["all_comparison_targets"])
          and all_attr["table_sha256"]==sha(ROOT/"source_data/all_vs_controls_cpg_influence.tsv"))
    check("Each selected ALL comparison has one labeled chart",
          {k for k in svg_ids if k.startswith("all-bars-")}==
          {"all-bars-"+c.replace(" ","-").replace("/","-") for c in targets})
    from scipy.stats import ttest_ind
    for cell,result in all_test.items():
        relevant=[r for r in all_values if r["component"]==cell]
        for table,values in ((all_test,relevant),(pb_test,[r for r in relevant if r["comparison_specimen_compartment"].casefold()=="peripheral blood"])):
            case,control=([float(r["percent"]) for r in values if r["comparison_group"]==g] for g in ("ALL","control"))
            stat=ttest_ind(case,control,equal_var=True);ci=stat.confidence_interval();out=table[cell]
            check("ALL independent Student test for "+cell+" n="+str(len(case)),
                  np.allclose([float(out[k]) for k in ("difference_pp","raw_p_value","ci95_low_pp","ci95_high_pp")],
                              [np.mean(case)-np.mean(control),stat.pvalue,ci.low,ci.high]))
        if cell in render["all_comparison_targets"]:
            sites=[r for r in all_cpg if r["component"]==cell]
            base_expected={r["sample"]:float(r["percent"]) for r in relevant}
            check("Independent ALL CpG replay, ranking and presentation for "+cell,
                  len(sites)==all_attr["eligible_cpgs"] and all(abs(base_expected[s]-v)<3e-5 for s,v in all_attr["baseline_pct_by_cell_type"][cell].items())
                  and all(min(int(r["control_donors"]),int(r["all_donors"]))>=2 and np.isclose(float(r["full_difference_pp"]),float(result["difference_pp"])) and
                          np.isclose(float(r["full_difference_pp"])-float(r["omitted_difference_pp"]),float(r["influence_pp"]),atol=1e-8) for r in sites)
                  and np.all(np.diff([float(r["absolute_influence_pp"]) for r in sites])<=1e-11))
    csvsegments = [r for r in csvrows if r["record_type"] == "composition_segment"]
    expected = {
        (r["sample"], r["domain"], r["level"], r["cell_type"]): r
        for r in render["displayed_segments"]
    }
    panelmap = {
        "B": ("blood", "broad"),
        "C": ("blood", "fine"),
        "D": ("CNS", "broad"),
        "E": ("CNS", "fine"),
    }
    check(
        "CSV includes every plotted segment exactly once",
        len(csvsegments) == len(expected)
        and len({(r["sample"], r["panel"], r["component"]) for r in csvsegments})
        == len(expected),
    )
    for r in csvsegments:
        domain, level = panelmap[r["panel"]]
        e = expected[r["sample"], domain, level, r["component"]]
        check(
            "CSV fraction and plotted interval " + r["sample"] + r["component"],
            np.isclose(float(r["fraction"]), e["fraction"], atol=1e-12)
            and np.isclose(
                float(r["segment_start_percent"]), 100 * e["left"], atol=1e-10
            )
            and np.isclose(
                float(r["segment_end_percent"]),
                100 * (e["left"] + e["fraction"]),
                atol=1e-10,
            )
            and r["color"] == e["color"],
        )
    points = [r for r in csvrows if r["record_type"] == "comparison_point"]
    check("Every comparison point is exported once",
          len(points) == len({(r["sample"], r["component"]) for r in points}) == len(blood_predictions))
    if display.get("kind") in ("blood_strategy_benchmark_v1","cohort_method_selection"):
        from blood_strategy_publication import frozen_incumbent
        historical_run=Path(display.get("historical_run",display["experiment"]))
        previous_run = historical_run / "publication/incumbent"
        _, previous_rows, _ = frozen_incumbent(historical_run)
        from cohort_publication import comparison_rows
        previous_rows=comparison_rows(blood_predictions.values(),previous_rows)
        previous_display = load_json(previous_run / "blood_model_display.json")
        check("Previous NNLS points retain the source, coverage and reference of the original fits",
              all(r["source_table"] == blood_predictions[r["sample"],r["component"]].get("comparison_source_table",(previous_run / "patient_projections.tsv").relative_to(PAPER).as_posix())
                  and r["reference"] == previous_display.get("reference_label", "blood_17states_7studies")
                  and all(r[field] == previous_rows[r["sample"], r["component"]][field]
                          for field in ("observed_regions_min", "observed_CpGs_min"))
                  and np.isclose(float(r["reference_fit_min"]), float(previous_rows[r["sample"], r["component"]]["nnls_reference_fit_min"]), rtol=0, atol=1e-12)
                  and np.isclose(float(r["reference_fit_max"]), float(previous_rows[r["sample"], r["component"]]["nnls_reference_fit_max"]), rtol=0, atol=1e-12)
                  for r in points))
    for r in points:
        source = blood_predictions[r["sample"], r["component"]]
        check("CSV comparator is an unvalidated conditional prediction " + r["sample"] + r["component"],
              r["panel"] == "C" and r["method"] == comparison_method
              and np.isclose(float(r["fraction"]), comparator_value(source), atol=1e-12)
              and r["denominator"] == source["denominator"] and r["accuracy_validated"] == "False")
    check("SVG contains one NNLS comparison marker per blood sample and cell type",
          sum((n.get("id") or "").startswith("blood-neural-point-") for n in svg_root.iter()) == len(blood_predictions))
    check(
        "CSV preserves clinical AML correction",
        all(
            r["clinical_diagnosis"] == "Acute myeloid leukemia"
            for r in csvrows
            if r["sample"] == "LocalStudy6f449086d666035d"
        ),
    )
    check(
        "CSV retains 18 embedding points and all nine unavailable glyph records",
        sum(r["record_type"] == "embedding_point" for r in csvrows) == len(emb)
        and sum(
            r["record_type"] == "unavailable_estimate"
            and r["sample"] == "LocalStudy82fd026e552a04d5"
            and r["fraction"] == "NA"
            for r in csvrows
        )
        == 9,
    )
    check(
        "CSV specimen counts sum to the plotted library count",
        sum(
            int(r["specimen_library_count"])
            for r in csvrows
            if r["record_type"] == "specimen_count"
        )
        == len(emb),
    )
    source_specimens = {r["sample"]: r["specimen_compartment"] for r in read_tsv(PLOT_SOURCES["library_inventory"])}
    corrected = {sid: ("CNS tissue" if sid == "LocalStudya2d6a6a8276176f8" else
                       "Bone marrow" if raw in {"Bone marrow", "Peripheral blood / bone marrow"} else
                       "Blood" if raw == "Peripheral blood" or sid in {"LocalStudyba5a4ba21eee0c65","LocalStudy65df3fbdd81bd81a"} else raw)
                 for sid, raw in source_specimens.items()}
    counts = collections.Counter(corrected[sid] for sid in emb)
    marrow_ids = {"LocalLocal2a9e7f04d339fba9","LocalStudy581b0c2270ee518b","LocalStudy3298ea3d4d3e2f97","LocalStudya5b177f093cfd0fa","LocalStudy6f449086d666035d"}
    marrow_ids.update(s for s,r in added.items() if r["specimen_compartment"]=="Bone marrow")
    check("Figure 4 specimen classification reaches every library row, including both marrow source categories",
          all(r["specimen"] == corrected[r["sample"]] and r["source_specimen_compartment"] == source_specimens[r["sample"]]
              for r in csvrows if r["sample"] not in ("","NA"))
          and {sid for sid, label in corrected.items() if label == "Bone marrow"} == marrow_ids)
    check("The three corrected specimen counts agree between the map and the source table",
          render["plotted_specimen_counts"] == counts and collections.Counter(corrected[s] for s in emb if s not in application)=={"Bone marrow":5,"CNS tissue":6,"Blood":7}
          and {r["component"]:int(r["specimen_library_count"]) for r in csvrows if r["record_type"]=="specimen_count"} == counts
          and all(r["specimen"]==corrected[r["sample"]] for r in render["embedding_points"]))
    specimen_colors = {row["component"]: row["color"].lower() for row in csvrows if row["record_type"] == "specimen_count"}
    for name, color in specimen_colors.items():
        bar = svg_ids["specimen-bar-" + name.lower().replace(" ", "-")].find(svg_ns + "path")
        check(name + " specimen bar matches its exported color", bar is not None and "fill: " + color in bar.get("style", ""))
    check("All specimen counts share one bar color", len(set(specimen_colors.values())) == 1)
    sizes = {node.text: float(re.search(r"font-size: ([0-9.]+)px", node.get("style", ""))[1])
             for node in svg_ids["specimen-library-counts"].iter(svg_ns + "text")}
    check("Specimen names, counts, heading and axis label have the enlarged sizes",
          all(sizes.get(name, 0) >= 18 for name in counts)
          and all(sizes.get(str(value), 0) >= 20 for value in counts.values())
          and sizes.get("Libraries", 0) >= 19 and sizes.get("Specimen", 0) >= 22)
    check("Investigator-confirmed blood and tumor tissue labels preserve the original records",
          {s for s in corrected if source_specimens[s]=="Unrecorded" and corrected[s]=="Blood"}=={"LocalStudyba5a4ba21eee0c65","LocalStudy65df3fbdd81bd81a"}
          and {r["atlas"] for r in read_tsv(ROOT/"read_attention/source_data/cohort_assignments.tsv") if r["sample"]=="LocalStudya2d6a6a8276176f8"}=={"Tian7","Zhou38"}
          and "LocalStudya2d6a6a8276176f8 is investigator-confirmed CNS tumor tissue" in caption
          and corrected["LocalStudya2d6a6a8276176f8"] == "CNS tissue"
          and load_json(ROOT / "source_data/LocalStudyd3ccfdd7cbda6efe_2_assays.json")["plot_specimen"] == corrected["LocalStudya2d6a6a8276176f8"])
    check("Panel F spans the cohort without a separate case inset",
          render["cns_subtype_axes_bounds"][2] >= .85
          and "cns-subtype-LocalStudya2d6a6a8276176f8-c0-b16" in svg_ids
          and {"case-tian", "case-zhou", "case-microglia"}.isdisjoint(svg_ids)
          and "Cultured cells" not in caption and "inset" not in caption.lower())
    adult_decision = load_json(ADULT_BENCHMARK / "decision.json")
    adult_assets = [adult_decision[k] for k in ("rule", "frozen_models", "evaluator")] + adult_decision["outputs"]
    check("The adult reference follow-up links to the verified paired blood comparison and its decision",
          all(sha(entry["path"]) == entry["sha256"] for entry in adult_assets)
          and adult_decision["promote"] == all(adult_decision["gates"].values())
          and "blood_strategies/adult_bulk_vae/README.txt" in (ROOT / "index.html").read_text()
          and (ADULT_BENCHMARK.parent / "README.txt").is_file())
    transfer = load_json(ADULT_BENCHMARK / "adult_source_transfer.json")
    upstream = load_json(ADULT_BENCHMARK / "upstream_methylvi/completed.json")
    protocol = load_json(upstream["protocol"]["path"])
    additional_assets = ([transfer["script"], transfer["reference_inventory"], *transfer["outputs"]]
                         + [upstream["protocol"], upstream["score_file"], protocol["script"], *upstream["partitions"]])
    check("The independent adult reference transfers and released MethylVI evaluation verify",
          all(sha(entry["path"]) == entry["sha256"] for entry in additional_assets)
          and len(upstream["partitions"]) == 4 and protocol["dependencies"]["scvi-tools"] == "1.4.2"
          and {r["target"] for r in read_tsv(ADULT_BENCHMARK / "adult_source_transfer.tsv")} ==
              {"Basophil", "Eosinophil", "Erythroid progenitor"})
    cns_report=load_json(ROOT/"cns_fine/validation.json")
    fine={(r["sample"],r["subtype"]):r for r in read_tsv(ROOT/"cns_fine/source_data/clinical_projections.tsv")}
    export={(r["sample"],r["reference_subtype_id"]):r for r in csvrows if r["panel"]=="F"}
    xids={n.get("id") for n in svg_root.iter() if (n.get("id") or "").startswith("cns-subtype-")}
    cns_sources={r["sample"]:r.get("analysis_modbam",r["bam"]) for r in read_tsv(PLOT_SOURCES["library_inventory"]) if r["domain"]=="CNS"}
    # GRCh38, NCBI Gene 199. pysam uses zero-based, half-open intervals.
    with pysam.AlignmentFile(cns_sources["LocalStudya2d6a6a8276176f8"], "rb") as bam:
        aif1_reads = sum(1 for _ in bam.fetch("chr6", 31615233, 31617015))
    check("LocalStudya2d6a6a8276176f8 has no alignment overlapping AIF1 (chr6:31615234-31617015)", aif1_reads == 0)
    check("Each CNS library has 38 plotted cells and matched source-table records",
          len(fine)==len(cns_sources)*38 and len(export)==len(cns_sources)*38 and set(fine)==set(export)
          and xids=={f"cns-subtype-{sid}-{sub}" for sid,sub in fine}
          and all(fine[key]["analysis_modbam"]==cns_sources[key[0]] for key in fine))
    check("Fine CNS callset, sources, code, table and extracted evidence verify",
          cns_report["caller"]==PLOT_CALLSET["caller_label"]
          and sha(ROOT/"cns_fine/validation.json")==render["cns_subtype_analysis"]["sha256"]
          and all(sha(r["path"])==r["sha256"] for r in [cns_report[k] for k in ("table","atlas","taxonomy","policy","script","source","native_extractor")]+cns_report["extractions"]+cns_report["other_outputs"]+cns_report["tian_extractions"])
          and all(sha(r["output"]["path"])==r["output"]["sha256"] for r in [load_json(x["path"]) for x in cns_report["extractions"]]))
    for sid in cns_sources:
        block=[r for (sample,sub),r in fine.items() if sample==sid]
        enough=(int(block[0]["observed_cpgs"])>=50 and int(block[0]["informative_reads"])>=100 and int(block[0]["confident_calls"])>=200 and int(block[0]["contrast_rank"])==37)
        check("Fine CNS eligibility and denominator for "+sid,
              len(block)==38 and all((r["assessable"]=="True")==enough for r in block)
              and (np.isclose(sum(float(r["fraction"]) for r in block),1,atol=1e-8) if enough
                   else all(r["fraction"]==r["lower90"]==r["upper90"]=="" for r in block)))
        for r in block:
            plotted=export[sid,r["subtype"]]
            check("Published fine CNS result "+sid+" "+r["subtype"],
                  plotted["component"]==r["cell_type"] and plotted["fraction"]==(r["fraction"] or "NA")
                  and plotted["lower90"]==(r["lower90"] or "NA") and plotted["upper90"]==(r["upper90"] or "NA")
                  and plotted["numerically_stable"]==r["numerically_stable"]
                  and plotted["positive_recovery_p90_error"]==(r["positive_recovery_p90_error"] or "NA")
                  and (not enough or (int(r["positive_recovery_cases"])==28 and (r["numerically_stable"]=="True")==
                       (float(r["upper90"])-float(r["lower90"])<=.3 and float(r["positive_recovery_p90_error"])<=.2)))
                  and plotted["method"]==selected["CNS"]==r["method"]
                  and plotted["accuracy_validated"]=="False"
                  and (0<=float(r["lower90"])<=float(r["upper90"])<=1.00000001 if enough else plotted["display_status"]=="insufficient coverage"))
    from matplotlib.colors import PowerNorm, to_hex
    from cns_subtype_panel import fraction_palette
    palette_f=fraction_palette()
    norm=PowerNorm(.55,vmin=0,vmax=100)
    shapes={n.get("id"):n for n in svg_root.iter() if n.get("id")}
    flags={"cns-flag-"+s+"-"+c for (s,c),r in fine.items() if r["assessable"]=="True" and r["numerically_stable"]!="True"}
    def expected_color(r):
        return to_hex(palette_f(norm(100*float(r["fraction"])))) if r["assessable"]=="True" else "#d5dbdf"
    check("Every Zhou state has the plotted fraction color, missing shade and uncertainty marker",
          all("fill: "+expected_color(r) in shapes["cns-subtype-"+sample+"-"+cell].find(svg_ns+"path").get("style","")
              for (sample,cell),r in fine.items()) and flags=={k for k in shapes if k.startswith("cns-flag-")}
          and to_hex(palette_f(0.))=="#fbfbff" and "Turbo" in caption)
    expected_labels={}
    for (sample,cell),r in fine.items():
        if r["assessable"]!="True":
            continue
        pct=100*float(r["fraction"])
        label="<0.1%" if 0<pct<.1 else f"{round(pct,1):g}%"
        expected_labels[f"cns-percent-{sample}-{cell}"]=label
    printed={k:n.find(svg_ns+"text") for k,n in shapes.items() if k.startswith("cns-percent-")}
    check("Each assessable CNS box displays its source percentage and missing boxes have no numeric labels",
          set(printed)==set(expected_labels) and all(t is not None and "".join(t.itertext()).strip()==expected_labels[k]
          for k,t in printed.items()) and "Positive values below 0.1%" in caption)
    titles = [
        n for n in svg_root.iter() if (n.get("id") or "").startswith("cell-title-")
    ]
    check(
        "Twenty-four colored cell-title mini-plots",
        render["cell_title_colors"] and len(titles) == 24,
    )
    check(
        "Legacy stacked-cell frames removed",
        not render["blood_fine_dashed_broad_outlines"]
        and "broad-block-LocalStudy6f449086d666035d-" not in svg,
    )
    for sid in ("LocalStudy6f449086d666035d", "LocalLocal2a9e7f04d339fba9"):
        ticks = [node for key, group in svg_ids.items() if key.startswith("xtick_")
                 for node in group.iter(svg_ns + "text") if node.text == sid]
        check(sid + " uses regular weight on the blood axis", len(ticks) == 1
              and not re.search(r"font-weight:\s*(?:bold|700)", ticks[0].get("style", "")))
    check("Blood panel title and CNS flag legend", "Exploratory blood" not in svg and "Blood cell-type projections" in svg
          and "Wide read-bootstrap" not in svg and "upper-right dot marks a 90%" in caption)
    for r in render["displayed_segments"]:
        peers = [
            v
            for v in render["displayed_segments"]
            if v["sample"] == r["sample"]
            and v["level"] == r["level"]
            and v["parent"] == r["parent"]
        ]
        mass = sum(v["fraction"] for v in peers)
        check(
            "Native parent backdrop " + r["sample"] + r["cell_type"],
            np.isclose(mass, r["parent_fraction"], atol=1e-12),
        )
        if mass > 1e-12:
            check(
                "Within-parent ratio " + r["sample"] + r["cell_type"],
                np.isclose(
                    100 * r["fraction"] / mass, r["within_parent_percent"], atol=1e-9
                ),
            )
    for r in csvsegments:
        domain, level = panelmap[r["panel"]]
        e = expected[r["sample"], domain, level, r["component"]]
        check(
            "CSV native parent and displayed height " + r["sample"] + r["component"],
            np.isclose(float(r["native_parent_fraction"]), e["parent_fraction"])
            and np.isclose(float(r["displayed_percent"]), 100 * e["fraction"])
            and r["plot_geometry"] == e["plot_geometry"]
            and np.isclose(float(r["axis_maximum_percent"]), e["axis_maximum_percent"]),
        )
    check("Joint reference estimates are not promoted into principal estimates",
          not render["joint_model_promoted"] and not render["joint_adaptation_used_for_figure4"])

    check(
        "No numeric composition plotted for sparse LocalStudy82fd026e552a04d5",
        not any(r["sample"] == "LocalStudy82fd026e552a04d5" for r in render["displayed_segments"]),
    )
    check(
        "All sample codes visible in figure", all(r["sample"] in svg for r in inventory)
    )
    check("No footnote symbols in figure", not any(c in svg for c in ["†", "‡", "§"]))
    check(
        "Interpretation and missing LocalStudy8568ff4197173d34 in separate legend",
        all(
            s in caption
            for s in [
                "LocalStudy0d60789243b80253",
                "Matched measurements of cell composition, purity and blast burden were insufficient for quantitative validation",
                "seven Tian cell-type profiles",
                "same registry patient",
            ]
        ),
    )
    check(
        "No invented tumor-purity output",
        not load_json(ROOT / "provenance/summary.json")["tumor_purity_estimated"],
    )
    for baseline in sorted((PAPER / "Supp3/raw_data/nanomix_baseline").glob("*.tsv")):
        check(
            "MEnet comparison uses current Nanomix baseline " + baseline.name,
            sha(baseline) == sha(ROOT / "source_data" / baseline.name),
        )
    comparison = load_json(ROOT / "provenance/menet_comparison.json")
    for item in [
        comparison["script"],
        comparison["assessment"],
        comparison["shared_stability"],
    ]:
        check(
            "MEnet comparison provenance " + item["path"],
            sha(item["path"]) == item["sha256"],
        )
    for pair in comparison["files"]:
        check(
            "MEnet published table " + pair["output"]["path"],
            sha(pair["source"]["path"])
            == pair["source"]["sha256"]
            == sha(pair["output"]["path"])
            == pair["output"]["sha256"],
        )
    check(
        "MEnet comparison rendering uses current tables",
        render["comparison_source"]["sha256"]
        == sha(ROOT / "source_data/menet_comparison.tsv")
        and render["shared_lineage_source"]["sha256"]
        == sha(ROOT / "source_data/menet_shared_lineage_downsampling.tsv")
        and render["comparison_provenance"]["sha256"]
        == sha(ROOT / "provenance/menet_comparison.json"),
    )
    menet = read_tsv(ROOT / "source_data/menet_comparison.tsv")
    check(
        "All 19 MEnet assessments reach Figure 4",
        len(menet) == 19 and {r["sample"] for r in menet} == set(by),
    )
    check(
        "Published MEnet retained in sources and retrained model explicitly exploratory",
        not render["menet_detail_displayed"]
        and render["menet_display_status"] == "published39_retained_in_source_tables"
        and (render["retrained_menet_inspired_comparator_displayed"] if not promoted else (render.get("neural_weighted_nnls_comparator_displayed", False) or render.get("autoencoder_selected_nnls_displayed", False) or render.get("cohort_selection_displayed", False)))
        and all(r["menet_detail_display_eligible"] == "False" for r in menet),
    )
    check(
        "Comparison preserves imputation and accuracy limitations in legend",
        all(
            s in caption
            for s in [
                "70,339",
                "imputed features",
                "normal references",
                "Matched measurements of cell composition, purity and blast burden were insufficient for quantitative validation",
                "Supplementary Figure 3",
            ]
        ),
    )
    comparison = ROOT / "read_attention/source_data"
    published = load_json(comparison / "decision.json")
    import cohort_publication as cohorts
    route_rows = read_tsv(comparison / "cohort_assignments.tsv")
    n_samples = len({r['sample'] for r in route_rows})
    tally = collections.Counter(r['atlas'] for r in route_rows)
    check("The panel A legend identifies the measured input, library count and cohort routing",
          f"{len(emb)} of {n_samples} bulk Oxford Nanopore libraries" in caption and '5mC + 5hmC' in caption and 'clinical-methylation-input' not in shapes
          and 'clinical-method-routing' not in shapes
          and f"{tally['Blood17']} libraries in the blood cohort" in caption
          and f"of {tally['Tian7']} CNS libraries" in caption
          and all(cohorts.LABELS[published[k]] in caption for k in ('blood','CNS'))
          and 'Supplementary Figure 3A' in caption)
    from clinical_overlay import verified_points
    clinical = verified_points(blood_predictions)
    check("Only verified clinical points are displayed",
          {n.get("id") for n in svg_root.iter() if n.get("id","").startswith("blood-clinical-point-")}==
          {"blood-clinical-point-"+s+"-"+c.replace(" ","-") for s,c in clinical}
          and render["matched_clinical_points"]==len(clinical))
    keys = [n for n in svg_root.iter() if n.get('id', '').startswith('blood-projection-key-')]
    labels = [''.join(n.itertext()).strip() for n in keys]
    expected_estimate = ("50:50 consensus (mean of encoder–decoder and Bayesian read mixture estimates)"
                         if published["blood"] == "encoder_BRM_consensus" else cohorts.LABELS[published["blood"]])
    check("The panel C key reads parent, defined selected estimate and NNLS from left to right",
          [n.get('id') for n in keys] == ['blood-projection-key-' + k for k in ('parent','estimate','comparison')]+(['blood-projection-key-clinical'] if clinical else [])
          and labels == ["Parent (lineage total)", expected_estimate, "NNLS"]+(["Matched clinical estimate"] if clinical else []))
    study = next(row for row in read_tsv(comparison / "performance.tsv")
                 if row["panel"] == "Blood · 17 states" and row["method"] == published["blood"]
                 and row["partition"] == "GSE35069_independent_study")
    check("The main figure names the model selected by the extended held-out comparison",
          load_json(ROOT / "provenance/blood_model_display.json")["adopted_method"] == published["blood"]
          and not published["clinical_ground_truth"]
          and len(render["heldout_method_comparison"]) == 2
          and all(sha(item["path"]) == item["sha256"] for item in render["heldout_method_comparison"])
          and f"macro F1 {float(study['macro_f1']):.3f}" in caption
          and f"{float(study['mean_TV_pp']):.2f} percentage points" in caption)
    sup = load_json(PAPER / "Supp3/provenance/validation.json")
    check(
        "Supplementary Figure 3 scientific validation passed",
        sup["status"] == "passed" and not sup["biological_accuracy_validated"],
    )
    subprocess.run(
        [sys.executable, str(PAPER / "Supp3/scripts/07_validate.py"), "--science-only"],
        check=True,
    )
    bbox = ROOT / "cache/figure4_text_bbox.html"
    subprocess.run(
        ["pdftotext", "-bbox", str(ROOT / "Figure_4.pdf"), str(bbox)], check=True
    )
    ns = "{http://www.w3.org/1999/xhtml}"
    outside = []
    pdf_text=ET.parse(bbox).getroot()
    for p in pdf_text.iter(ns + "page"):
        for w in p.iter(ns + "word"):
            if (
                float(w.get("xMin")) < 0
                or float(w.get("yMin")) < 0
                or float(w.get("xMax")) > float(p.get("width"))
                or float(w.get("yMax")) > float(p.get("height"))
            ):
                outside.append(w.text)
    check("PDF text within page", not outside)
    percent_words=[(w.text,*(float(w.get(k)) for k in ("xMin","yMin","xMax","yMax")))
                   for w in pdf_text.iter(ns+"word") if (w.text or "").endswith("%")]
    for label_id,expected in expected_labels.items():
        identity=label_id.removeprefix("cns-percent-")
        tile=shapes["cns-subtype-"+identity].find(svg_ns+"path")
        coords=np.array(re.findall(r"[-+]?[\d.]+(?:e[-+]?\d+)?",tile.get("d")),float).reshape(-1,2)
        left,top=coords.min(axis=0)
        right,bottom=coords.max(axis=0)
        words=[w for w in percent_words if left<(w[1]+w[3])/2<right and top<(w[2]+w[4])/2<bottom]
        check("Printed CNS percentage fits inside its box "+identity,len(words)==1 and words[0][0]==expected
              and left<words[0][1]<words[0][3]<right and top<words[0][2]<words[0][4]<bottom)
        flag=shapes.get("cns-flag-"+identity)
        if flag is not None:
            point=flag.find(".//"+svg_ns+"use")
            x,y=float(point.get("x")),float(point.get("y"))
            # The dot radius plus half of its white outline is 1.54 PDF points.
            check("Uncertainty dot clears its printed percentage "+identity,
                  (left+right)/2<x<right-1.54 and top+1.54<y<words[0][2]-1.54)
    testlog = (ROOT / "logs/scientific_tests.log").read_text()
    unit_count = int(re.search(r"Ran (\d+) tests", testlog)[1])
    check("Scientific unit/integration tests passed", "\nOK\n" in testlog)
    result = dict(
        status="passed",
        completed_at=now(),
        checks=len(checks),
        results=checks,
        scientific_files=[stamp(p) for p in science_paths()],
        script=stamp(__file__),
        build_command="bash Fig4/make_figure4.sh",
        figure="Fig4",
        scientific_unit_tests=unit_count,
        synthetic_noise_diagnostic={
            "maximum_absolute_error": max(
                float(r["maximum_absolute_error"]) for r in sim
            ),
            "all_noisy_estimates_within_5_percentage_points": all(
                float(r["maximum_absolute_error"]) < 0.05 for r in sim
            ),
            "interpretation": "Finite-sample simulation error, not an optimizer pass/fail or clinical validation",
        },
    )
    write_json(ROOT / "provenance/validation.json", result)
    print(
        f"PASS: {len(checks)} checks; {len(emb)} of {len(published_libraries)} libraries mapped; {unit_count} scientific tests; Figure 4 exports verified.",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--science-only", action="store_true")
    args = parser.parse_args()
    verify_science_snapshot() if args.science_only else validate()
