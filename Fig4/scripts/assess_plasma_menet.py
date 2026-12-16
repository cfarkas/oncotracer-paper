#!/usr/bin/env python3
"""Compare existing plasma protein evidence with the MEnet source used in Figure 4.

The nominated marker policy is independent of patient correlations. Protein
abundance and DNA fractions are different quantities: this is exploratory
rank concordance, not validation of cell percentages or gene expression.
"""
import csv
import io
import itertools
import hashlib
import urllib.request
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from common import PAPER, ROOT, read_tsv, stamp, write_json, now
from publication_sources import resolve_sources

BASE = ROOT / "proteomics"


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save_csv(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), restval="")
        writer.writeheader()
        writer.writerows(rows)


def ranks(values):
    r = rankdata(values, axis=-1)
    r -= r.mean(axis=-1, keepdims=True)
    norm = np.linalg.norm(r, axis=-1, keepdims=True)
    return np.divide(r, norm, out=np.full_like(r, np.nan), where=norm > 0)


def rho(x, y):
    return float(np.dot(ranks(np.asarray(x)), ranks(np.asarray(y))))


def exact_pair(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or y.shape != x.shape or len(x) < 3 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Exact correlation requires at least three finite paired observations")
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        raise ValueError("Constant vectors cannot provide correlation evidence")
    rx, ry = ranks(x), ranks(y)
    observed = float(rx @ ry)
    perms = np.asarray(list(itertools.permutations(range(len(x)))))
    null = ry[perms] @ rx
    p = float(np.mean(np.abs(null) >= abs(observed) - 1e-10))
    loo = [rho(np.delete(x, k), np.delete(y, k)) for k in range(len(x))]
    return observed, p, float(np.nanmin(loo)), float(np.nanmax(loo)), null


def z_rows(x):
    sd = x.std(axis=1, ddof=1, keepdims=True)
    return np.divide(x - x.mean(axis=1, keepdims=True), sd,
                     out=np.full_like(x, np.nan), where=sd > 0)


def ensure_reference():
    folder = ROOT / "raw_data/plasma_proteomics/references"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "proteinatlas_v26.tsv.zip"
    receipt = folder / "reference_manifest.json"
    url = "https://v26.proteinatlas.org/download/proteinatlas.tsv.zip"
    if path.exists():
        meta = json.loads(receipt.read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError("Cached HPA reference checksum changed")
        return path
    part = path.with_suffix(".zip.part")
    with urllib.request.urlopen(url, timeout=60) as response, part.open("wb") as handle:
        while True:
            block = response.read(1048576)
            if not block:
                break
            handle.write(block)
    with zipfile.ZipFile(part) as archive:
        if archive.namelist() != ["proteinatlas.tsv"] or archive.testzip() is not None:
            raise ValueError("Unexpected or corrupt HPA archive")
    part.replace(path)
    write_json(receipt, dict(url=url, path=str(path), downloaded_utc=now(),
               sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size,
               source_role="External normal-cell annotations, not patient expression measurements"))
    return path


def main():
    policy_path = BASE / "inputs/marker_policy.json"
    policy = json.loads(policy_path.read_text())
    sources, callset = resolve_sources(PAPER)
    fractions = read_tsv(sources["menet_fractions"])
    inventory = read_tsv(sources["library_inventory"])
    lineages = read_tsv(sources["broad_lineages"])
    group_order = ["B", "T", "NK", "Myeloid", "Erythroid"]

    def order_key(sample):
        rr = [r for r in lineages if r["sample"] == sample and r["fraction"] != ""]
        r = max(rr, key=lambda x: float(x["fraction"]))
        return group_order.index(r["lineage"]), -float(r["fraction"]), sample

    blood_order = sorted([r["sample"] for r in inventory if r["domain"] == "blood"], key=order_key)
    pairs = read_csv(BASE / "source_data/sample_pairing_and_qc.csv")
    pair_lookup = {r["figure4_sample"]: r["plasma_sample"] for r in pairs if r["figure4_sample"]}
    samples = [s for s in blood_order if s in pair_lookup]
    if len(samples) != 5 or pair_lookup.get("LocalStudy0d60789243b80253"):
        raise ValueError("Expected five case-code matches; LocalStudy735768c9a84c1721 must remain unmatched")
    plasma = [pair_lookup[s] for s in samples]
    proteins = read_csv(BASE / "source_data/protein_maxlfq.csv")
    ev = {(r["plasma_sample"], r["protein_group"]): r
          for r in read_csv(BASE / "source_data/protein_evidence.csv")}
    values = np.array([[float(r[p]) if r[p] else np.nan for p in plasma] for r in proteins])
    direct = np.array([[int(ev[p, r["protein_group"]]["direct_psm_count"]) > 0 for p in plasma] for r in proteins])
    unique = np.array([[int(ev[p, r["protein_group"]]["direct_unique_peptide_sequences"]) >= 2 for p in plasma] for r in proteins])
    complete = np.isfinite(values).all(axis=1)
    eligible = complete & (direct.sum(axis=1) >= policy["minimum_direct_psm_cases"]) & (unique.sum(axis=1) >= policy["minimum_two_unique_peptide_cases"])
    raw_log = np.log2(values[eligible])
    variable = np.std(raw_log, axis=1) > 0
    eligible[np.where(eligible)[0][~variable]] = False
    selected_indices = np.flatnonzero(eligible)
    log_values = np.log2(values[eligible])
    log_offsets = np.median(log_values, axis=0)
    scores_all = z_rows(log_values)
    normalized_all = z_rows(log_values - log_offsets)
    idx_to_score = {ix: j for j, ix in enumerate(selected_indices)}
    by_gene = {}
    for i, r in enumerate(proteins):
        by_gene.setdefault(r["primary_gene"], []).append(i)
    fraction_lookup = {(r["sample"], r["minor_cell_type"]): float(r["fraction"]) for r in fractions}
    palette = read_tsv(ROOT / "inputs/figure4_cell_palette.tsv")
    native_cells = [r["cell_type"] for r in palette if r["cell_type"] != "Other references"]
    native = np.array([[fraction_lookup[s, c] for s in samples] for c in native_cells])
    blood_mass = native.sum(axis=0)
    reference = ensure_reference()
    with zipfile.ZipFile(reference) as archive:
        with io.TextIOWrapper(archive.open("proteinatlas.tsv")) as f:
            hpa = {r["Gene"]: r for r in csv.DictReader(f, delimiter="\t")}
    annotation_fields = ["Ensembl", "Protein cell type specificity", "Protein cell type specific Intensity",
                         "RNA blood cell specificity", "RNA blood cell specific nTPM",
                         "RNA single cell type specificity", "RNA single cell type specific nCPM"]
    marker_rows, group_results, heat_rows, program_x, program_y = [], [], [], [], []
    all_marker_associations = []
    for group in policy["groups"]:
        matching = []
        y = np.array([sum(fraction_lookup[s, c] for c in group["components"]) for s in samples])
        for gene in group["genes"]:
            hits = by_gene.get(gene, [])
            if len(hits) > 1:
                raise ValueError("Ambiguous multiple protein-group rows for " + gene)
            ix = hits[0] if hits else None
            h = hpa.get(gene, {})
            item = dict(cell_group=group["key"], gene=gene,
                        protein_group=proteins[ix]["protein_group"] if ix is not None else "",
                        quantified_cases=int(np.isfinite(values[ix]).sum()) if ix is not None else 0,
                        direct_psm_cases=int(direct[ix].sum()) if ix is not None else 0,
                        two_unique_peptide_cases=int(unique[ix].sum()) if ix is not None else 0,
                        signature_eligible=bool(eligible[ix]) if ix is not None else False,
                        shared_cell_context=group["note"],
                        hpa_url="https://v26.proteinatlas.org/" + h["Ensembl"] if h else "")
            item.update({k: h.get(k, "") for k in annotation_fields})
            marker_rows.append(item)
            if ix is not None and eligible[ix]:
                matching.append(ix)
                a, p, lo, hi, null = exact_pair(np.log2(values[ix]), y)
                all_marker_associations.append(dict(cell_group=group["key"], gene=gene,
                    protein_group=proteins[ix]["protein_group"], n_cases=len(samples),
                    spearman_rho=a, p_exact_two_sided=p, leave_one_case_out_min=lo,
                    leave_one_case_out_max=hi, status="exploratory_nominated_marker",
                    source="Biological candidate list independent of patient correlations"))
        enough = len(matching) >= policy["minimum_signature_proteins"]
        selected = [idx_to_score[i] for i in matching]
        score = np.median(scores_all[selected], axis=0) if enough else np.full(len(samples), np.nan)
        normalized = np.median(normalized_all[selected], axis=0) if enough else score
        result = dict(cell_group=group["key"], label=group["label"], broad_lineage=group["parent"],
                      menet_components=";".join(group["components"]), marker_count=len(matching),
                      eligible_genes=";".join(proteins[i]["primary_gene"] for i in matching),
                      status="exploratory" if enough else "insufficient_marker_evidence",
                      n_cases=len(samples) if enough else 0,
                      spearman_rho="", p_exact_two_sided="", p_familywise_maxT="",
                      leave_one_case_out_min="", leave_one_case_out_max="",
                      rho_within_blood="", rho_median_normalized_lfq="",
                      note=group["note"])
        if enough:
            a, p, lo, hi, null = exact_pair(score, y)
            result.update(spearman_rho=a, p_exact_two_sided=p,
                          leave_one_case_out_min=lo, leave_one_case_out_max=hi,
                          rho_within_blood=rho(score, y / blood_mass),
                          rho_median_normalized_lfq=rho(normalized, y))
            program_x.append(score)
            program_y.append(y)
        group_results.append(result)
        for j, s in enumerate(samples):
            heat_rows.append(dict(cell_group=group["key"], label=group["label"],
                sample=s, plasma_sample=plasma[j], sample_order=j+1,
                menet_fraction=float(y[j]), menet_percent=float(y[j]*100),
                plasma_marker_score=float(score[j]) if enough else "",
                marker_count=len(matching), eligible_genes=result["eligible_genes"],
                score_status=result["status"], collection_timepoint_match="unknown"))
    # Sensitivity to the conservative peptide threshold; never promotes a
    # signature into the displayed panel after inspecting its agreement direction.
    sensitivity = []
    masks = {
        "primary_two_unique_peptides": eligible,
        "one_unique_peptide": complete & (direct.sum(axis=1) >= 4) &
            (np.array([[int(ev[p, r["protein_group"]]["direct_unique_peptide_sequences"]) >= 1
                       for p in plasma] for r in proteins]).sum(axis=1) >= 3),
        "quantified_only_including_mbr": complete,
    }
    for threshold, mask in masks.items():
        for group in policy["groups"]:
            indices = [i for g in group["genes"] for i in by_gene.get(g, []) if mask[i]]
            result = dict(threshold=threshold, cell_group=group["key"], marker_count=len(indices),
                          genes=";".join(proteins[i]["primary_gene"] for i in indices),
                          spearman_rho="", p_exact_two_sided="", status="insufficient_marker_evidence",
                          scope="Sensitivity only; primary selection unchanged")
            if len(indices) >= 2:
                score = np.median(z_rows(np.log2(values[indices])), axis=0)
                y = np.array([sum(fraction_lookup[s, c] for c in group["components"]) for s in samples])
                if np.isfinite(score).all() and np.ptp(score) > 0:
                    r, pval, _, _, _ = exact_pair(score, y)
                    result.update(spearman_rho=r, p_exact_two_sided=pval, status="exploratory")
            sensitivity.append(result)
    # Joint patient-label permutations preserve correlations among MEnet components.
    perms = np.array(list(itertools.permutations(range(len(samples)))))
    if program_x:
        rx, ry = ranks(np.asarray(program_x)), ranks(np.asarray(program_y))
        null = np.array([np.sum(rx * ry[:, perm], axis=1) for perm in perms])
        maximum = np.max(np.abs(null), axis=1)
        for r in group_results:
            if r["status"] == "exploratory":
                r["p_familywise_maxT"] = float(np.mean(maximum >= abs(r["spearman_rho"]) - 1e-10))
    # Exhaustive screen is exported in full, never used to select displayed signatures.
    xr, yr = ranks(log_values), ranks(native)
    observed = xr @ yr.T
    null_all = np.array([xr @ yr[:, perm].T for perm in perms])
    p_exact = np.mean(np.abs(null_all) >= np.abs(observed)[None, :, :] - 1e-10, axis=0)
    max_null = np.max(np.abs(null_all), axis=(1, 2))
    p_max = np.mean(max_null[:, None, None] >= np.abs(observed)[None, :, :] - 1e-10, axis=0)
    discovery = []
    for rowidx, ix in enumerate(selected_indices):
        protein = proteins[ix]
        for cidx, cell in enumerate(native_cells):
            discovery.append(dict(protein_group=protein["protein_group"], primary_gene=protein["primary_gene"],
                menet_cell_type=cell, n_cases=len(samples), spearman_rho=float(observed[rowidx, cidx]),
                p_exact_two_sided=float(p_exact[rowidx, cidx]), p_familywise_maxT=float(p_max[rowidx, cidx]),
                direct_psm_cases=int(direct[ix].sum()), two_unique_peptide_cases=int(unique[ix].sum()),
                interpretation="Discovery screen; not a validated marker or input to the displayed signature selection"))
    out = BASE / "source_data"
    save_csv(out / "marker_catalog.csv", marker_rows)
    save_csv(out / "marker_associations.csv", all_marker_associations)
    save_csv(out / "menet_plasma_concordance.csv", group_results)
    save_csv(out / "plasma_menet_heatmap.csv", heat_rows)
    save_csv(out / "all_protein_cell_associations.csv", discovery)
    save_csv(out / "marker_threshold_sensitivity.csv", sensitivity)
    summary = dict(completed_at=now(), script=stamp(__file__), source_policy=stamp(policy_path),
                   sources=[stamp(p) for p in [sources["menet_fractions"], sources["library_inventory"],
                       sources["broad_lineages"], reference,
                       BASE / "source_data/sample_pairing_and_qc.csv",
                       BASE / "source_data/protein_maxlfq.csv", BASE / "source_data/protein_evidence.csv"]],
                   selected_menet_source=str(sources["menet_fractions"]), caller_label=callset["caller_label"],
                   paired_case_order=samples, plasma_sample_order=plasma, pairing_timepoint="unknown",
                   quantified_complete_proteins=int(complete.sum()), quality_eligible_proteins=int(eligible.sum()),
                   examined_native_cell_types=native_cells, discovery_tests=len(discovery),
                   discovery_nominal_p_below_005=int(np.sum(p_exact < .05)),
                   discovery_familywise_p_below_005=int(np.sum(p_max < .05)),
                   permutation_count=len(perms), program_results=group_results,
                   inferred_expression=False, calibrated_cell_percentages=False,
                   plasma_used_to_train_or_modify_menet=False,
                   protein_group_ambiguity_preserved=True, plotted_selection_depends_on_association=False,
                   outputs=[stamp(out / name) for name in ["marker_catalog.csv", "marker_associations.csv",
                       "menet_plasma_concordance.csv", "plasma_menet_heatmap.csv", "all_protein_cell_associations.csv",
                       "marker_threshold_sensitivity.csv"]])
    write_json(BASE / "concordance_assessment.json", summary)
    print(json.dumps({k: summary[k] for k in ["paired_case_order", "quantified_complete_proteins",
        "quality_eligible_proteins", "discovery_tests", "discovery_nominal_p_below_005",
        "discovery_familywise_p_below_005", "program_results"]}, indent=2))


if __name__ == "__main__":
    main()
