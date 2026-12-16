#!/usr/bin/env python3
"""Audit existing plasma FragPipe results and case-level Figure 4 links.

Read-only source inspection; no RNA inference, model fitting, imputation,
raw reprocessing, or modification of publication figures.
"""
import argparse
import csv
import hashlib
import json
import math
import re
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath


def read_tsv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    paper = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path(
        "LocalDisk84a6b3205c64d291/Proteomics_2026/THP1_Teni_Nilo_Dual_Aug2026/"
        "Anexos_Servicio_Dr_Carlos_Farkas"))
    parser.add_argument("--output", type=Path, default=paper / "Fig4/proteomics")
    args = parser.parse_args()
    processed = args.source_root / "Output FragPipe/FragPipe_PLASMA"
    raw = args.source_root / "RawDataDDA"
    output = args.output / "source_data"
    output.mkdir(parents=True, exist_ok=True)
    inventory_path = paper / "Fig4/source_data/library_inventory.tsv"
    channels_path = paper / "Fig4/modifications/source_data/channel_inventory.tsv"
    inventory = {r["sample"]: r for r in read_tsv(inventory_path)}
    channels = {r["sample"]: r for r in read_tsv(channels_path)}
    combined_path = processed / "combined_protein.tsv"
    combined = read_tsv(combined_path)
    targets = [r for r in combined if r["Organism"] == "Homo sapiens"
               and not r["Protein"].startswith(("contam_", "rev_", "DECOY_"))]
    proteins = {r["Protein"] for r in targets}
    if len(proteins) != len(targets):
        raise ValueError("Duplicate protein-group identifiers")
    inputs = [inventory_path, channels_path, combined_path,
              processed / "fragpipe-files.fp-manifest", processed / "fragpipe.workflow"]
    workflow = dict(line.split("=", 1) for line in inputs[-1].read_text().splitlines()
                    if "=" in line and not line.startswith("#"))
    manifests = []
    with inputs[-2].open(newline="") as handle:
        for source_path, experiment, replicate, acquisition in csv.reader(handle, delimiter="\t"):
            match = re.fullmatch(r"ONCO(\d+)", experiment)
            if match is None:
                raise ValueError(f"Unexpected plasma experiment: {experiment}")
            manifests.append((int(match[1]), source_path, experiment, replicate))
    manifests.sort()
    qc, evidence, quantified_sets, paired_sets = [], [], [], []
    matrix = [{"protein_group": r["Protein"], "protein_id": r["Protein ID"],
               "primary_gene": r["Gene"], "description": r["Description"],
               "indistinguishable_proteins": r["Indistinguishable Proteins"]} for r in targets]
    for case, source_path, experiment, replicate in manifests:
        label = f"{experiment}_{replicate}"
        candidate = f"ONCO-{case:03d}"
        paired = inventory.get(candidate)
        acquisition_dir = raw / PureWindowsPath(source_path).name
        for name in ("analysis.tdf", "analysis.tdf_bin"):
            if (acquisition_dir / name).stat().st_size == 0:
                raise ValueError(f"Empty raw component: {acquisition_dir / name}")
        with sqlite3.connect((acquisition_dir / "analysis.tdf").as_uri() + "?mode=ro", uri=True) as db:
            metadata = dict(db.execute("SELECT Key, Value FROM GlobalMetadata"))
            frame_count, duration = db.execute("SELECT COUNT(*), MAX(Time)-MIN(Time) FROM Frames").fetchone()
            ms_types = dict(db.execute("SELECT MsMsType, COUNT(*) FROM Frames GROUP BY MsMsType"))
        psm_path = processed / label / "psm.tsv"
        inputs.append(psm_path)
        direct_psms = defaultdict(int)
        unique_peptides = defaultdict(set)
        with psm_path.open(newline="") as handle:
            for r in csv.DictReader(handle, delimiter="\t"):
                protein = r["Protein"]
                if protein not in proteins or r["Is Decoy"].lower() == "true" or r["Is Contaminant"].lower() == "true":
                    continue
                direct_psms[protein] += 1
                if r["Is Unique"].lower() == "true":
                    unique_peptides[protein].add(r["Peptide"])
        quantified, direct, conservative = set(), set(), set()
        for r, wide in zip(targets, matrix):
            protein = r["Protein"]
            lfq = float(r[f"{label} MaxLFQ Intensity"] or 0)
            if not math.isfinite(lfq) or lfq < 0:
                raise ValueError(f"Invalid LFQ: {protein}, {label}")
            wide[experiment] = lfq if lfq > 0 else ""
            n_unique = len(unique_peptides[protein])
            if lfq > 0:
                quantified.add(protein)
                if direct_psms[protein] > 0:
                    direct.add(protein)
                if n_unique >= 2:
                    conservative.add(protein)
            evidence.append({"plasma_sample": experiment, "protein_group": protein,
                             "primary_gene": r["Gene"], "maxlfq_intensity": lfq if lfq > 0 else "",
                             "direct_psm_count": direct_psms[protein],
                             "direct_unique_peptide_sequences": n_unique,
                             "quantified_with_at_least_two_direct_unique_peptides": lfq > 0 and n_unique >= 2})
        quantified_sets.append(quantified)
        if paired:
            paired_sets.append(quantified)
        qc.append({"plasma_sample": experiment, "figure4_sample": candidate if paired else "",
                   "pairing_status": "candidate_case_label_match" if paired else "absent_from_current_figure4_inventory",
                   "collection_timepoint_match": "unknown", "plasma_specimen_source": "user_report",
                   "dna_specimen": paired["specimen_compartment"] if paired else "",
                   "dna_diagnosis": paired["clinical_diagnosis"] if paired else "",
                   "original_6mA_channel_observed": channels.get(candidate, {}).get("has_6mA", ""),
                   "raw_acquisition": str(acquisition_dir),
                   "raw_directory_bytes": sum(p.stat().st_size for p in acquisition_dir.rglob("*") if p.is_file()),
                   "instrument": metadata.get("InstrumentName", ""),
                   "acquisition_datetime_not_collection_time": metadata.get("AcquisitionDateTime", ""),
                   "frames": frame_count, "ms1_frames": ms_types.get(0, 0),
                   "pasef_frames": ms_types.get(8, 0), "duration_minutes": round(duration / 60, 3),
                   "human_groups_quantified": len(quantified),
                   "quantified_with_direct_psms": len(direct),
                   "quantified_without_direct_psms": len(quantified - direct),
                   "quantified_with_at_least_two_direct_unique_peptides": len(conservative)})
    logs = sorted(processed.glob("log_*.txt"))
    completed_logs = [p for p in logs if "ALL JOBS DONE" in p.read_text(errors="replace")]
    inputs.extend(logs)
    input_manifest = []
    for path in inputs:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1048576), b""):
                digest.update(chunk)
        input_manifest.append({"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()})
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_scope": "Audit of existing quantification; no raw reprocessing or predictive modeling",
        "processed_source": str(processed), "completed_processing_logs": [str(p) for p in completed_logs],
        "plasma_acquisitions": len(qc), "candidate_case_matches": len(paired_sets),
        "combined_protein_groups_before_filtering": len(combined), "human_target_groups": len(targets),
        "human_groups_quantified_any_sample": len(set.union(*quantified_sets)),
        "human_groups_quantified_all_samples": len(set.intersection(*quantified_sets)),
        "human_groups_quantified_all_candidate_pairs": len(set.intersection(*paired_sets)) if paired_sets else 0,
        "raw_acquisition_bytes": sum(r["raw_directory_bytes"] for r in qc),
        "ionquant_settings": {k: v for k, v in workflow.items() if k.startswith("ionquant.")},
        "interpretation": [
            "Case identifiers were normalized only within ONCO; collection timing and exact biospecimen pairing remain unverified.",
            "One acquisition per patient; manifest replicate numbers do not indicate biological replicates of the same condition.",
            "THP1 cultured-cell runs are excluded; they are not healthy plasma controls.",
            "Blank MaxLFQ values represent unquantified entries, not biological absence; no values were imputed.",
            "Primary gene labels do not resolve indistinguishable proteins or shared-peptide ambiguity.",
            "Match-between-runs is enabled. Absence of a direct PSM is recorded separately from intensity.",
            "The two-unique-peptide count is a conservative evidence subset, not a new statistical significance threshold.",
            "Raw inspection checks nonempty TDF components and readable metadata/frames, not exhaustive binary integrity.",
            "Plasma abundance can support exploratory program-level concordance, not validate tumor-cell RNA or single-cell expression.",
            "Original matching ONT channel audit reports CpG 5mC/5hmC models; this proteome does not validate endogenous 6mA.",
            "No principal figure was changed; no methylation/protein correlation or predictive accuracy is claimed."
        ]}
    write_csv(output / "sample_pairing_and_qc.csv", qc)
    write_csv(output / "protein_maxlfq.csv", matrix)
    write_csv(output / "protein_evidence.csv", evidence)
    write_csv(output / "input_manifest.csv", input_manifest)
    (args.output / "assessment.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in {"ionquant_settings", "interpretation"}}, indent=2))


if __name__ == "__main__":
    main()
