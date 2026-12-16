"""Run the published v7 broad comparison on the 27 cellular ONT libraries."""

from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

PAPER = Path(__file__).resolve().parents[3]
DATA = PAPER / "Fig1/source_data"
SOFTWARE = PAPER / "oncotracer_v7"
RUNS = ("ONT_Fresh", "ONT_Nov2026")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    # Use the frozen library roster, including samples with insufficient depth.
    with (DATA / "ont_broad_summary.tsv").open() as f:
        samples = {r["sample"]: r["role"] for r in csv.DictReader(f, delimiter="\t")}
    if len(samples) != 27 or list(samples.values()).count("normal") != 7:
        raise ValueError("Check the ONT library roster against Figure 1")
    paths, hashes = {}, {}
    for run in RUNS:
        path = Path("oncotracer_outputs") / run / "results/01_samurai_ont/qdnaseq/broad_cna_counts.tsv.gz"
        hashes[run] = digest(PAPER / path)
        with gzip.open(PAPER / path, "rt") as handle:
            for name in handle.readline().strip().split("\t")[6:]:
                name = name.removeprefix("sample:")
                if name in samples:
                    if name in paths:
                        raise ValueError(f"Ambiguous count matrix for {name}")
                    paths[name] = path
    if set(paths) != set(samples):
        raise ValueError("A Figure 1 library is missing from the raw counts")
    return [(name, role, paths[name]) for name, role in samples.items()], hashes


def run_comparison(libraries, work, executable=None):
    manifest = work / "libraries.tsv"
    with manifest.open("w") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["sample", "role", "counts"])
        for sample, role, path in libraries:
            writer.writerow([sample, role, os.path.relpath(PAPER / path, work)])
    cmd = [executable] if executable else [sys.executable, "-B", "-m", "oncotracer_cli.cli"]
    subprocess.run(
        [*cmd, "compare-cna", "--manifest", manifest, "--output", work],
        cwd=SOFTWARE,
        check=True,
    )
    receipt = json.loads((work / "relative_cna.json").read_text())
    assert receipt["version"] == "7.0.0"
    decisions = work / "relative_cna_decisions.tsv"
    with decisions.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert len(rows) == len(libraries) * 172
    assert {r["sample"] for r in rows} == {name for name, _, _ in libraries}
    assert not any(r["decision"] in ("gain", "loss") and int(r["control_n"]) < 5 for r in rows)
    return decisions, receipt


def omit_controls(libraries, decisions, output):
    """Repeat the comparison after removing one normal donor at a time."""
    import pandas as pd

    keys = ["sample", "region"]

    def without(donor):
        subset = [row for row in libraries if row[0] != donor]
        with tempfile.TemporaryDirectory(dir=DATA) as folder:
            path, _ = run_comparison(subset, Path(folder))
            result = pd.read_table(path).set_index(keys, verify_integrity=True)
            return result.decision.rename(donor)

    donors = [name for name, role, _ in libraries if role == "normal"]
    # Refit each control baseline and reassess window adjacency before counting calls.
    reference = pd.read_table(decisions).set_index(keys, verify_integrity=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        repeats = pd.concat(pool.map(without, donors), axis=1).reindex(reference.index)
    assert repeats.count(axis=1).eq(len(donors) - reference.role.eq("normal").astype(int)).all()
    summary = reference[["role", "scale", "decision"]].copy()
    summary["panels_tested"] = repeats.count(axis=1)
    for label in ("gain", "loss", "rejected", "insufficient"):
        summary["panels_" + label] = repeats.eq(label).sum(axis=1)
    summary.to_csv(output, sep="\t")


def main():
    libraries, hashes = inputs()
    with tempfile.TemporaryDirectory(dir=DATA) as work:
        decisions, receipt = run_comparison(libraries, Path(work))
        sensitivity = Path(work) / "relative_cna_sensitivity.tsv"
        omit_controls(libraries, decisions, sensitivity)
        receipt.update(
            count_sha256=hashes,
            decisions_sha256=digest(decisions),
            sensitivity_sha256=digest(sensitivity),
            source_sha256=digest(SOFTWARE / "oncotracer_cli/compare_cna.py"),
        )
        for path in (decisions, sensitivity):
            os.replace(path, DATA / path.name)
        (PAPER / "Fig1/provenance/relative_cna.json").write_text(json.dumps(receipt, indent=2) + "\n")


def compare_illumina():
    """Check direction in the paired library without changing the ONT decision."""
    import numpy as np
    import pandas as pd

    matrix = np.load(DATA / "figure_display_profiles.npz", allow_pickle=False)
    windows = pd.read_table(DATA / "genome_windows.tsv")
    profiles = pd.read_table(DATA / "figure_display_rows.tsv")
    assert list(matrix["source_library_id"]) == profiles.selected_library_id.tolist()
    calls = pd.read_table(DATA / "relative_cna_decisions.tsv")
    pairs = profiles[profiles.ont_library_id.notna() & profiles.sequencing_technology.eq("Illumina")]
    assert len(pairs) == 7
    results = []
    for index, pair in pairs.iterrows():
        for r in calls[calls["sample"].eq(pair["sample"])].itertuples():
            inside = (
                windows.chrom.eq(r.chrom)
                & (windows.start_0based >= r.start - 1)
                & (windows.end_0based <= r.end)
            )
            signal = matrix["log2"][index, inside.to_numpy()]
            signal = signal[np.isfinite(signal)]
            ok = len(signal) >= 10 and len(signal) >= 0.60 * inside.sum()
            value = float(np.median(signal)) if ok else np.nan
            direction = 1 if r.decision == "gain" else -1 if r.decision == "loss" else 0
            results.append(
                dict(
                    sample=r.sample,
                    source_library_id=pair.selected_library_id,
                    region=r.region,
                    scale=r.scale,
                    decision=r.decision,
                    log2_relative=r.log2_relative,
                    illumina_bins=len(signal),
                    illumina_median=value,
                    same_direction=int(value * direction > 0) if direction and ok else np.nan,
                    same_direction_015=int(value * direction >= 0.15) if direction and ok else np.nan,
                )
            )
    table = pd.DataFrame(results)
    table.to_csv(DATA / "relative_cna_paired.tsv", sep="\t", index=False, float_format="%.12g")
    print(table.groupby(["sample", "scale"]).same_direction_015.agg(["count", "sum"]))
    print(table.groupby("scale")[["same_direction", "same_direction_015"]].agg(["count", "sum"]))


if __name__ == "__main__":
    main()
