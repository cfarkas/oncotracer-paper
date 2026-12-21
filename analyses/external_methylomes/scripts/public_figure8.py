"""Repeat the Figure 8 public tests from GEO without any local study inputs."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from oncotracer_cli.cohort import reference, statistics, plots
from oncotracer_cli.cohort.counts import BASE

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[2]
DEST = Path(sys.argv[1]).resolve()
os.environ["EXTERNAL_BUILD_DIR"] = str(DEST)
from coordinates import alignment, previous_positions

sys.path.insert(0, str(ROOT / "run_settings/v8_release"))
from cohorts import convert

MANIFEST = json.loads((SCRIPTS.parent / "figure8_inputs.json").read_text())
DATA = DEST / "downloads"
WORK = DEST / "work"
INPUTS = DEST / "inputs"


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name):
    spec = MANIFEST["files"][name]
    path = DATA / name
    if Path(name).name != name or not spec["url"].startswith("https://"):
        raise ValueError("Invalid file or download address")
    if not path.is_file():
        partial = path.with_suffix(path.suffix + ".partial")
        print("Downloading", name, flush=True)
        subprocess.run(
            [
                "curl",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "-fsSL",
                "--retry",
                "4",
                "--continue-at",
                "-",
                "--output",
                partial,
                spec["url"],
            ],
            check=True,
        )
        if digest(partial) != spec["sha256"]:
            raise ValueError(
                f"Download failed its checksum. Remove {partial} before retrying."
            )
        partial.replace(path)
    elif digest(path) != spec["sha256"]:
        raise ValueError(f"Unexpected content at {path}")
    return path


def participants():
    # Use the public study's own diagnoses and specimen labels from Supplementary Table S11.
    book = load_workbook(fetch("tables.xlsx"), read_only=True, data_only=True)
    try:
        rows = [
            r for r in book["Table S11"].iter_rows(min_row=4, values_only=True) if r[0]
        ]
        metadata = pd.DataFrame(
            [(r[0], r[7], r[8]) for r in rows], columns=["id", "tissue", "group"]
        )
    finally:
        book.close()
    names = pd.Series([x for x in MANIFEST["files"] if x.endswith("_all_cpgs.txt.gz")])
    units = names.str.extract(r"^(?P<sample>GSM\d+)_(?P<id>(?:RTC|AL)_\d+)_all_cpgs")
    units["file"] = names
    units = units.merge(metadata, on="id", validate="one_to_one")
    keep = units.tissue.isin(["BM", "PB"]) & units.group.isin(["B-ALL", "AML"])
    samples = units.loc[keep].sort_values("id").copy()
    if len(units) != 39 or samples.group.value_counts().to_dict() != {
        "B-ALL": 11,
        "AML": 25,
    }:
        raise ValueError("The public study sample set has changed")
    samples["group"] = samples["group"].replace({"B-ALL": "ALL"})
    samples["study"] = "GSE280090"
    samples["participant"] = samples["sample"]
    samples["domain"] = "blood"
    samples["path"] = samples["sample"] + ".parquet"
    return samples


def coordinate_index():
    # The model already contains the GRCh38 CpGs. Use them to avoid downloading a genome.
    blocks = alignment(fetch("hg38ToHg19.over.chain.gz"))
    with np.load(reference.resolve(), allow_pickle=False) as ref:
        grid = np.cumsum(ref["cpg_delta"], dtype="i8")
    with (WORK / "hg19.idx").open("wb") as index:
        target = np.lib.format.open_memmap(
            WORK / "coordinate_grid.npy", mode="w+", shape=(len(grid), 3), dtype="i4"
        )
        for chrom in range(1, 23):
            start, end = grid.searchsorted([chrom * BASE, (chrom + 1) * BASE])
            pos = (grid[start:end] - chrom * BASE).astype("i4")
            old = previous_positions(blocks, f"chr{chrom}", pos)
            target[start:end] = np.column_stack([np.full_like(pos, chrom), pos, old])
            keep = np.flatnonzero(old >= 0).astype("i4")
            order = keep[np.argsort(old[keep])]
            np.column_stack(
                [np.full_like(order, chrom), old[order], order + int(start)]
            ).tofile(index)
        target.flush()
    return len(grid)


def prepare(row, size):
    source = fetch(row.file)
    target = INPUTS / row.path
    receipt = target.with_suffix(".sha256")
    if not (
        target.exists()
        and receipt.exists()
        and digest(target) == receipt.read_text().strip()
    ):
        if target.exists():
            raise ValueError(
                f"Check the existing count file {target} before rerunning."
            )
        intermediate = WORK / (row.sample + ".counts")
        subprocess.run(
            [
                WORK / "bed_counts",
                WORK / "hg19.idx",
                source,
                intermediate,
                str(size),
                "1",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        convert(row.sample, WORK, INPUTS)
        receipt.write_text(digest(target) + "\n")
        intermediate.unlink()
    print("Checked", row.sample, flush=True)


def compare():
    # Public profiles alone support extra regions. Apply the paper's shared coverage
    # filter before any testing to keep the same 294 hypotheses and adjustment.
    factors = MANIFEST["factors"]
    data = pd.read_table(DEST / "cohort/results/factor_profiles.tsv")
    data = data[data.factor.isin(factors)]
    if data["sample"].nunique() != 36 or len(data) != 36 * 147:
        raise ValueError("Incomplete public profiles")
    tests, _, issues = statistics.factor_tests(data, ["ALL", "AML"], 99999, 43451)
    if issues or len(tests) != 294:
        raise ValueError(f"Unexpected coverage or group assignments {issues}")
    out = DEST / "figure8"
    out.mkdir(exist_ok=True)
    tests.to_csv(out / "factor_tests.tsv", sep="\t", index=False)
    plots.factor_plots(data, tests, out)
    calls = tests.pivot(index="factor", columns="contrast", values="q") < 0.05
    print("Significant measured differences", calls.Observed.sum())
    print("Significant residual differences", calls.Residual.sum())
    print("Significant in both tests", calls.all(axis=1).sum())
    print("Results", out)


def main():
    for folder in (DATA, WORK, INPUTS):
        folder.mkdir(parents=True, exist_ok=True)
    samples = participants()
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            SCRIPTS / "bed_counts.cpp",
            "-lz",
            "-o",
            WORK / "bed_counts",
        ],
        check=True,
    )
    size = coordinate_index()
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda row: prepare(row, size), samples.itertuples()))
    manifest = INPUTS / "samples.tsv"
    samples[
        ["sample", "participant", "study", "group", "tissue", "domain", "path"]
    ].to_csv(manifest, sep="\t", index=False)
    subprocess.run(
        [
            Path(sys.executable).parent / "oncotracer",
            "cohort",
            "--samples",
            manifest,
            "--outdir",
            DEST / "cohort",
            "--jobs",
            "2",
        ],
        check=True,
    )
    compare()


if __name__ == "__main__":
    main()
