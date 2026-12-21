"""Generate two groups of simulated blood samples with known cell mixtures."""

from pathlib import Path
import csv
import sys

import numpy as np
import pandas as pd

from oncotracer_cli.cohort import reference
from oncotracer_cli.cohort.counts import STEP, BASE


def make_samples(folder):
    rng = np.random.default_rng(280090)
    folder.mkdir(parents=True, exist_ok=True)
    with np.load(reference.resolve(), allow_pickle=False) as model:
        # Draw GRCh38 windows from the cell markers and factor regions.
        grid = np.cumsum(model["cpg_delta"], dtype=np.int64)
        take = rng.choice(len(model["tf_key"]), 40000, replace=False)
        keys = np.concatenate([model["blood_key"], model["tf_key"][take]]).astype(
            np.int64
        )
        profiles = np.vstack([model["bayes"], model["normal"][take]])
        labels = list(model["classes"])

    order = np.argsort(keys)
    chrom, window = np.divmod(keys[order], STEP)
    start = chrom * BASE + window * 1000
    index = np.searchsorted(grid, start)
    ok = (index < len(grid)) & (grid[np.minimum(index, len(grid) - 1)] < start + 1000)
    # Each sampled window represents one molecule with up to eight adjacent CpGs.
    first = index[ok]
    length = np.minimum(np.searchsorted(grid, start[ok] + 1000) - first, 8)
    windows = np.repeat(np.arange(len(first)), length)
    offset = np.arange(len(windows)) - (np.cumsum(length) - length)[windows]
    positions = grid[first[windows] + offset]
    profiles = profiles[order[ok]]
    counts = pd.DataFrame({"chrom": positions // BASE, "start": positions % BASE})

    # The only systematic difference between groups is the DNA mixture.
    # Counts are simulated from reference probabilities. No participant data enter here.
    table, truth = [], []
    for n in range(12):
        group = "B-rich" if n < 6 else "Monocyte-rich"
        sample = f"Sim{n + 1:02d}"
        b = rng.uniform(0.55, 0.70) if n < 6 else rng.uniform(0.10, 0.25)
        weights = np.zeros(len(labels))
        weights[labels.index("Naive B cell")] = b
        weights[labels.index("Monocyte")] = 0.80 - b
        weights[labels.index("Neutrophil")] = 0.20
        # All calls on one simulated molecule come from the same cell type.
        cell = rng.choice(len(labels), len(profiles), p=weights)
        probability = profiles[np.arange(len(cell)), cell]
        modified = rng.binomial(1, probability[windows])
        # Use a small fixed probability for 5hmC among modified calls.
        h = rng.binomial(modified, 0.03)
        filename = sample + ".parquet"
        counts.assign(depth=1, m=modified - h, h=h).to_parquet(
            folder / filename, index=False
        )
        table.append([sample, sample, "Simulation", group, "PB", "blood", filename])
        truth.append([sample, *weights])

    with (folder / "samples.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(
            ["sample", "participant", "study", "group", "tissue", "domain", "path"]
        )
        writer.writerows(table)
    pd.DataFrame(truth, columns=["sample", *labels]).to_csv(
        folder / "known_fractions.tsv", index=False, sep="\t"
    )


if __name__ == "__main__":
    make_samples(Path(sys.argv[1]))
