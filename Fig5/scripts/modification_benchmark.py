"""Compare encodings of the same sorted-neuron CpG observations, holding out one donor."""

import json
from pathlib import Path

from scipy.stats import binomtest
import numpy as np
import pandas as pd

FIG = Path(__file__).resolve().parents[1]
DATA = FIG / "source_data"
PUBLIC = FIG / "raw_data/public_methylomes"
PLAN = json.loads((FIG / "modification_benchmark.json").read_text())
GRID = PLAN["fraction_grid"]


def write(rows, name):
    pd.DataFrame(rows).to_csv(DATA / name, sep="\t", index=False, float_format="%.10g")


def known_fraction(observed, first, second, weights):
    """Project the observation onto the line between two measured reference profiles."""
    diff = first - second
    norm = np.sum(weights * diff**2)
    if norm <= 0:
        raise ValueError("The references are indistinguishable at the observed features")
    return float(np.clip(np.sum(weights * diff * (observed - second)) / norm, 0, 1))


def sorted_profiles():
    registry = pd.read_csv(PUBLIC / "accessions.tsv", sep="\t", dtype=str)
    entries = registry[registry.study == "GSE339321"]
    regions = pd.read_csv(
        PUBLIC / "sorted_regions.bed", sep="\t", header=None, names=["chrom", "start", "end"]
    )
    # The preselected intervals align to 16-kb tabix bins. Each native site belongs to one interval.
    index = pd.MultiIndex.from_frame(regions[["chrom", "start"]])
    profiles = {}
    for row in entries.itertuples():
        path = PUBLIC / row.study / (row.accession + ".CpG.bed.gz")
        sites = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1, 3, 9, 11])
        sites.columns = ["chrom", "start", "code", "coverage", "modified"]
        sites["start"] = (sites.start // 16384) * 16384
        sites["mark"] = sites.code.str.split(",").str[0]
        counts = sites.groupby(["chrom", "start", "mark"])[["coverage", "modified"]].sum()
        n = counts.coverage.unstack("mark").reindex(index).reindex(columns=["m", "h"])
        k = counts.modified.unstack("mark").reindex(index).reindex(columns=["m", "h"])
        if not np.allclose(n.m, n.h, equal_nan=True):
            raise ValueError("The two CpG states do not share the same eligible observations")
        profiles[row.source_sample, row.population] = (k / n.where(n >= 20)).to_numpy()
    return profiles


def sorted_mixtures():
    profiles = sorted_profiles()
    donors = sorted(d for d, group in profiles if group == "GLU" and (d, "GABA") in profiles)
    rng = np.random.default_rng(PLAN["seed"])
    n = PLAN["total_cpg_observations"]
    outcomes = []
    for donor in donors:
        target = {k: profiles[donor, k] for k in ("GLU", "GABA")}
        training = {k: np.stack([profiles[d, k] for d in donors if d != donor]) for k in target}
        # Coverage eligibility is fixed across all feature sets; cell-type differences never select a window.
        usable = np.isfinite(np.concatenate([*training.values(), *[a[None] for a in target.values()]])).all(
            axis=(0, 2)
        )
        references = {k: v[:, usable].mean(axis=0) for k, v in training.items()}
        probabilities = {}
        for name, p in target.items():
            value = p[usable]
            probabilities[name] = np.column_stack([value, 1 - value.sum(axis=1)])
            if np.any(probabilities[name] < -1e-10):
                raise ValueError("Incompatible 5mC and 5hmC call counts")
        m = int(usable.sum())
        if m < 10:
            raise ValueError("Insufficient covered intervals for donor " + donor)
        for fraction in GRID:
            for rep in range(PLAN["replicates"]):
                counts = np.zeros((m, 3), dtype=int)
                for source, size in [("GLU", round(n * fraction)), ("GABA", n - round(n * fraction))]:
                    per_window = rng.multinomial(size, np.full(m, 1 / m))
                    counts += rng.multinomial(per_window, probabilities[source].clip(0, 1))
                depth = counts.sum(axis=1)
                covered = depth > 0
                rates = counts[covered, :2] / depth[covered, None]
                # The same multinomial counts feed all three fits.
                channels = [rates, references["GLU"][covered], references["GABA"][covered]]
                for title, transform in zip(
                    PLAN["sorted_features"],
                    [lambda a: a[:, :1], lambda a: a.sum(axis=1, keepdims=True), lambda a: a],
                    strict=True,
                ):
                    estimate = known_fraction(*(transform(a) for a in channels), depth[covered, None])
                    outcomes.append(
                        dict(
                            donor=donor,
                            feature_set=title,
                            true_glu=fraction,
                            estimated_glu=estimate,
                            error_pp=100 * abs(estimate - fraction),
                            replicate=rep,
                            cpg_observations=n,
                            intervals=m,
                        )
                    )
    return outcomes


def main():
    results = pd.DataFrame(sorted_mixtures())
    write(results, "sorted_two_marks.tsv")
    donors = results.groupby(["donor", "feature_set"]).error_pp.mean().unstack()
    tests = []
    for comp in ["5mC", "Separate"]:
        v = donors[comp] - donors.Pooled
        tests.append(
            dict(
                comparator=comp,
                mean_error_pp=donors[comp].mean(),
                pooled_error_pp=donors.Pooled.mean(),
                difference_pp=v.mean(),
                donors=len(v),
                pooled_wins=int((v > 0).sum()),
                raw_p=binomtest((v > 0).sum(), (v != 0).sum()).pvalue,
            )
        )
    write(tests, "sorted_contrasts.tsv")


if __name__ == "__main__":
    main()
