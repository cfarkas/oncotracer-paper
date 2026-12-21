"""Assess transfer at lower coverage and the finite resolution of nine case labels."""

from itertools import combinations

import numpy as np
import pandas as pd

from explain_subtype import load_network
from linked_cpg import marker_calls
from marker_cpg import inputs, sets
from subtype import LINKED, LOCAL, MAIN, TRANSFER, design, logistic, read, save


def permutations(meta, dots):
    """Use all 84 allocations. Refit each local model under each allocation."""
    pred = read("subtype_predictions")
    transfer = pred.query("evaluation==@TRANSFER and model==@MAIN").set_index("sample")
    samples = transfer.index
    labels = (meta.loc[samples].diagnosis == "ALL").to_numpy(int)
    tissue = meta.loc[samples].tissue.to_numpy()
    x = dots.loc[samples].to_numpy()
    counts = read("linked_cpg").set_index(["sample", "state"])
    linked = np.column_stack(
        [
            counts[field].unstack().loc[samples, dots.columns]
            for field in ["both_pct", "discordant_pct"]
        ]
    )
    fits = {
        "Ridge logistic": x,
        "Ridge + linked pairs": np.c_[x, linked],
        "Linked pairs only": linked,
    }
    results = []
    for subset in combinations(range(len(labels)), int(labels.sum())):
        y = np.zeros_like(labels)
        y[list(subset)] = 1
        keep = all(sum(y[tissue == k]) == sum(labels[tissue == k]) for k in set(tissue))
        scores = {MAIN: transfer.score.to_numpy()}
        for name, data in fits.items():
            values = []
            for i in range(len(labels)):
                train = np.arange(len(labels)) != i
                values.append(logistic(data[train], y[train], data[[i]])[0])
            scores[name] = np.array(values)
        for name, s in scores.items():
            same = np.array_equal(y, labels)
            if same and name != MAIN:
                saved = pred.query("evaluation==@LINKED and model==@name").set_index(
                    "sample"
                )
                np.testing.assert_allclose(s, saved.loc[samples].score, atol=1e-9)
            ok = (s >= 0.5) == y
            results.append(
                dict(
                    model=name,
                    observed=same,
                    within_material=keep,
                    balanced_accuracy=0.5 * (ok[y == 1].mean() + ok[y == 0].mean()),
                )
            )
    frame = pd.DataFrame(results)
    summary = []
    for name, group in frame.groupby("model"):
        observed = group.loc[group.observed, "balanced_accuracy"].item()
        for design_name, g in [
            ("All", group),
            ("Within material", group[group.within_material]),
        ]:
            n = len(g)
            hits = (g.balanced_accuracy >= observed - 1.0e-10).sum()
            summary.append(
                dict(
                    model=name,
                    labels=design_name,
                    assignments=n,
                    at_least_observed=hits,
                    balanced_accuracy=observed,
                    tail_fraction=hits / n,
                )
            )
    save("permutations", pd.DataFrame(summary))


def thinning(meta, dots, reps=100):
    from prepare import N, STEP

    rng = np.random.default_rng(4641)
    score = load_network()
    regions, sites, units, mod, depth = inputs()
    coord = sites.chrom.to_numpy("int64") * STEP * 1000 + sites.start.to_numpy()
    enabled = np.zeros(N, bool)
    enabled[regions.index] = True
    groups = dict(sets(regions, sites))
    fallback = dots.loc[meta.study != LOCAL].mean().to_numpy()
    local = read("genomic_context").groupby("sample").unit.first()
    rows = []
    for sample in meta[meta.study == LOCAL].index:
        col = units.index(local[sample])
        r, pos, m = marker_calls(sample, coord, enabled, depth[:, col], mod[:, col])
        molecules, inv = np.unique(r, return_inverse=True)
        for fraction in [1.0, 0.5, 0.25, 0.1]:
            draws = []
            for i in range(1 if fraction == 1 else reps):
                # Keep every CpG on a retained molecule together.
                ok = (rng.random(len(molecules)) < fraction)[inv]
                n = np.bincount(pos[ok], minlength=len(coord))
                num = np.bincount(pos[ok], weights=m[ok], minlength=len(coord))
                pct = 100 * num / np.maximum(n, 1)
                row = []
                for state in dots.columns:
                    take = groups[state]
                    measured = take[n[take] > 0]
                    row.append(pct[measured].mean() if len(measured) else np.nan)
                draws.append(row)
            values = np.asarray(draws)
            if fraction == 1:
                np.testing.assert_allclose(values[0], dots.loc[sample], atol=1e-7)
            # The original data have no missing marker groups. A missing group
            # in a thinned draw receives the public training mean (zero z score).
            estimates = score(np.where(np.isfinite(values), values, fallback))
            correct = (estimates >= 0.5) == (meta.loc[sample, "diagnosis"] == "ALL")
            rows.append(
                dict(
                    sample=sample,
                    diagnosis=meta.loc[sample, "diagnosis"],
                    fraction=fraction,
                    draws=len(draws),
                    correct=int(correct.sum()),
                    missing_sets_per_draw=np.isnan(values).sum(1).mean(),
                    score_p05=np.quantile(estimates, 0.05),
                    score_median=np.median(estimates),
                    score_p95=np.quantile(estimates, 0.95),
                )
            )
    save("thinning", pd.DataFrame(rows))


if __name__ == "__main__":
    meta, dots, _ = design()
    permutations(meta, dots)
    thinning(meta, dots)
