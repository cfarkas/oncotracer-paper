"""Partition the EB50 prediction, then check associations with measured DNA in This Study."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, rankdata

from predict import inputs, test_orders
from prepare import save

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from results import STUDIES, contrast_data, read


def contributions(factors):
    """Only the reference prediction is additive in the 17 EB50 fractions."""
    meta, fractions, counts, atlas, design = inputs()
    rows = pd.Index(atlas["factors"]).get_indexer(factors)
    assert (rows >= 0).all()
    sites_and_flanks = design[np.r_[rows, rows + len(atlas["factors"])]]
    local = np.flatnonzero(meta.study.eq(STUDIES[0]))
    assert np.array_equal(local, np.arange(16))
    records = []
    for i in local:
        # Each participant has a different set of measured bins. Do not fill gaps.
        keep = counts[i, 0] > 0
        bins = sites_and_flanks[:, keep]
        n = np.asarray(bins.sum(axis=1)).ravel()
        assert n.min() >= 50
        means = 100 * (bins @ atlas["ref"][keep].astype(float)) / n[:, None]
        site, flank = np.split(means, 2)
        weights = fractions.iloc[i].to_numpy()
        contribution = weights * (site - flank)
        records.append(
            pd.DataFrame(
                {
                    "unit": f"L{i+1:02d}",
                    "diagnosis": meta.diagnosis.iloc[i],
                    "tissue": meta.tissue.iloc[i],
                    "factor": np.repeat(factors, len(weights)),
                    "state": np.tile(fractions.columns, len(factors)),
                    "fraction": np.tile(weights, len(factors)),
                    "site_ref_pct": site.ravel(),
                    "flank_ref_pct": flank.ravel(),
                    "site_pp": (weights * site).ravel(),
                    "flank_pp": (weights * flank).ravel(),
                    "contribution_pp": contribution.ravel(),
                }
            )
        )
    return pd.concat(records, ignore_index=True)


def centered_ranks(matrix, blocks):
    """Rank within each stratum on a common scale. Singletons carry no information."""
    centered = np.zeros_like(matrix, dtype=float)
    for label in np.unique(blocks):
        mask = blocks == label
        n = mask.sum()
        centered[mask] = (rankdata(matrix[mask], axis=0) - (n + 1) / 2) / n
    norms = np.linalg.norm(centered, axis=0)
    return centered / np.where(norms > 0, norms, 1), norms > 0


def associations(weights, observed, meta, scenario):
    """Compare measured contrasts with cell fractions, never with their own fitted terms."""
    units = meta.index
    blocks = (meta.diagnosis + "_" + meta.tissue).to_numpy()
    x, varying_x = centered_ranks(weights.loc[units].to_numpy(), blocks)
    y, varying_y = centered_ranks(observed.loc[units].to_numpy(), blocks)
    rho = y.T @ x
    valid = varying_y[:, None] & varying_x[None, :]
    # Shuffle each 17-state mixture as one vector. Include the identity assignment.
    orders, sampled = test_orders(blocks, np.random.default_rng(1))
    assert not sampled and np.array_equal(orders[0], np.arange(len(units)))
    hits = np.zeros_like(rho, dtype=int)
    for start in range(0, len(orders), 1024):
        null = y.T @ x[orders[start : start + 1024]]
        hits += (np.abs(null) >= np.abs(rho) - 1e-12).sum(axis=0)
    p = hits / len(orders)
    # Keep a constant column in the family as P=1, but never display a correlation.
    q = false_discovery_control(np.where(valid, p, 1).ravel())
    return pd.DataFrame(
        {
            "analysis": scenario,
            "factor": np.repeat(observed.columns, weights.shape[1]),
            "state": np.tile(weights.columns, observed.shape[1]),
            "n": len(units),
            "n_in_non_singleton_strata": int(
                meta.groupby(["diagnosis", "tissue"]).size().loc[lambda a: a > 1].sum()
            ),
            "assignments": len(orders),
            "family_size": rho.size,
            "rank_r": np.where(valid, rho, np.nan).ravel(),
            "p": np.where(valid, p, np.nan).ravel(),
            "q": np.where(valid.ravel(), q, np.nan),
        }
    )


def run():
    _, factors, data = contrast_data()
    observed = data[(data.study == STUDIES[0]) & data.factor.isin(factors)]
    parts = contributions(factors)
    keys = ["unit", "diagnosis", "tissue", "factor"]
    sums = parts.groupby(keys)[["site_pp", "flank_pp", "contribution_pp"]].sum()
    target = observed.set_index(keys).loc[
        sums.index, ["site_expected", "flank_expected", "expected"]
    ]
    assert len(factors) == 8 and len(sums) == len(target) == 128 and len(parts) == 2176
    np.testing.assert_allclose(sums, target, rtol=0, atol=1e-7)
    # Check whether the same cell type leads in individual people and in the group mean.
    parts["reference_pp"] = parts.site_ref_pct - parts.flank_ref_pct
    per_person = parts.groupby(["unit", "factor"])
    parts["leading"] = parts.contribution_pp.abs().eq(
        per_person.contribution_pp.transform(lambda s: s.abs().max())
    )
    assert per_person.leading.sum().eq(1).all()
    groups = parts.groupby(["diagnosis", "factor", "state"], sort=False)
    summary = groups.agg(
        n=("unit", "size"),
        mean_fraction=("fraction", "mean"),
        mean_pp=("contribution_pp", "mean"),
        sd_pp=("contribution_pp", "std"),
        mean_reference_pp=("reference_pp", "mean"),
        people_leading=("leading", "sum"),
    ).reset_index()
    summary["abs_rank"] = summary.groupby(["diagnosis", "factor"]).mean_pp.transform(
        lambda s: s.abs().rank(ascending=False, method="min")
    )
    meta = observed.drop_duplicates("unit").set_index("unit")[["diagnosis", "tissue"]]
    weights = parts.drop_duplicates(["unit", "state"]).pivot(
        index="unit", columns="state", values="fraction"
    )
    series = read("factor_values")
    series = series[(series.study == STUDIES[0]) & series.factor.isin(factors)]
    checks = []
    for name, participants, scenario in [
        ("Primary", meta, "Binding regions"),
        ("Leukemia only", meta[meta.diagnosis != "Control"], "Binding regions"),
        ("Known material", meta[meta.tissue != "Mixed"], "Binding regions"),
        ("Separate molecules", meta, "Separate molecules"),
    ]:
        z = series[series.scenario == scenario]
        assert z[["site_bins", "flank_bins"]].min().min() >= 50
        measured = z.pivot(index="unit", columns="factor", values="observed")[factors]
        checks.append(associations(weights, measured, participants, name))
    all_tests = pd.concat(checks, ignore_index=True)
    save("state_contributions", parts)
    save("state_means", summary)
    save("state_associations", all_tests)
    print("All 128 reference predictions reconstructed from 17 EB50 states.")
    print(
        all_tests.groupby("analysis")[
            ["n", "n_in_non_singleton_strata", "assignments", "p", "q"]
        ].min()
    )


if __name__ == "__main__":
    run()
