"""Compare ALL with AML using specimens as the independent units in each cohort."""

from itertools import combinations, product
from math import comb, prod

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control as bh

from contrasts import estimate, exact
from genomic_context import CONTEXT
from marker_cpg import inputs, sets
from prepare import OUT, PUBLIC, STUDIES, save

BLOCKS = ["Modification", "Location", "EB50 markers"]
DRAWS = 199_999


def read(name):
    return pd.read_table(OUT / (name + ".tsv"))


def public_markers(people):
    """Match the actual GRCh38 CpGs in panel D to the published counts."""
    regions, sites, _, _, _ = inputs()
    grid = np.load(PUBLIC / "coordinate_grid.npy", mmap_mode="r")
    keys = grid[:, 0].astype(np.int64) * 1_000_000_000 + grid[:, 1]
    coords = sites.chrom.to_numpy("int64") * 1_000_000_000 + sites.start.to_numpy()
    idx = keys.searchsorted(coords)
    np.testing.assert_array_equal(keys[idx], coords)
    groups = list(sets(regions, sites))
    records = []
    for unit, sample in people.items():
        counts = np.memmap(
            PUBLIC / (sample + ".counts"), mode="r", dtype="<u2"
        ).reshape(len(grid), 3)
        depth, m, h = counts[idx].astype("i4").T
        pct = np.divide(
            100.0 * (m + h), depth, where=depth > 0, out=np.full(len(idx), np.nan)
        )
        for state, take in groups:
            covered = np.isfinite(pct[take])
            assert covered.any()
            records.append(
                dict(
                    sample=sample,
                    unit=unit,
                    state=state,
                    sites=len(take),
                    covered=covered.sum(),
                    modified_pct=np.nanmean(pct[take]),
                )
            )
    return pd.DataFrame(records)


def profiles():
    local, public = read("genomic_context"), read("public_context")
    markers = public_markers(public.groupby("unit")["sample"].first())
    save("public_markers", markers)
    whole = pd.concat([local, public], ignore_index=True)
    part = whole[whole.scope == "Partition"].copy()
    body = whole[whole.feature == "Gene body"]
    frame = pd.concat([part, body])
    mod, share = [
        frame.pivot(index="unit", columns="feature", values=k)[CONTEXT + ["Gene body"]]
        for k in ["modified_pct", "share_measured_pct"]
    ]
    totals = part.groupby("unit").measured_cpg.sum()
    mod["All autosomes"] = (part.modified_pct * part.measured_cpg).groupby(
        part.unit
    ).sum() / totals
    panel = pd.concat([read("marker_signal"), markers]).pivot(
        index="unit", columns="state", values="modified_pct"
    )
    y = pd.concat([mod, share, panel], keys=BLOCKS, axis=1)
    assert y.shape == (52, 34) and np.isfinite(y).all().all()
    return y, totals


def broad_tests(meta, y, rng):
    """Root mean square of contrasts across each set, in percentage points.

    Permute diagnosis within study and material. Use all assignments when feasible.
    Keep overlapping summaries out of the two seven-feature statistics.
    """
    labels = meta.diagnosis.eq("ALL").to_numpy()
    blocks = list(meta.groupby(["study", "tissue"]).indices.values())
    n = prod(comb(len(k), int(labels[k].sum())) for k in blocks)
    exhaustive = n <= DRAWS
    size = n if exhaustive else DRAWS
    shuffled = np.zeros((size, len(meta)))
    if exhaustive:
        choices = [combinations(k, int(labels[k].sum())) for k in blocks]
        for row, groups in enumerate(product(*choices)):
            for group in groups:
                shuffled[row, list(group)] = 1
    else:
        for k in blocks:
            shuffled[:, k] = rng.permuted(
                np.broadcast_to(labels[k], (size, len(k))), axis=1
            )
    for k in blocks:
        shuffled[:, k] -= labels[k].mean()
    tests = []
    for name in BLOCKS:
        panel = y[name] if name == BLOCKS[2] else y[name][CONTEXT]
        values = panel.to_numpy()
        effect, weight = estimate(meta, values)
        rms = np.sqrt(np.mean(effect**2))
        null = shuffled @ values / (weight @ weight)
        hits = int(np.sum(np.mean(null**2, axis=1) >= rms**2 - 1e-10))
        p = (hits + int(not exhaustive)) / (size + int(not exhaustive))
        tests.append(
            dict(
                endpoint=name,
                features=panel.shape[1],
                rms_pp=rms,
                p=p,
                permutations=size,
                exhaustive=exhaustive,
            )
        )
    return tests


def coverage_effect(meta, y, totals):
    # A descriptive sensitivity analysis. Fit a common slope for log site count.
    strata = pd.get_dummies(meta.study + " / " + meta.tissue, dtype=float)
    design = np.c_[meta.diagnosis.eq("ALL"), strata, np.log(totals.loc[meta.index])]
    assert np.linalg.matrix_rank(design) == design.shape[1]
    return np.linalg.lstsq(design, y, rcond=None)[0][0]


def main():
    y, totals = profiles()
    cov = read("coverage").set_index("unit")
    cov = cov[cov.diagnosis != "Control"]
    rng = np.random.default_rng(185719)
    broad, individual = [], []
    for study in [*STUDIES, "Combined"]:
        people = cov if study == "Combined" else cov[cov.study == study]
        meta = people[people.tissue != "Mixed"]
        values = y.loc[meta.index]
        design = dict(
            study=study,
            n_all=int((meta.diagnosis == "ALL").sum()),
            n_aml=int((meta.diagnosis == "AML").sum()),
        )
        for result in broad_tests(meta, values, rng):
            broad.append(dict(**design, **result))
        effect, p, n = exact(meta, values.to_numpy())
        df = pd.DataFrame(
            dict(
                **design,
                endpoint=values.columns.get_level_values(0),
                feature=values.columns.get_level_values(1),
                all_minus_aml_pp=effect,
                p=p,
                assignments=n,
                adjusted_for_coverage_pp=coverage_effect(meta, values, totals),
            )
        )
        for tissue in ["BM", "PB"]:
            if len(people) > len(meta):
                reassigned = people.replace({"tissue": {"Mixed": tissue}})
                df["mixed_as_" + tissue + "_pp"] = estimate(
                    reassigned, y.loc[people.index].to_numpy()
                )[0]
        individual.append(df)
    # One family across cohorts for the global tests and one for feature estimates.
    for name, rows in [
        ("context_global", pd.DataFrame(broad)),
        ("context_tests", pd.concat(individual)),
    ]:
        rows["q"] = bh(rows.p.to_numpy())
        save(name, rows)
        print(
            rows
            if name.endswith("global")
            else rows.groupby(["study", "endpoint"]).q.agg(
                ["min", lambda t: (t < 0.05).sum()]
            )
        )


if __name__ == "__main__":
    main()
