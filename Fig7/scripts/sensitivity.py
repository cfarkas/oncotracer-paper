"""Test whether nominal cores depend on read choice and whether sparse libraries drive the result."""

import numpy as np
import pandas as pd
from scipy.stats import binomtest, false_discovery_control
from haplotypes import META, OUT, COORD, ROOT, EXTERNAL, save, distribution, exact, states, molecules


def load(name):
    return pd.read_table(OUT / (name + ".tsv"))


def redraw():
    # Independently extract all complete five-site reads at each selected core.
    b = load("annotated_blocks").query("~segmental_duplication")
    codes = []
    for sample in [*META["sample"], *EXTERNAL]:
        a = molecules(sample)
        for r in b.itertuples():
            p = COORD[r.index : r.index + 5]
            i, j = a["chr"].searchsorted([r.chrom, r.chrom + 1])
            x = a[i:j]
            subset = x[(x["pos"] >= p.min()) & (x["pos"] <= p.max())]
            for read in np.unique(subset["read"]):
                z = subset[subset["read"] == read]
                z = z[np.argsort(z["pos"])]
                if not np.array_equal(z["pos"], p):
                    continue
                calls = states(z)
                if not calls.all():
                    continue
                codes.append(
                    dict(block=r.block, sample=sample, code=1 + int((calls > 1) @ (1 << np.arange(5))))
                )
    d = pd.DataFrame(codes)
    d["unit"] = d["sample"].map(META.set_index("sample").donor)
    actual = pd.read_table(OUT / "block_read_patterns.tsv", dtype={"haplotype": str}).dropna(
        subset=["haplotype"]
    )
    names = actual[actual.block.isin(b.block)]
    observed = set()
    for r in d.itertuples():
        observed.add((r.block, r.sample if r.sample in EXTERNAL else r.unit, f"{r.code-1:05b}"[::-1]))
    assert set(zip(names.block, names.unit, names.haplotype)) <= observed
    results = []
    draws = 2000
    rng = np.random.default_rng(41093)
    for row in b.itertuples():
        g = d[d.block == row.block]
        simulated = []
        for donor, group in g.groupby("unit"):
            # Match discovery sampling. Draw a library, then one complete molecule.
            v = np.array([rng.choice(y.code.to_numpy(), draws) for _, y in group.groupby("sample")])
            simulated.append(v[rng.integers(0, len(v), draws), np.arange(draws)])
        assert len(simulated) == row.donors
        r2, tables = distribution(np.stack(simulated))
        passing = np.flatnonzero((r2 >= 0.5).all(axis=0))
        hits = sum(max(exact(tuple(t)) for t in tables[:, :, i].T) < 0.05 for i in passing)
        results.append(
            dict(
                block=row.block,
                nearest_TSS=row.nearest_TSS,
                local_donors=len(simulated),
                local_reads=g.unit.notna().sum(),
                external_reads=g.unit.isna().sum(),
                external_barcodes=g[g.unit.isna()]["sample"].nunique(),
                draws=draws,
                passed=hits,
                retained_pct=100 * hits / draws,
            )
        )
    result = pd.DataFrame(results)
    save(result, "core_sensitivity")
    print(result.to_string(index=False))


def switches():
    info = load("same_read_summary")
    raw = pd.read_table(ROOT / "Fig5/source_data/tf_coverage.tsv")
    local = info[info.study == "This Study"].merge(
        raw[["sample", "donor", "mean_depth_x", "genome_n", "genome_m", "genome_h"]],
        validate="one_to_one",
    )
    assert len(local) == 27 and local.donor.nunique() == 26
    local["all_calls_pct"] = 100 * (local.genome_m + local.genome_h) / local.genome_n
    save(local, "library_checks")
    eligible = load("matched_switches").query("eligible").merge(local[["sample", "covered", "donor"]])
    ref = load("switch_tests")
    rows = []
    for cutoff in [0, 10000]:
        y = (
            eligible[eligible.covered >= cutoff]
            .groupby(["factor", "donor"])
            .difference.mean()
            .unstack()
        )
        v = []
        for factor, vals in y.loc[ref.factor].iterrows():
            x = vals.dropna()
            nz = x[x.abs() > 1.0e-12]
            v.append(
                dict(
                    min_windows=cutoff,
                    factor=factor,
                    donors=len(x),
                    median=x.median(),
                    p=binomtest((nz > 0).sum(), len(nz)).pvalue,
                )
            )
        q = pd.DataFrame(v)
        q["q"] = false_discovery_control(q.p)
        if cutoff == 0:
            np.testing.assert_allclose(q.p, ref.p, atol=1e-9)
            np.testing.assert_allclose(q["median"], ref["median"], atol=1e-9)
        print("Minimum", cutoff, "significant", sum(q.q < 0.05), "of", len(q))
        rows.append(q)
    print("Retained", sum((rows[0].q < 0.05) & (rows[1].q < 0.05)))
    save(pd.concat(rows), "switch_sensitivity")
    print(
        local.nsmallest(2, "covered")[["sample", "covered", "mean_pct", "all_calls_pct"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    switches()
    redraw()
