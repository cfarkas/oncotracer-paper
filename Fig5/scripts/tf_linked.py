"""Compare promoter and CTCF methylation on a single continuous alignment."""

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from tf_common import CACHE, META, save, load


def within_locus(reads):
    """Compare the observed pairing with re-pairing inside each donor and locus.

    Use all promoter fractions here, including intermediate values. A locus
    with no variation at either end cannot inform within-locus association.
    """
    rng = np.random.default_rng(9471)
    draws = 200000
    rows = []
    null = []

    def pvalue(r):
        return (1 + np.sum(abs(r[1:]) >= abs(r[0]) - 1e-12)) / (draws + 1)

    for sample, donor in reads.groupby("sample"):
        loci = donor.groupby(["chrom", "TSS", "CTCF"])
        repeated = donor[loci["read"].transform("size") >= 2]
        products = np.zeros(draws + 1)
        nx = ny = 0
        n_loci = n_reads = 0
        for _, pair in repeated.groupby(["chrom", "TSS", "CTCF"]):
            x, y = pair[["TSS_rate", "CTCF_rate"]].to_numpy().T
            if np.ptp(x) == 0 or np.ptp(y) == 0:
                continue
            x, y = x - x.mean(), y - y.mean()
            products[0] += x @ y
            # Each row independently assigns the same CTCF scores to other reads.
            products[1:] += rng.permuted(np.tile(y, (draws, 1)), axis=1) @ x
            nx += x @ x
            ny += y @ y
            n_loci += 1
            n_reads += len(x)
        if n_loci:
            corr = products / np.sqrt(nx * ny)
            null.append(corr)
        rows.append(
            dict(
                sample=sample,
                all_reads=len(donor),
                repeated_loci=len(repeated.groupby(["chrom", "TSS", "CTCF"])),
                informative_loci=n_loci,
                informative_reads=n_reads,
                within_r=corr[0] if n_loci else np.nan,
                p=pvalue(corr) if n_loci else np.nan,
                permutations=draws if n_loci else 0,
            )
        )

    result = pd.DataFrame(rows)
    if null:
        # The null conditions on observed positions and gives donors equal weight.
        r = np.mean(null, axis=0)
        supported = result.p.notna()
        result["donors"] = supported.astype(int)
        result.loc[supported, "q"] = false_discovery_control(result.loc[supported, "p"])
        result.loc[len(result)] = dict(
            sample="Combined",
            within_r=r[0],
            donors=len(null),
            permutations=draws,
            p=pvalue(r),
            **result[["all_reads", "repeated_loci", "informative_loci", "informative_reads"]]
            .sum()
            .to_dict(),
        )
    print(result.to_string(index=False))
    save(result, "tf_within_locus")


def pairs():
    parts = []
    for c in range(1, 23):

        def read(key):
            z = np.load(CACHE / "molecules" / f"{key}_{c}.npz")
            frame = pd.DataFrame(
                z["heads"], columns=["sample", "read", key, key + "_island", "n", "m", "h", "size"]
            )
            frame[key + "_rate"] = (frame.m + frame.h) / frame.n
            return frame.drop(columns=["m", "h", "n", "size"])

        joined = read("TSS").merge(read("CTCF"), on=["sample", "read"])
        joined["distance"] = (joined.TSS - joined.CTCF).abs()
        # Use one closest pair per read, keeping the two scoring windows disjoint.
        keep = joined.distance.between(1000, 10000)
        ix = joined.loc[keep].sort_values(["distance", "TSS", "CTCF"]).drop_duplicates(["sample", "read"])
        parts.append(ix.assign(chrom=c))
    a = pd.concat(parts, ignore_index=True)
    assert not a.duplicated(["sample", "read"]).any()
    a["sample"] = META["sample"].values[a["sample"]]
    a["state"] = np.select([a.TSS_rate <= 0.2, a.TSS_rate >= 0.8], ["low", "high"], "intermediate")
    a["pct"] = 100 * a.CTCF_rate
    g = (
        a.groupby(["sample", "TSS_island", "CTCF_island", "state"])
        .agg(reads=("read", "size"), mean_ctcf_pct=("pct", "mean"), median_distance=("distance", "median"))
        .reset_index()
    )
    save(g, "tf_linked")
    # A paired raster uses ten actual molecules per donor and promoter stratum.
    outside = a.loc[
        (a.CTCF_island == 0) & (a.TSS_island == 0) & a["sample"].isin(META.query("group!='CNS'")["sample"])
    ]
    within_locus(outside)
    b = outside.loc[outside.state != "intermediate"].copy()
    # Test how much of the association is measurable at the same genomic pairs.
    # Most low-pass samples see an individual promoter only once.
    by_locus = b.groupby(["sample", "chrom", "TSS", "CTCF", "state"]).pct.mean().unstack().dropna()
    sensitivity = b.groupby("sample").size().rename("eligible_reads").to_frame()
    sensitivity["matched_loci"] = (
        by_locus.groupby(level="sample").size().reindex(sensitivity.index, fill_value=0)
    )
    sensitivity["within_locus_pp"] = (by_locus.low - by_locus.high).groupby(level="sample").mean()
    # Control for proximity by giving the two promoter strata the same distance mix.
    dist = (
        b.assign(kb=b.distance.clip(upper=9999) // 1000)
        .groupby(["sample", "kb", "state"])
        .pct.agg(["mean", "size"])
        .unstack()
        .dropna()
    )
    weight = dist["size"].min(axis=1)
    effect = dist["mean"].low - dist["mean"].high
    sensitivity["distance_adjusted_pp"] = (effect * weight).groupby(level=0).sum() / weight.groupby(
        level=0
    ).sum()
    save(sensitivity.reset_index(), "tf_linked_sensitivity")
    print(sensitivity.to_string())
    b = (
        b.groupby(["sample", "state"])
        .sample(n=10, random_state=726)
        .sort_values(["state", "sample", "read"], ascending=[False, True, True])
    )
    b["row"] = np.arange(len(b))
    b["sample"] = META.set_index("sample").index.get_indexer(b["sample"])
    raster = []
    for key in ("TSS", "CTCF"):
        for c in range(1, 23):
            with np.load(CACHE / "molecules" / f"{key}_{c}.npz") as z:
                h = z["heads"]
                points = z["detail"]
            query = pd.DataFrame(h[:, :3], columns=["sample", "read", key])
            query["ix"] = query.index
            keep = query.merge(b, on=["sample", "read", key])
            order = np.full(len(h), -1)
            order[keep.ix] = keep.row
            row = np.repeat(order, h[:, -1])
            ok = (row >= 0) & (points[:, 0] >= -500) & (points[:, 0] < 500)
            raster.append(
                pd.DataFrame(dict(anchor=key, row=row[ok], offset_bp=points[ok, 0], state=points[ok, 1]))
            )
    track = pd.concat(raster)
    assert (
        track.groupby(["anchor", "row"]).size().ge(5).all() and len(track.groupby(["anchor", "row"])) == 640
    )
    save(track, "tf_linked_track")
    print("Linked", len(a))
    return g


def stats(g):
    sid = META.query("group!='CNS'")["sample"]
    d = []
    for key in ("TSS", "CTCF"):
        a = load("tf_molecules_" + key).pivot(index="sample", columns="island", values="mean_pct").loc[sid]
        d.append(pd.DataFrame(dict(sample=sid.values, contrast=key, first=a[1].values, second=a[0].values)))
        # Standardize the number of measured CpGs using common support per donor.
        cols = ["sample", "read", "pos", "island", "n", "m", "h", "size"]
        a = pd.concat(
            [
                pd.DataFrame(np.load(CACHE / "molecules" / f"{key}_{c}.npz")["heads"], columns=cols)
                for c in range(1, 23)
            ]
        )
        a["pct"] = 100 * (a.m + a.h) / a.n
        a["sample"] = META["sample"].values[a["sample"]]
        by_n = a.groupby(["sample", "n", "island"]).pct.agg(["mean", "size"]).unstack().dropna()
        weight = by_n["size"].min(axis=1)
        matched = (
            by_n["mean"]
            .mul(weight, axis=0)
            .groupby(level=0)
            .sum()
            .div(weight.groupby(level=0).sum(), axis=0)
            .loc[sid]
        )
        d.append(
            pd.DataFrame(
                dict(
                    sample=sid.values,
                    contrast=key + " count matched",
                    first=matched[1].values,
                    second=matched[0].values,
                )
            )
        )
    b = g.query("TSS_island==0 and CTCF_island==0 and state!='intermediate'")
    n = b.pivot(index="sample", columns="state", values="reads").reindex(sid).fillna(0)
    print("Outside islands", n.to_string())
    v = b.pivot(index="sample", columns="state", values="mean_ctcf_pct").reindex(sid)
    ix = n.min(axis=1) >= 5
    if ix.sum() >= 5:
        d.append(
            pd.DataFrame(
                dict(
                    sample=v.index[ix],
                    contrast="On same read",
                    first=v.low[ix].values,
                    second=v.high[ix].values,
                )
            )
        )
    detail = pd.concat(d)
    detail["delta_pp"] = detail["first"] - detail.second
    save(detail, "tf_molecule_effects")
    scores = []
    for key, a in detail.groupby("contrast"):
        x = a.delta_pp.to_numpy()
        signs = ((np.arange(2 ** len(x))[:, None] >> np.arange(len(x))) & 1) * 2 - 1
        p = (abs(signs @ x) >= abs(x.sum()) - 1e-10).mean()
        scores.append(
            dict(
                contrast=key,
                donors=len(x),
                lower_donors=(x < 0).sum(),
                first_mean=a["first"].mean(),
                second_mean=a.second.mean(),
                delta_pp=x.mean(),
                p=p,
            )
        )
    result = pd.DataFrame(scores)
    result["q"] = false_discovery_control(result.p)
    save(result, "tf_molecule_tests")
    print(result.to_string(index=False))


if __name__ == "__main__":
    stats(pairs())
