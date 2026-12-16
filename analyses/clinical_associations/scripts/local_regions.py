"""Local coverage of the externally selected 200-bp regions, including zeroes."""

from common import result, write, pd, np
from tf_common import positions, states


def local_measurements(sid, sites):
    a = positions(sid)
    edges = np.searchsorted(a["chr"], np.arange(1, 24))
    records = []
    for chrom, group in sites.groupby("chrom"):
        x = a[edges[chrom - 1] : edges[chrom]]
        # Direct dyad coordinates, even for overlapping regions or transcript isoforms.
        loc = x["pos"].astype(int)
        order = np.argsort(loc)
        start = group.center.to_numpy() - 100
        lo = loc[order].searchsorted(start)
        hi = loc[order].searchsorted(start + 199)
        for feature, left, right in zip(group.feature, lo, hi):
            y = x[order[left:right]]
            state = states(y)
            keep = y[state > 0]
            _, c, m, h = np.bincount(state, minlength=4)
            records.append(
                [
                    sid,
                    feature,
                    len(keep),
                    len(np.unique(keep["pos"])),
                    len(np.unique(keep["read"])),
                    c,
                    m,
                    h,
                ]
            )
    return records


def main():
    seeds = result("transfer_regions")
    seeds["feature"] = seeds.anchor + "|" + seeds.locus + "|" + seeds.gene
    checks = result("group_checks").query("family=='Site external'")
    sites = pd.DataFrame({"feature": pd.unique(pd.concat([seeds.feature, checks.feature]))})
    sites["blast_associated"] = sites.feature.isin(checks.feature)
    sites = sites.merge(seeds[["feature", "arm", "midpoint"]], how="left", validate="1:1")
    sites["chrom"] = sites.feature.str.extract(r"\|chr(\d+):").astype(int)
    sites["center"] = sites.feature.str.extract(r":(\d+)\|").astype(int) - 1
    profile = result("transfer").set_index("sample")
    out = []
    for sid in profile.index:
        out.extend(local_measurements(sid, sites))
    a = pd.DataFrame(
        out, columns=["sample", "feature", "calls", "dyads", "reads", "canonical", "5mC", "5hmC"]
    )
    a = a.merge(sites.drop(columns=["chrom", "center"]), on="feature", validate="m:1")
    assert (a.calls == a.canonical + a["5mC"] + a["5hmC"]).all()
    a["modified_pct"] = 100 * (a["5mC"] + a["5hmC"]) / a.calls
    a["coverage_pass"] = (a.calls >= 5) & (a.dyads >= 3)
    for name, s in a.groupby("arm"):
        matched = s.groupby("sample").modified_pct.mean().reindex(profile.index)
        np.testing.assert_allclose(matched, profile[name], rtol=1e-9)
    write(a, "local_regions")
    b = a[(a["sample"] == "LocalStudy6f449086d666035d") & a.coverage_pass]
    print(
        b[b.blast_associated][["feature", "dyads", "calls", "reads", "modified_pct"]].to_string(index=False)
    )
    print(b.groupby("arm").modified_pct.agg(["mean", "size"]))
    print(a[a.coverage_pass & a.blast_associated].groupby("sample").size())


if __name__ == "__main__":
    main()
