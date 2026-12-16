"""Store test results and the Figure 6 plotting coordinates, independently of scratch files."""

from common import WORK, DEST, result, pd, np, write

t = pd.read_pickle(WORK / "tests.pkl")
s = result("sensitivity")
ids = ["family", "feature", "exposure"]
t = t.merge(
    s[
        ids
        + [
            "panel",
            "welch_p",
            "min_loo_r",
            "max_loo_r",
            "spearman",
            "rank_permutation_p",
            "partial_r",
            "partial_p",
            "adjustment",
        ]
    ],
    on=ids,
    how="left",
    validate="1:1",
)
transfer = result("transfer_regions")
chosen = dict(zip(transfer.anchor + "|" + transfer.locus + "|" + transfer.gene, transfer.arm))
u = t.family.eq("Site external") & t.exposure.eq("B_ALL_vs_AML")
t.loc[u, "transfer_set"] = t.loc[u, "feature"].map(chosen)
assert t.transfer_set.count() == len(chosen) == 586
f = t[u & t.q.notna()][["feature", "difference", "p", "q", "transfer_set"]]
f.to_csv(
    DEST / "lineage.csv.gz", float_format="%.10g", index=False, compression={"method": "gzip", "mtime": 0}
)
summary = (
    t.groupby("family")
    .agg(
        combinations=("feature", "size"),
        tests=("p", "count"),
        nominal=("p", lambda x: (x < 0.05).sum()),
        significant=("q", lambda x: (x < 0.05).sum()),
        continuous=("p_r", "count"),
        continuous_q05=("q_r", lambda x: (x < 0.05).sum()),
    )
    .reset_index()
)
print(write(summary, "summary").to_string(index=False))
write(t[t.family.eq("Regional transfer")], "regional_tests")
t.to_csv(
    DEST / "tests.csv.gz",
    index=False,
    float_format="%.12g",
    compression={"method": "gzip", "compresslevel": 4, "mtime": 0},
)
