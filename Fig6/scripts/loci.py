"""Measure promoter and CTCF methylation on local molecules. Public files annotate positions only."""

from itertools import combinations
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, wilcoxon

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "Fig5/scripts"))
from tf_common import positions, states, META, CACHE, RAW
from tf_intervals import genome, META_PWM, WIDTH

OUT = HERE / "source_data"
REF = HERE / "references"
BLOCKS = pd.read_table(OUT / "hox_blocks.tsv")
TSS = pd.read_table(RAW / "refseq_tss.tsv")
HOX = TSS[TSS.gene.str.fullmatch(r"HOX[ABCD][0-9]+")]
CASES = ["LocalStudy6f449086d666035d", "LocalStudya2d6a6a8276176f8"]
ENCODE = ["ENCFF901CBP", "ENCFF778KEG"]


def save(df, name):
    df.to_csv(OUT / (name + ".tsv"), index=False, sep="\t", float_format="%.11g")


def peaks():
    # The two independent ENCODE experiments provide positional support
    # for CTCF motifs. Neither measures protein occupancy in our donors.
    refs = [pd.read_table(REF / (key + ".bed.gz"), header=None, usecols=[0, 1, 2]) for key in ENCODE]
    rows = []
    matrix = META_PWM.index[META_PWM.matrix == "MA0139.1"].item()
    for b in BLOCKS.itertuples():
        _, hits = genome(b.chrom)
        p = hits["start"][hits["motif"] == matrix] + WIDTH[matrix] // 2
        p = np.unique(p[(p >= b.start) & (p < b.end)])
        frame = pd.DataFrame(dict(cluster=b.cluster, chrom=b.chrom, CTCF=p))
        for key, ref in zip(ENCODE, refs):
            peaks = ref[ref[0] == "chr" + str(b.chrom)]
            frame[key] = (
                np.searchsorted(np.sort(peaks[1]), p, side="right")
                > np.searchsorted(np.sort(peaks[2]), p, side="right")
            ).astype(int)
        frame["support"] = frame[ENCODE].sum(axis=1)
        rows.append(frame)
    out = pd.concat(rows, ignore_index=True)
    save(out, "anchors")
    return out


def pairs(anchors):
    parts = []
    for c in range(1, 23):

        def read(k):
            with np.load(CACHE / "molecules" / f"{k}_{c}.npz") as z:
                data = z["heads"][:, :7]
            df = pd.DataFrame(data, columns=["sample", "read", k, k + "_island", k + "_n", k + "_m", k + "_h"])
            df[k + "_pct"] = 100 * (df[k + "_m"] + df[k + "_h"]) / df[k + "_n"]
            return df

        x = read("TSS").merge(read("CTCF"), on=["sample", "read"])
        x["distance"] = (x.TSS - x.CTCF).abs()
        parts.append(x[x.distance.between(1000, 10000)].assign(chrom=c))
    all_pairs = pd.concat(parts, ignore_index=True)
    all_pairs["sample"] = META["sample"].values[all_pairs["sample"]]
    all_pairs = all_pairs.merge(META[["sample", "group", "donor"]], on="sample", validate="m:1")
    all_pairs = all_pairs.sort_values(["distance", "TSS", "CTCF"])
    f = all_pairs.merge(
        HOX[["chrom", "pos", "gene"]], left_on=["chrom", "TSS"], right_on=["chrom", "pos"]
    ).drop(columns="pos")
    f = f.merge(anchors[["chrom", "CTCF", "support"]], on=["chrom", "CTCF"], how="left", validate="m:1")
    f["cluster"] = f.gene.str[:4]
    f["closest"] = ~f.duplicated(["sample", "read"])
    f["molecule"] = pd.factorize(pd.MultiIndex.from_frame(f[["sample", "read"]]))[0] + 1
    save(f.drop(columns="read"), "hox_pairs")
    a = all_pairs.drop_duplicates(["sample", "read"]).copy()
    a["outside"] = (a.CTCF_island == 0) & (a.TSS_island == 0)
    a["state"] = np.select([a.TSS_pct <= 20, a.TSS_pct >= 80], ["Low", "High"], "Intermediate")
    a["compartment"] = np.where(a.group == "CNS", "CNS tissue", "Blood and marrow")
    # Pool only libraries from the same donor. Preserve case codes on the two focal donors.
    rows = []
    for (cohort, donor), d in a.groupby(["compartment", "donor"]):
        x = d[d.outside]
        record = dict(
            cohort=cohort,
            donor=donor,
            sample=" / ".join(sorted(d["sample"].unique())),
            group=d.group.iat[0],
            molecules=len(d),
            outside=len(x),
        )
        for tag in ["Low", "High"]:
            g = x[x.state == tag]
            record[tag] = len(g)
            record[tag + "_pct"] = g.CTCF_pct.mean()
        # Compare the same promoter and motif in repeated molecules. Correlations
        # use all promoter fractions. Each informative locus needs variation at both ends.
        g = x.groupby(["chrom", "TSS", "CTCF"])
        flds = ["TSS_pct", "CTCF_pct"]
        good = (g[flds].transform("nunique") >= 2).all(axis=1)
        record["repeated"] = len(x[good].drop_duplicates(["chrom", "TSS", "CTCF"]))
        y = (x[flds] - g[flds].transform("mean")).loc[good]
        record["within_r"] = y.TSS_pct.corr(y.CTCF_pct) if len(y) > 1 else np.nan
        rows.append(record)
    focal = a[a.outside & a["sample"].isin(CASES)].copy()
    for var in ["TSS", "CTCF"]:
        focal[var + "_bin"] = (focal[var + "_pct"] // 10).clip(upper=9).astype(int)
    save(focal.groupby(["sample", "TSS_bin", "CTCF_bin"]).size().reset_index(name="molecules"), "pair_bins")
    z = pd.DataFrame(rows)
    save(z, "paired_donors")
    tests = []
    for cohort, g in z.groupby("cohort"):
        g = g[(g.Low >= 5) & (g.High >= 5)]
        tests.append(
            dict(
                cohort=cohort,
                donors=len(g),
                low_mean=g.Low_pct.mean(),
                high_mean=g.High_pct.mean(),
                higher=(g.High_pct > g.Low_pct).sum(),
                p=wilcoxon(g.High_pct, g.Low_pct).pvalue,
            )
        )
    t = pd.DataFrame(tests)
    t["q"] = false_discovery_control(t.p)
    save(t, "paired_tests")
    print(t.to_string(index=False))
    print(z[z["sample"].isin(CASES)].to_string(index=False))
    print(
        f[(f.cluster == "HOXB") & f["sample"].isin(CASES)][
            ["sample", "molecule", "gene", "TSS", "CTCF", "support", "TSS_pct", "CTCF_pct"]
        ]
        .round(2)
        .to_string(index=False)
    )
    return f


def measurements(pairs, anchors):
    # Count every confident dyad once per read. Both bases must fit in the cluster.
    # A CpG is assigned to the closest HOX transcription start within 1 kb.
    profiles = []
    selected = []
    for b in BLOCKS.itertuples():
        sites = HOX[HOX.chrom == b.chrom].sort_values("pos")
        centers = sites.pos.values
        for r in META.itertuples():
            a = positions(r.sample)
            l, h = np.searchsorted(a["chr"], [b.chrom, b.chrom + 1])
            calls = a[l:h]
            calls = calls[(calls["pos"] >= b.start) & (calls["pos"] < b.end - 1)]
            conf = states(calls)
            d = (
                pd.DataFrame(
                    dict(
                        sample=r.sample,
                        donor=r.donor,
                        group=r.group,
                        chrom=b.chrom,
                        cluster=b.cluster,
                        read=calls["read"],
                        pos=calls["pos"],
                        state=conf,
                    )
                )
                .query("state>0")
                .copy()
            )
            nearest = abs(d.pos.to_numpy()[:, None] - centers).argmin(axis=1)
            offsets = d.pos.to_numpy() - centers[nearest]
            d["gene"] = np.where((offsets >= -1000) & (offsets < 999), sites.gene.values[nearest], "")
            d["m"] = d.state.eq(2).astype(int)
            d["h"] = d.state.eq(3).astype(int)
            d["n"] = 1
            profiles.append(d)
            if r.sample in CASES:
                ids = pairs[(pairs["sample"] == r.sample) & (pairs.cluster == b.cluster)][
                    ["read", "molecule"]
                ].drop_duplicates()
                selected.append(
                    d.merge(ids, on="read")[["sample", "cluster", "chrom", "pos", "state", "molecule"]]
                )
    calls = pd.concat(profiles, ignore_index=True)
    tracks = pd.concat(selected, ignore_index=True)
    save(tracks, "tracks")
    cols = ["cluster", "group", "donor"]

    def summary(df, keys):
        v = (
            df.groupby(keys)
            .agg(
                calls=("n", "size"),
                m=("m", "sum"),
                h=("h", "sum"),
                sites=("pos", "nunique"),
                molecules=("mol", "nunique"),
            )
            .reset_index()
        )
        v["pct"] = 100 * (v.m + v.h) / v.calls
        return v

    calls["mol"] = pd.factorize(pd.MultiIndex.from_frame(calls[["sample", "read"]]))[0]
    promoter = calls[calls.gene != ""]
    by_gene = summary(promoter, cols + ["gene"])
    save(by_gene, "hox_promoters")
    clusters = pd.concat(
        [
            summary(data, cols).assign(region=label)
            for data, label in [(calls, "Cluster"), (promoter, "Promoters")]
        ]
    )
    save(clusters, "cluster_rates")
    bins = calls[calls["sample"].isin(CASES)].copy()
    bins["start"] = bins.pos // 2000 * 2000
    view = summary(bins, ["sample", "cluster", "chrom", "start"])
    save(view, "hox_profiles")
    print(clusters.query("donor in ['LocalStudyd0819eb624c4dbe5','LocalStudy8340752b7bcb84ca']").to_string(index=False))
    tests = []
    for (cluster, region), g in clusters[clusters.sites >= 20].groupby(["cluster", "region"]):
        for first, second in [
            ("AML", "Control"),
            ("ALL", "Control"),
            ("AML", "ALL"),
            ("CNS", "AML"),
            ("CNS", "ALL"),
        ]:
            a, b = [g.loc[g.group == k, "pct"].to_numpy() for k in [first, second]]
            y = np.r_[a, b]
            diff = p = np.nan
            n = 0
            if min(len(a), len(b)) >= 3:
                ids = np.array(list(combinations(range(len(y)), len(a))))
                diff = a.mean() - b.mean()
                s = y[ids].sum(axis=1)
                null = s / len(a) - (y.sum() - s) / len(b)
                p = (abs(null) >= abs(diff) - 1e-10).mean()
                n = len(null)
            tests.append(
                dict(
                    cluster=cluster,
                    region=region,
                    first=first,
                    second=second,
                    n1=len(a),
                    n2=len(b),
                    avg1=a.mean() if len(a) else np.nan,
                    avg2=b.mean() if len(b) else np.nan,
                    delta=diff,
                    assignments=n,
                    p=p,
                )
            )
    t = pd.DataFrame(tests)
    ok = t.p.notna()
    t.loc[ok, "q"] = false_discovery_control(t.loc[ok, "p"])
    save(t, "hox_tests")
    print(t.nsmallest(10, "p").to_string(index=False))


if __name__ == "__main__":
    features = peaks()
    measurements(pairs(features), features)
