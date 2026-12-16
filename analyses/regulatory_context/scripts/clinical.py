"""Display selected clinical measurements and check an external motif set in local donors."""

from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats
from shared import WORK

HOME = Path(__file__).resolve().parents[1]
CLIN = HOME.parent / "clinical_associations/results"
OUT = HOME / "results"
SRC = HOME.parents[1] / "Fig5/source_data"


def store(x, stem):
    x.to_csv(OUT / f"{stem}.tsv", sep="\t", index=False, float_format="%.11g")


def values(x, public):
    ref = pd.read_table(SRC / "tf_reference.tsv").query("hits>0")
    if public:
        order = pd.read_table(HOME.parent / "external_methylomes/results/cohort.tsv").query(
            "blood_or_marrow"
        )["sample"]
        assert order.tolist() == x.index.tolist()
        a = np.load(WORK / "motif_counts.npy")[:, ref.index].transpose(0, 2, 1, 3)
        n, m, h = a.transpose(3, 0, 1, 2)
        center, flank = 100 * (m + h) / n
    else:
        z = pd.read_table(SRC / "tf_native.tsv")

        def rate(name):
            k = 100 * (z[name + "_m"] + z[name + "_h"]) / z[name + "_n"]
            return (
                z.assign(y=k)
                .pivot(index="sample", columns="matrix", values="y")
                .loc[x.index, ref.matrix]
                .values
            )

        center, flank = rate("center"), rate("flank")
    return pd.DataFrame(center - flank, index=x.index, columns=ref.matrix)


def main():
    t = pd.read_csv(CLIN / "tests.csv.gz", low_memory=False)
    local = pd.read_table(CLIN / "molecules.tsv").set_index("sample")
    public = pd.read_table(CLIN / "external_clinical.tsv").set_index("sample")
    a = values(local, False)
    b = values(public, True)
    sites = pd.read_pickle(WORK / "loci.pkl")
    results = []
    for family, exposure, prefix, label in [
        ("Motif local", "b_eb50", "MA1643.1|NFIB|modified|center_minus_flank", "NFIB"),
        ("Motif external", "b_eb50", "MA1643.1|NFIB|modified|center_minus_flank", "NFIB"),
        ("Site external", "aspirate_blasts", "CTCF|chr1:154807276|KCNN3", "KCNN3"),
        ("Site external", "aspirate_blasts", "ZEB2|chr17:30824998|CRLF3", "CRLF3"),
    ]:
        (row,) = t[
            (t.exposure == exposure) & (t.feature == prefix) & (t.family == family)
        ].itertuples()
        study = "This Study" if family.endswith("local") else "GSE280090"
        data = local if study == "This Study" else public
        if label == "NFIB":
            y = (a if study == "This Study" else b)["MA1643.1"]
        else:
            anchor, locus, gene = prefix.split("|")
            hit = sites[(sites.anchor == anchor) & (sites.locus == locus) & (sites.gene == gene)]
            assert len(hit) == 1
            y = hit.iloc[0][public.index].astype(float)
        r = pd.DataFrame(dict(exposure_value=data[exposure], measurement=y)).dropna()
        r["upper"] = (r.exposure_value > row.split).astype(int)
        low = r[r.upper == 0].measurement
        high = r[r.upper == 1].measurement
        assert (len(low), len(high)) == (row.n_low, row.n_high)
        np.testing.assert_allclose(stats.ttest_ind(low, high).pvalue, row.p, rtol=1e-6)
        np.testing.assert_allclose(
            stats.pearsonr(r.exposure_value, r.measurement).statistic, row.r, rtol=1e-6
        )
        results.append(
            r.reset_index().assign(
                study=study,
                feature=prefix,
                display=label,
                exposure=exposure,
                split=row.split,
                p=row.p,
                q=row.q,
                r=row.r,
                q_r=row.q_r,
            )
        )
    store(pd.concat(results), "examples")

    # Use all externally significant pooled center–flank contrasts. No local effect filters.
    hits = (
        t[
            (t.family == "Motif external")
            & (t.exposure == "B_ALL_vs_AML")
            & t.feature.str.endswith("|modified|center_minus_flank")
            & (t.q < 0.05)
        ]
        .sort_values("p")
        .copy()
    )
    hits["matrix"] = hits.feature.str.split("|").str[0]
    hits["factor"] = hits.feature.str.split("|").str[1]
    q = t[(t.exposure == "ALL_vs_AML") & (t.family == "Motif local")].set_index("feature")
    d = local.dropna(subset=["ALL_vs_AML"])
    A = a.loc[d.index, hits.matrix].to_numpy()
    y = d.ALL_vs_AML.values == 1

    def delta(labels):
        return A[labels].mean(0) - A[~labels].mean(0)

    result = hits[["matrix", "factor", "difference", "ci_low", "ci_high", "q", "p"]].copy()
    row = q.loc[hits.feature]
    for key in ["difference", "ci_low", "ci_high", "q", "p"]:
        result["local_" + key] = row[key].values
    np.testing.assert_allclose(delta(y), result.local_difference)
    store(result, "motif_transfer")
    sign = np.sign(result.difference).values
    rows = []
    for ii in combinations(range(len(d)), sum(y)):
        g = np.isin(np.arange(len(d)), ii)
        diff = delta(g) * sign
        rows.append(
            dict(
                observed=np.array_equal(g, y), aligned_mean=diff.mean(), concordant=(diff > 0).sum()
            )
        )
    null = pd.DataFrame(rows)
    obs = null[null.observed].iloc[0]
    null["p"] = (abs(null.aligned_mean) >= abs(obs.aligned_mean) - 1e-10).mean()
    null["concordance_p"] = (null.concordant >= obs.concordant).mean()
    store(null, "motif_permutations")
    print(
        result[["factor", "difference", "q", "local_difference", "local_q"]].to_string(index=False)
    )
    print(null[null.observed])


if __name__ == "__main__":
    main()
