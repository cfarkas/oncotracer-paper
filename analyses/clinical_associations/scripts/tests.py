"""Two-sided, donor-level tests. Keep null results and flags for non-estimable tests."""

import numpy as np
import pandas as pd
from scipy import stats
from common import PAPER, WORK, write, result

LOCAL = ["b_eb50", "ALL_vs_AML", "ALL_vs_Control", "AML_vs_Control", "acute_vs_control"]
GLOBAL = [
    "aspirate_blasts",
    "flow_blasts",
    "biopsy_blasts",
    "b_eb50",
    "B_ALL_vs_AML",
    "marrow_vs_blood",
    "leukocytes",
    "hemoglobin",
    "platelets",
    "age",
]
TISSUE = [
    "nuclear_color_pct",
    "hematoxylin",
    "eosin",
    "stain_spread",
    "tile_heterogeneity",
    "texture_contrast",
]


def compare(family, exposure, features):
    """One row per predictor and feature, using available samples once per row.

    Do not recompute the median when an individual feature is missing.
    The equal-variance test is the user's requested test. Also keep the t test of
    the continuous slope to avoid basing the result on the arbitrary cut alone.
    """
    x = exposure.dropna().astype(float)
    y = features.loc[x.index].values.astype(float)
    binary = x.nunique() == 2 and set(x.unique()) == {0, 1}
    cut = 0.5 if binary else float(x.median())
    high = x.to_numpy() > cut

    def summarize(v):
        n = np.isfinite(v).sum(0)
        mean = np.nansum(v, axis=0) / n
        ss = np.nansum((v - mean) ** 2, axis=0)
        return n, mean, ss

    n0, m0, u0 = summarize(y[~high])
    n1, m1, u1 = summarize(y[high])
    df = n0 + n1 - 2
    se = np.sqrt((u0 + u1) / df * (1 / n0 + 1 / n1))
    valid = (n0 >= 3) & (n1 >= 3) & (se > 1e-12)
    t = np.where(valid, (m1 - m0) / se, np.nan)
    raw = 2 * stats.t.sf(abs(t), df)
    radius = np.where(valid, stats.t.ppf(0.975, df) * se, np.nan)
    corr = pr = None
    if not binary:
        xx = np.broadcast_to(x.values[:, None], y.shape)
        xx = np.where(np.isfinite(y), xx, np.nan)
        xc = xx - np.nanmean(xx, axis=0)
        yc = y - np.nanmean(y, axis=0)
        ss = np.sqrt(np.nansum(xc**2, axis=0) * np.nansum(yc**2, axis=0))
        corr = np.where((df >= 4) & (ss > 1e-10), np.nansum(xc * yc, axis=0) / ss, np.nan)
        corr = np.clip(corr, -1, 1)
        pr = 2 * stats.t.sf(np.abs(corr) * np.sqrt(df / (1 - corr**2)), df)
    return pd.DataFrame(
        dict(
            family=family,
            exposure=exposure.name,
            feature=features.columns,
            split=cut,
            n_low=n0,
            n_high=n1,
            mean_low=m0,
            mean_high=m1,
            difference=m1 - m0,
            ci_low=m1 - m0 - radius,
            ci_high=m1 - m0 + radius,
            df=df,
            t=t,
            p=raw,
            r=corr if not binary else np.nan,
            p_r=pr if not binary else np.nan,
        )
    )


def bh(z):
    valid = np.isfinite(z)
    t = np.full(len(z), np.nan)
    if valid.any():
        t[valid] = stats.false_discovery_control(z[valid])
    return t


def blocks():
    h = result("lymphoma").set_index("sample")
    for predictor in [
        "age_years",
        "large_B_vs_other",
        "Hodgkin_vs_other",
        "nodal_vs_other",
        "vus_total",
        "imputation_supported_only",
        "limited_ambiguous",
        "cancer_list_vus",
        "core_cancer_vus",
        "missense",
        "synonymous",
        "truncating_or_splice",
        "cancer_vus_pct",
        "mean_depth_x",
        "primary_accepted_events",
        "primary_altered_mb",
    ]:
        yield compare("H&E", h[predictor], h[TISSUE])
    # A missing candidate is not a confirmed reference genotype.
    variants = pd.read_table(
        PAPER / "Fig3/source_data/vus_characterization_all.tsv", usecols=["sample", "variant_id"]
    )
    tab = pd.crosstab(variants["sample"], variants.variant_id).gt(0)
    tab = tab.loc[:, tab.sum(0).between(3, len(h) - 3)].astype(int)
    for variant in tab:
        yield compare("H&E", tab[variant].rename("recorded " + variant), h[TISSUE])
    a = result("molecules").set_index("sample")
    b = result("external_clinical").set_index("sample")
    for key, meta, tests in [("local", a, LOCAL), ("external", b, GLOBAL)]:
        tf = pd.read_pickle(WORK / (key + "_motif.pkl"))
        for k in tests:
            yield compare("Motif " + key, meta[k], tf)
    for k in LOCAL:
        yield compare("Molecule local", a[k], a.loc[:, "CTCF_outside":])
    # Local DNA and diagnostic-episode counts have only one date- and source-matched pair.
    # GSE280090 supplies the assay-specific recorded blast proportions.
    loci = pd.read_pickle(WORK / "loci.pkl")
    values = loci[b.index].T.copy()
    values.columns = loci.anchor + "|" + loci.locus + "|" + loci.gene
    for key in ["aspirate_blasts", "biopsy_blasts", "flow_blasts", "b_eb50", "B_ALL_vs_AML"]:
        yield compare("Site external", b[key], values)
    # Sensitivity screen. Keep lineages separate when an assay has at least ten
    # recorded donors. Both lineages share the same multiplicity correction.
    motifs = pd.read_pickle(WORK / "external_motif.pkl")
    for lineage in ("AML", "B-ALL"):
        for key in ("aspirate_blasts", "biopsy_blasts", "flow_blasts"):
            x = b.loc[b.lineage == lineage, key].dropna().rename(f"{lineage} {key}")
            if len(x) >= 10:
                yield compare("Site stratified", x, values)
                yield compare("Motif stratified", x, motifs)
    for key in ["aspirate_blasts", "biopsy_blasts", "flow_blasts", "B_ALL_vs_AML", "marrow_vs_blood"]:
        yield compare("B fraction external", b[key], b[["b_eb50"]])


def run():
    with np.errstate(invalid="ignore", divide="ignore"):
        a = pd.concat(blocks(), ignore_index=True)
    a["q"] = a.groupby("family", sort=False).p.transform(bh)
    a["q_r"] = a.groupby("family", sort=False).p_r.transform(bh)
    a["q_all"] = bh(a.p.values)
    a["q_r_all"] = bh(a.p_r.values)
    a["status"] = np.where(a.p.isna(), "Insufficient group size or variation", "Tested")
    assert not a.duplicated(["family", "exposure", "feature"]).any()
    summary = (
        a.groupby("family")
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
    print(write(summary, "summary").to_string(index=False), flush=True)
    a.to_pickle(WORK / "tests.pkl")

    return a


if __name__ == "__main__":
    run()
