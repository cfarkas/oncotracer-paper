"""Keep continuously measured exposures, plotted values, missingness and sensitivity checks together."""

from common import PAPER, WORK, write, result, np, pd
from scipy import stats


def plot_data():
    test = pd.read_pickle(WORK / "tests.pkl")
    full = pd.read_pickle(WORK / "loci.pkl")
    cohorts = {
        "local": result("molecules").set_index("sample"),
        "external": result("external_clinical").set_index("sample"),
        "lymphoma": result("lymphoma").set_index("sample"),
    }
    local, public = [pd.read_pickle(WORK / (k + "_motif.pkl")) for k in ["local", "external"]]
    rows = []

    def add(name, source, exposure, feature, family, values=None):
        a = cohorts[source]
        if isinstance(values, pd.DataFrame):
            values = values[feature]
        elif values is None:
            values = a[feature]
        x = a[exposure]
        frame = pd.DataFrame({"exposure_value": x, "measurement": values.reindex(x.index)}).dropna()
        r = test[(test.family == family) & (test.feature == feature) & (test.exposure == exposure)].iloc[0]
        frame["upper"] = (frame.exposure_value > r.split).astype(int)
        assert (frame.upper.sum(), len(frame) - frame.upper.sum()) == (r.n_high, r.n_low)
        rows.append(
            frame.rename_axis("sample")
            .reset_index()
            .assign(panel=name, source=source, family=family, exposure=exposure, feature=feature)
        )

    for k, exposure, feature in [
        ("3_age", "age_years", "nuclear_color_pct"),
        ("3_family", "large_B_vs_other", "nuclear_color_pct"),
        ("3_vus", "vus_total", "nuclear_color_pct"),
        ("3_cancer", "cancer_list_vus", "tile_heterogeneity"),
        ("3_cna", "primary_accepted_events", "nuclear_color_pct"),
        ("3_depth", "mean_depth_x", "nuclear_color_pct"),
    ]:
        add(k, "lymphoma", exposure, feature, "H&E")
    ebf = "MA1604.1|Ebf2|modified|center_minus_flank"
    add("6_local", "local", "b_eb50", ebf, "Motif local", local)
    add("6_external", "external", "b_eb50", ebf, "Motif external", public)
    add(
        "6_znf",
        "external",
        "aspirate_blasts",
        "MA0088.2|ZNF143|modified|center_minus_flank",
        "Motif external",
        public,
    )
    add("7_islands", "local", "b_eb50", "CTCF_island_contrast", "Molecule local")
    for short, anchor, at, assay in [
        ("6_nadk", "ZEB2", "chr1:1758996", "flow"),
        ("7_ctcf", "CTCF", "chr7:153886327", "flow"),
        ("7_tss", "TSS", "chr7:153887334", "flow"),
        ("7_sphkap", "TSS", "chr2:228181687", "aspirate"),
        ("7_rgs", "TSS", "chr5:64506015", "aspirate"),
        ("7_rgs_flow", "TSS", "chr5:64506015", "flow"),
    ]:
        site = full[(full.anchor == anchor) & (full.locus == at)].iloc[0]
        add(
            short,
            "external",
            assay + "_blasts",
            f"{anchor}|{at}|{site.gene}",
            "Site external",
            site[public.index].astype(float),
        )
    a = write(pd.concat(rows, ignore_index=True), "plots")
    summary = []
    rng = np.random.default_rng(967588)
    for name, g in a.groupby("panel", sort=False):
        first = g.iloc[0]
        r = (
            test[
                (test.family == first.family)
                & (test.feature == first.feature)
                & (test.exposure == first.exposure)
            ]
            .iloc[0]
            .to_dict()
        )
        x = g.exposure_value.to_numpy()
        y = g.measurement.to_numpy()
        lo = y[g.upper == 0]
        hi = y[g.upper == 1]
        np.testing.assert_allclose(stats.ttest_ind(hi, lo).statistic, r["t"], rtol=1e-8)
        if len(np.unique(x)) > 2:
            np.testing.assert_allclose(stats.pearsonr(x, y).statistic, r["r"], rtol=1e-8)
        # The follow-up checks describe stability and do not select significance.
        r["welch_p"] = stats.ttest_ind(hi, lo, equal_var=False).pvalue
        loo = [np.corrcoef(np.delete(x, i), np.delete(y, i))[0, 1] for i in range(len(x))]
        r["min_loo_r"], r["max_loo_r"] = min(loo), max(loo)
        r["spearman"] = stats.spearmanr(x, y).statistic
        ranks = stats.rankdata(x) - np.mean(stats.rankdata(x))
        rky = stats.rankdata(y) - np.mean(stats.rankdata(y))
        extreme = 0
        for _ in range(10):
            shuffled = rng.permuted(np.tile(rky, (10000, 1)), axis=1)
            extreme += np.count_nonzero(abs(shuffled @ ranks) >= abs(ranks @ rky) - 1e-10)
        r["rank_permutation_p"] = (1 + extreme) / 100001
        m = cohorts[first.source].loc[g["sample"]]
        # Compare like lineages and account for the amount of sequence available.
        if first.source == "external":
            z = pd.DataFrame(
                dict(
                    log_calls=np.log(m.mapped_calls),
                    B_ALL=m.lineage.eq("B-ALL"),
                    AML=m.lineage.eq("AML"),
                    blood=m.material.eq("PB"),
                    age=m.age,
                )
            )
        elif first.source == "local":
            z = pd.DataFrame(
                dict(log_depth=np.log(m.mean_depth_x), ALL=m.group.eq("ALL"), AML=m.group.eq("AML"))
            )
        else:
            z = m[["large_B_vs_other", "mean_depth_x", "age_years"]].drop(
                columns=first.exposure, errors="ignore"
            )
        Z = np.column_stack([np.ones(len(m)), z.to_numpy(float)])
        xy = np.column_stack([x, y])
        rx, ry = (xy - Z @ np.linalg.lstsq(Z, xy, rcond=None)[0]).T
        df = len(m) - np.linalg.matrix_rank(Z) - 1
        corr = np.corrcoef(rx, ry)[0, 1]
        r["partial_r"] = corr
        r["partial_p"] = 2 * stats.t.sf(abs(corr) * np.sqrt(df / (1 - corr**2)), df)
        r["panel"] = name
        r["adjustment"] = " + ".join(z.columns)
        summary.append(r)
    q = write(pd.DataFrame(summary), "sensitivity")
    print(
        q[
            [
                "panel",
                "split",
                "mean_low",
                "mean_high",
                "p",
                "q",
                "r",
                "q_r",
                "spearman",
                "rank_permutation_p",
                "partial_r",
                "partial_p",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.3g}")
    )
    # Distinguish repeated overlapping clinical assays from independent replication.
    significant = test.query("family=='Site external' and (q<0.05 or q_r<0.05)").copy()
    significant["locus"] = significant.feature.str.split("|").str[1]
    print("Raw sites", len(significant), significant.locus.nunique())
    summary = (
        test.groupby(["family", "exposure"], sort=False)
        .agg(
            attempted=("feature", "size"),
            tested=("p", "count"),
            raw_p05=("p", lambda x: (x < 0.05).sum()),
            t_q05=("q", lambda x: (x < 0.05).sum()),
            corr_tested=("p_r", "count"),
            corr_q05=("q_r", lambda x: (x < 0.05).sum()),
        )
        .reset_index()
    )
    write(summary, "by_exposure")


if __name__ == "__main__":
    plot_data()
