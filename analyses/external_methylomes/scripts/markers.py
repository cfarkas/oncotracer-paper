"""Use the same published sites and sample-specific paired reference as in Supplementary Figure 6E."""

from shared import RAW, SOURCE, OUT, save, grid, data, pd, np
from cohorts import blood
from scipy.stats import mannwhitneyu


def marker_map():
    ref = pd.read_table(SOURCE / "blast_reference.tsv").query("status=='retained'").copy()
    coords = grid()
    mapped = []
    for chrom, group in ref.groupby("chrom"):
        c = int(chrom[3:])
        left, right = coords[:, 0].searchsorted([c, c + 1])
        i = left + coords[left:right, 1].searchsorted(group.start.to_numpy())
        np.testing.assert_array_equal(coords[i, 1], group.start)
        mapped.append(group.assign(ordinal=i, direct_hg19=coords[i, 2] == group.pos1_hg19.to_numpy() - 1))
    return pd.concat(mapped).sort_values("ordinal").reset_index(drop=True)


def benchmark():
    ref = marker_map()
    mapping = pd.read_table(OUT / "mapping.tsv").set_index("sample")
    normals = ref.normal_beta.to_numpy()
    target = pd.read_table(SOURCE / "layer_inputs.tsv").groupby("depth").calls.median()
    rows = []

    def add(study, sample, lineage, material, n, k, depth, rep):
        measured = n > 0
        mask = measured & np.isfinite(normals)
        assert mask.sum() > 0
        obs = 100 * np.mean(k[mask] / n[mask])
        reference = 100 * normals[mask].mean()
        rows.append(
            dict(
                study=study,
                sample=sample,
                lineage=lineage,
                material=material,
                depth=depth,
                draw=rep,
                measured=measured.sum(),
                paired=mask.sum(),
                observed_pct=obs,
                normal_pct=reference,
                difference_pp=obs - reference,
            )
        )

    for row in blood().query("blood_or_marrow").itertuples():
        n, m, h = data(row.sample)[ref.ordinal].astype(int).T
        # Keep only the exact hg19 dyads in the original marker list.
        n[~ref.direct_hg19] = 0
        k = np.where(n > 0, m + h, 0)
        add(row.study, row.sample, row.lineage, row.material, n, k, "full", 0)
        rng = np.random.default_rng(250801 + int(row.sample[3:]))
        for depth, count in target.items():
            p = count / mapping.loc[row.sample, "mapped_calls"]
            for draw in range(12):
                modified = rng.binomial(k, p)
                total = modified + rng.binomial(n - k, p)
                add(row.study, row.sample, row.lineage, row.material, total, modified, str(depth), draw)
    # Single-mark and probe-only files serve as assay context, never as leukemia controls.
    for s in mapping.index[mapping.study == "GSE304784"]:
        n, m, h = data(s)[ref.ordinal].astype(int).T
        assert not h.any()
        add("GSE304784", s, "PBMC", "PBMC", n, m, "full", 0)
    alma = pd.read_csv(RAW / "ALMA/alma.csv.gz", index_col="name").reindex(ref.probe)
    for s, beta in alma.items():
        add(
            "ALMA v0.2.0",
            s,
            "ALMA",
            s.split("_")[-1],
            beta.notna().to_numpy(int),
            beta.fillna(0).to_numpy(),
            "full",
            0,
        )
    a = save(pd.DataFrame(rows), "marker_draws")
    b = a.groupby(["study", "sample", "lineage", "material", "depth"], as_index=False).agg(
        draws=("draw", "size"),
        measured=("measured", "mean"),
        paired=("paired", "mean"),
        observed_pct=("observed_pct", "mean"),
        normal_pct=("normal_pct", "mean"),
        difference_pp=("difference_pp", "mean"),
        sd_pp=("difference_pp", "std"),
    )
    save(b, "markers")
    local = (
        pd.read_table(SOURCE / "all_signature.tsv")
        .rename(columns={"group": "lineage"})
        .assign(study="This Study", depth="full")
    )
    print(
        b.query("depth=='full'")
        .groupby(["study", "lineage"])[["paired", "observed_pct", "difference_pp"]]
        .median()
    )
    tests = []
    for (study, depth), g in pd.concat([local, b[b.study == "GSE280090"]]).groupby(["study", "depth"]):
        all_label = "ALL" if study == "This Study" else "B-ALL"
        for matrix in ["All", "BM", "PB"] if study == "GSE280090" else ["All"]:
            f = g if matrix == "All" else g[g.material == matrix]
            x, y = [f[f.lineage == label].difference_pp.to_numpy() for label in [all_label, "AML"]]
            r = mannwhitneyu(x, y, alternative="two-sided", method="exact")
            tests.append(
                dict(
                    study=study,
                    depth=depth,
                    material=matrix,
                    group=all_label,
                    n_all=len(x),
                    n_aml=len(y),
                    median_all=np.median(x),
                    median_aml=np.median(y),
                    auc=r.statistic / (len(x) * len(y)),
                    p=r.pvalue,
                )
            )
    print(save(pd.DataFrame(tests), "marker_tests").to_string(index=False))


if __name__ == "__main__":
    benchmark()
