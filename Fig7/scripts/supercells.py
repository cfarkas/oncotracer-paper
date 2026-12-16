"""Pool individual Amethyst PBMC methylomes with PCA, a neighbor graph and Walktrap."""

import subprocess
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from sklearn.manifold import TSNE
from sklearn.metrics import balanced_accuracy_score, f1_score
from atlas import HERE, SC, WORK, save


def load():
    meta = pd.read_table(SC / "source_data/amethyst_reference_cell_split.tsv")
    m = pd.read_table(SC / "inputs/amethyst_single_cell_regions.tsv.gz", index_col=0)
    assert meta.barcode.is_unique and meta.donor.nunique() == 1
    # Published candidate regions were defined in this same donor.
    m = m[~m.index.str.startswith(("chrX_", "chrY_"))]
    x = m[meta.barcode].T.to_numpy(dtype=float) / 100
    tr = meta.split.eq("train").values
    assert (tr.sum(), (~tr).sum()) == (2511, 627)
    use = np.isfinite(x[tr]).sum(axis=0) >= 50
    return x[:, use], meta.cell_type.to_numpy(), tr, m.index[use].to_numpy(dtype=str)


def partitions(z):
    pcs = PCA(n_components=20, svd_solver="randomized", random_state=517).fit_transform(z)
    graph = NearestNeighbors(n_neighbors=10).fit(pcs).kneighbors_graph()
    i, j = graph.nonzero()
    path = WORK / "neighbors.tsv"
    np.savetxt(path, np.c_[i + 1, j + 1], fmt="%d")
    target = WORK / "supercell_ids.tsv"
    subprocess.run(["/usr/bin/Rscript", HERE / "scripts/group.R", path, target], check=True)
    sets = np.loadtxt(target, dtype=int) - 1
    assert len(sets) == len(z) and len(np.unique(sets)) == 126
    # The two-dimensional display plays no role in grouping or prediction.
    xy = TSNE(
        n_components=2, perplexity=35, random_state=517, init="pca", learning_rate="auto", n_jobs=1
    ).fit_transform(pcs)
    return sets, xy


def main():
    x, y, tr, positions = load()
    means = np.nanmean(x[tr], axis=0)
    z = normalize(np.nan_to_num(x - means))
    sets, xy = partitions(z[tr])
    labels = np.unique(y[tr])
    groups = pd.DataFrame(
        dict(group=sets, cell=y[tr], x=xy[:, 0], y=xy[:, 1], covered=np.isfinite(x[tr]).sum(1))
    )
    save(groups, "reference_cells")
    # Only now assign the majority annotation to each group.
    a = pd.crosstab(groups.group, groups.cell)
    n = a.sum(axis=1)
    names = a.idxmax(axis=1).to_numpy()
    meta = groups.groupby("group")[["x", "y"]].mean()
    meta = meta.assign(size=n, majority=names, purity=a.max(axis=1) / n)
    mean = []
    counts = []
    for i in a.index:
        v = x[tr][sets == i]
        denom = np.isfinite(v).sum(axis=0)
        mean.append(np.nansum(v, axis=0) / np.where(denom > 0, denom, np.nan))
        counts.append(denom)
    mean = np.array(mean)
    meta["observed_regions"] = np.isfinite(mean).sum(axis=1)
    save(meta.join(a).reset_index(), "supercells")
    np.savez_compressed(
        WORK / "supercells.npz", methylation=mean, n=np.array(counts), regions=positions
    )
    # Compare a nearest-cell query with a nearest-group query under the same cosine distance.
    rows = []
    matrices = []
    for name, centroids, classes in [
        ("Individual", z[tr], y[tr]),
        ("SuperCell", normalize(np.nan_to_num(mean - means)), names),
    ]:
        pred = classes[(z[~tr] @ centroids.T).argmax(axis=1)]
        truth = y[~tr]
        for c in labels:
            for d in labels:
                matrices.append(
                    dict(method=name, actual=c, prediction=d, count=((truth == c) & (pred == d)).sum())
                )
        rows.append(
            dict(
                method=name,
                cells=len(truth),
                correct=(truth == pred).sum(),
                balanced_recall=balanced_accuracy_score(truth, pred),
                macro_f1=f1_score(truth, pred, average="macro"),
                regions=len(positions),
                median_observed=np.median(
                    groups.covered if name == "Individual" else meta.observed_regions
                ),
            )
        )
    save(pd.DataFrame(rows), "supercell_metrics")
    save(pd.DataFrame(matrices), "supercell_confusion")
    print("Group sizes", n.describe().round(1).to_dict(), "purity", a.max(axis=1).sum() / n.sum())
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
