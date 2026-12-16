"""Probe-only sensitivity test of the microglial signal in three public CNS series."""

import sys
from itertools import permutations
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata, spearmanr, false_discovery_control
from atlas import ROOT, WORK, windows, save
from associations import CNS, MATCH, get
from cns_inputs import annotation, CALLS, WORK as DATA

sys.path.insert(0, str(ROOT / "Fig4/cns_fine"))
from analyze import simplex_qp


def check_sites():
    # The Sturgeon manifest labels the forward cytosine one-based. Require the
    # entire dyad to match hg38 before intersecting any marker or regional bin.
    pos = pd.read_table(
        CALLS / "LocalStudya2d6a6a8276176f8/bed/merged_probes_methyl_calls.txt",
        dtype={"chr": str},
        usecols=["chr", "start", "ID_REF"],
    )
    assert pos.ID_REF.equals(annotation.ID_REF)
    pos["chrom"] = "chr" + pos.chr
    pos["start"] -= 1
    grid = np.load(WORK / "public/work/coordinate_grid.npy", mmap_mode="r")
    ok = np.zeros(len(pos), bool)
    for k in range(1, 23):
        a, b = grid[:, 0].searchsorted([k, k + 1])
        i = pos.index[pos.chr == str(k)]
        ok[i] = np.isin(pos.loc[i, "start"], grid[a:b, 1])
    ok &= ~pos.duplicated(["chrom", "start"], keep=False)
    good = pos.loc[ok].reset_index()
    ref = pd.read_table(ROOT / "Fig4/inputs/brain_tian.tsv")
    common = good.merge(ref, on=["chrom", "start"], validate="one_to_one")
    assert len(common) > 780
    locations = windows(good)
    reg = sparse.load_npz(WORK / "reference.npz")
    assert reg[:, windows(common)].nnz == 0
    print("Matched CpGs", len(good), "Tian probes", len(common))
    return good["index"].values, common, reg[:, locations]


def samples(k):
    d = pd.read_table(DATA / (k + ".tsv"))
    x = sparse.load_npz(DATA / (k + ".npz")).astype("i4")
    if k == "GSE289246":
        # The release includes multiple organs. Use only CNS and nerve-sheath entities.
        keep = d.diagnosis.str.contains(
            "astrocytoma|glioma|glioblastoma|meningioma|schwannoma|medulloblastoma|ependymoma|pineal|pituicytoma",
            case=False,
            na=False,
        )
        d = d.loc[keep].reset_index(drop=True)
        x = x[keep.to_numpy()]
        assert len(d) == 42
    idx, units = pd.factorize(d.unit)
    merge = sparse.csr_matrix((np.ones(len(idx), "i4"), (idx, np.arange(len(idx)))))
    y = (merge @ x).sign()
    y.eliminate_zeros()
    return units, y


def stats(x, y, rng):
    a = rankdata(x)
    b = rankdata(y)
    a -= a.mean()
    b -= b.mean()
    rho = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    if len(a) <= 9:
        p = np.asarray(list(permutations(range(len(a)))), dtype="i1")
        value = (np.abs(a[p] @ b) >= abs(a @ b) - 1e-9).mean()
    else:
        p = np.argsort(rng.random((100000, len(x))), axis=1)
        value = (1 + (np.abs(a[p] @ b) >= abs(a @ b) - 1e-9).sum()) / (len(p) + 1)
    keep = np.arange(len(a))
    leave = [spearmanr(x[keep != i], y[keep != i]).statistic for i in keep]
    return dict(rho=rho, p=value, leave_min=min(leave), leave_max=max(leave))


def main():
    ids, common, reg = check_sites()
    templates = common[list(CNS.values())].to_numpy()
    ref = (
        get("reference_cell_factors")
        .query('domain=="CNS" and eligible')
        .pivot(index="subtype", columns="factor", values="difference_pp")
    )
    full = get("scri_pro_regions").factor
    pattern = pd.DataFrame({k: ref.loc[MATCH[k]].mean() for k in CNS})
    micro = pattern.Microglia - pattern.mean(axis=1)
    summary = []
    details = []
    rng = np.random.default_rng(5331)
    for k in ["This Study", "GSE209865", "GSE255044", "GSE289246"]:
        units, x = samples(k)
        d = x[:, common["index"].values].toarray()
        n = (d != 0).sum(1)
        use = n >= 50
        y = []
        for row in d[use]:
            seen = row != 0
            a = templates[seen]
            assert np.linalg.matrix_rank(a[:, 1:] - a[:, :1]) == 6
            y.append(simplex_qp(a.T @ a / len(a), a.T @ (row[seen] > 0) / len(a))[1])
        s = x[use][:, ids]
        count = (abs(s) @ reg.T).toarray()
        positive = ((s > 0).astype("i4") @ reg.T).toarray()
        left, right = np.split(count, 2, axis=1)
        valid = (np.minimum(left.min(0), right.min(0)) >= 20) & full.isin(micro.index)
        a, b = np.split(100 * positive / np.maximum(1, count), 2, axis=1)
        diff = (a - b)[:, valid]
        score = micro.loc[full[valid]].to_numpy()
        score -= score.mean()
        assert len(score) >= 30 and len(y) >= 5
        proj = (diff - diff.mean(axis=0)) @ score / (score @ score)
        row = dict(
            study=k,
            available=len(x.indptr) - 1,
            eligible=len(y),
            factors=len(score),
            **stats(np.asarray(y), proj, rng)
        )
        details.append(
            pd.DataFrame(dict(study=k, unit=units[use], markers=n[use], fraction=y, score=proj))
        )
        summary.append(row)
    tab = pd.DataFrame(summary)
    public = tab.study != "This Study"
    tab.loc[public, "q"] = false_discovery_control(tab.loc[public, "p"])
    save(tab, "microglia_replication")
    save(pd.concat(details), "microglia_public_scores")
    t = get("lineage_scores").query('cell=="Microglia"')
    st = stats(t.fraction.values, t.projection.values, rng)
    save(pd.DataFrame([st]), "microglia_local_sensitivity")
    print("Local exact", st)
    print(tab.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
