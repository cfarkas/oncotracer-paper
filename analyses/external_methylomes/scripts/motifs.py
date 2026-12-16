"""Reapply the Figure 5 center and flank definitions, including the same exclusion mask."""

from concurrent.futures import ProcessPoolExecutor
import sys
from scipy import sparse
from scipy.stats import false_discovery_control, spearmanr
from shared import OUT, SOURCE, WORK, pd, np, grid, data, save
from tf_intervals import genome, WIDTH, META_PWM, incidence
from cohorts import blood


def matrices(c):
    seq, hits = genome(c)
    cg = np.flatnonzero((seq[:-1] == 67) & (seq[1:] == 71)).astype("i4")
    del seq
    ids = hits["motif"]
    mid = hits["start"] + WIDTH[ids] // 2
    center = incidence(cg, ids, mid - 100, mid + 100)
    flank = incidence(cg, ids, mid - 1500, mid - 1400) + incidence(cg, ids, mid + 1400, mid + 1500)
    flank.data.fill(1)
    flank = flank - flank.multiply(center)
    regions = sparse.vstack([center, flank], format="csr", dtype="i4")
    sparse.save_npz(WORK / f"motifs{c}.npz", regions, compressed=False)
    print("Regions", c, regions.nnz, flush=True)
    return np.diff(regions.indptr)


def aggregate(c):
    records = blood().query("blood_or_marrow")
    ix = grid()[:, 0].searchsorted([c, c + 1])
    x = np.stack([data(s)[slice(*ix)] for s in records["sample"]], axis=1)
    mat = sparse.load_npz(WORK / f"motifs{c}.npz")
    assert mat.shape[1] == len(x)
    counts = mat @ x.reshape(len(x), -1).astype("i4")
    print("Counted", c, flush=True)
    return counts.reshape(2, len(META_PWM), len(records), 3).astype("i8")


def test(counts):
    # Use donor-wise random signs for all matrices, then adjust over all three marks.
    meta = blood().query("blood_or_marrow")
    local = pd.read_table(SOURCE / "tf_tests.tsv").query("family=='location'")
    valid = META_PWM.matrix.isin(local.matrix)
    n, m, h = counts[:, valid].transpose(3, 0, 2, 1)
    assert n.min() >= 20
    print("Minimum calls", n.min())
    rng = np.random.default_rng(714061)
    replicates = 100000
    summaries = []
    for state, num in [("5mC", m), ("5hmC", h), ("pooled", m + h)]:
        center, flank = 100 * num / n
        delta = center - flank
        count = np.zeros(delta.shape[1], int)
        for i in range(0, replicates, 1000):
            signs = rng.choice([-1.0, 1.0], (1000, len(meta)))
            count += (abs(signs @ delta) >= abs(delta.sum(0)) - 1e-10).sum(0)
        x = META_PWM.loc[valid, ["matrix", "tf"]].assign(
            mark=state,
            donors=len(meta),
            center_pct=center.mean(0),
            flank_pct=flank.mean(0),
            effect_pp=delta.mean(0),
            positive=(delta > 0).sum(0),
            p=(count + 1) / (replicates + 1),
        )
        for name, mask in [
            ("B_ALL", meta.lineage == "B-ALL"),
            ("AML", meta.lineage == "AML"),
            ("BM", meta.material == "BM"),
            ("PB", meta.material == "PB"),
        ]:
            x[name + "_pp"] = delta[mask.to_numpy()].mean(0)
        summaries.append(x)
    all_tests = pd.concat(summaries, ignore_index=True)
    all_tests["q"] = false_discovery_control(all_tests.p.to_numpy())
    a = all_tests.merge(
        local[["matrix", "mark", "effect_pp", "p", "q"]],
        on=["matrix", "mark"],
        suffixes=["", "_local"],
        validate="one_to_one",
    )
    a["same_sign"] = a.effect_pp * a.effect_pp_local > 0
    a["both_supported"] = a.same_sign & (a.q < 0.05) & (a.q_local < 0.05)
    assert len(a) == 2262
    save(a.assign(study="GSE280090"), "motifs")
    rows = []
    for mark, group in a.groupby("mark"):
        pos = group[group.q_local < 0.05]
        rows.append(
            dict(
                mark=mark,
                tested=len(group),
                local=len(pos),
                external=(group.q < 0.05).sum(),
                same_sign=pos.same_sign.sum(),
                supported=pos.both_supported.sum(),
                B_ALL_and_AML=(
                    (pos.B_ALL_pp * pos.effect_pp_local > 0) & (pos.AML_pp * pos.effect_pp_local > 0)
                ).sum(),
                rank_r=spearmanr(group.effect_pp, group.effect_pp_local).statistic,
            )
        )
    print(save(pd.DataFrame(rows), "motif_summary").to_string(index=False))


if __name__ == "__main__":
    if "--prepare" in sys.argv:
        with ProcessPoolExecutor(6) as workers:
            totals = sum(workers.map(matrices, range(1, 23)))
        original = pd.read_table(SOURCE / "tf_reference.tsv")
        np.testing.assert_array_equal(totals, np.r_[original.center_possible, original.flank_possible])
    else:
        with ProcessPoolExecutor(7) as workers:
            counts = sum(workers.map(aggregate, range(1, 23)))
        np.save(WORK / "motif_counts.npy", counts)
        test(counts)
