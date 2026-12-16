"""Apply two fixed, non-overlapping sets of external windows to sparse local libraries."""

import itertools
from common import WORK, np, pd, write, result
from tests import compare, bh
from tf_common import positions, states


def anchors(t):
    s = t[(t.family == "Site external") & (t.exposure == "B_ALL_vs_AML")].copy()
    s[["anchor", "locus", "gene"]] = s.feature.str.split("|", expand=True, regex=False)
    s["arm"] = np.where(s.difference > 0, "Higher", "Lower")
    s["pos"] = s.locus.str.split(":").str[1].astype(int) - 1
    s["chr"] = s.locus.str[3:].str.split(":").str[0].astype(int)
    # Choose the smallest adjusted P per overlap cluster without reading local labels.
    hits = s[s.q < 0.05].sort_values(["chr", "pos"])
    clusters = ((hits.chr.diff() != 0) | (hits.pos.diff() >= 200)).cumsum()
    assert hits.groupby(clusters).arm.nunique().max() == 1
    lead = hits.loc[hits.groupby(clusters).p.idxmin()].copy()
    lead["midpoint"] = (lead.mean_high + lead.mean_low) / 2
    cols = ["anchor", "locus", "gene", "arm", "mean_high", "mean_low", "difference", "p", "q", "midpoint"]
    write(lead[cols], "transfer_regions")
    print(
        "Passing windows", hits.arm.value_counts().to_dict(), "distinct", lead.arm.value_counts().to_dict()
    )
    return lead.reset_index(drop=True)


def measure(sid, windows):
    calls = positions(sid)
    chr_limits = np.searchsorted(calls["chr"], np.arange(1, 24))
    assert np.all(calls["chr"][1:] >= calls["chr"][:-1])
    n = np.zeros(len(windows), int)
    m = n.copy()
    for chrom, block in windows.groupby("chr"):
        a = calls[chr_limits[chrom - 1] : chr_limits[chrom]]
        pos = a["pos"].astype(int)
        i = block.pos.to_numpy().searchsorted(pos + 100, side="right") - 1
        keep = (i >= 0) & (pos < block.pos.to_numpy()[i] + 99)
        codes = states(a[keep])
        for target, valid in [(n, codes > 0), (m, codes >= 2)]:
            target[block.index] = np.bincount(i[keep][valid], minlength=len(block))
    return n, m


def perm(x, g):
    delta = x[g].mean() - x[~g].mean()
    mask = np.zeros((len(list(itertools.combinations(range(len(x)), sum(g)))), len(x)), bool)
    for i, ix in enumerate(itertools.combinations(range(len(x)), sum(g))):
        mask[i, list(ix)] = True
    permuted = mask @ x / g.sum() - (~mask) @ x / (~g).sum()
    return np.mean(abs(permuted) >= abs(delta) - 1e-8)


def run():
    t = pd.read_pickle(WORK / "tests.pkl")
    t = t[t.family != "Regional transfer"].copy()
    lead = anchors(t)
    a = result("molecules").set_index("sample")[["group", "mean_depth_x", "ALL_vs_AML"]]
    rng = np.random.default_rng(16012)
    counts = {sid: measure(sid, lead) for sid in a.index}
    for arm in ["Higher", "Lower"]:
        use = lead.arm.eq(arm).to_numpy()
        for sid, (n, m) in counts.items():
            ok = use & (n > 0)
            a.loc[sid, arm + "_n"] = ok.sum()
            a.loc[sid, arm + "_calls"] = n[ok].sum()
            a.loc[sid, arm] = (100 * m[ok] / n[ok]).mean()
            a.loc[sid, arm + "_centered"] = (100 * m[ok] / n[ok] - lead.midpoint.values[ok]).mean()
    a["signed"] = a.Higher_centered - a.Lower_centered
    write(a.reset_index(), "transfer")
    b = a.dropna(subset=["ALL_vs_AML"])
    comp = compare("Regional transfer", b.ALL_vs_AML, b[["Higher", "Lower", "signed"]])
    g = b.ALL_vs_AML.values == 1
    comp["exact_p"] = [perm(b[key].values, g) for key in comp.feature]
    # Match the number of windows in each arm, drawing one call per window.
    sensitivity = []
    for arm in ["Higher", "Lower"]:
        k = int(b[arm + "_n"].min())
        for sid in b.index:
            n, m = counts[sid]
            ok = (n > 0) & (lead.arm == arm).values
            prob = m[ok] / n[ok]
            draw = rng.random((2000, len(prob))).argsort(axis=1)[:, :k]
            v = 100 * (rng.random(draw.shape) < prob[draw]).mean(1)
            sensitivity.append(v if arm == "Higher" else -v)
    values = np.array(sensitivity).reshape(2, len(b), -1).sum(axis=0)
    delta = values[g].mean(0) - values[~g].mean(0)
    print(
        "Matched draws, raw arm difference between groups",
        np.percentile(delta, [2.5, 50, 97.5]),
        np.mean(delta > 0),
    )
    write(pd.DataFrame({"draw": range(1, len(delta) + 1), "difference": delta}), "matched_draws")
    comp["q"] = bh(comp.p.values)
    comp["status"] = "Tested"
    t = pd.concat([t, comp], ignore_index=True)
    t["q_all"] = bh(t.p.values)
    t["q_r_all"] = bh(t.p_r.values)
    print(comp[["feature", "n_low", "n_high", "difference", "p", "q", "exact_p"]])
    print(a[["Higher_n", "Lower_n", "Higher", "Lower", "signed"]].round(2))
    t.to_pickle(WORK / "tests.pkl")

    print(t.p.count(), t.p_r.count(), len(t))


if __name__ == "__main__":
    run()
