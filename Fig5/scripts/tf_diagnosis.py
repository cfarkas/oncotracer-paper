"""Leave each blood donor out once per whole-molecule draw. No label-based motif ranking."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from tf_common import CACHE, load, save
from native_depth import SBS, SEED
from multimodal_diagnosis import evaluate

BASE = ("CN", "SNV", "CpG", "Cells")
MODELS = {
    "Promoters": ("TSS",),
    "CTCF reads": ("CTCF",),
    "Read states": ("TSS", "CTCF"),
    "EB50 + read states": ("Cells", "TSS", "CTCF"),
    "TF 5mC": ("m",),
    "TF 5hmC": ("h",),
    "TF pooled": ("pool",),
    "TF separate": ("two",),
    "TF core": ("core",),
    "TF contrast": ("contrast",),
    "TF coverage": ("breadth",),
    "TF substitutions": ("local",),
    "TF joint": ("pool", "local"),
    "EB50 + core": ("Cells", "core"),
    "EB50 + contrast": ("Cells", "contrast"),
    "EB50 + TF": ("Cells", "pool"),
    "EB50 + TF joint": ("Cells", "pool", "local"),
    "All + TF": BASE + ("pool",),
    "All + TF joint": BASE + ("pool", "local"),
    "Genomic + TF": ("CN", "SNV", "pool"),
}
DELTAS = {
    "Read states beyond EB50": ("EB50 + read states", "EB50"),
    "Core beyond EB50": ("EB50 + core", "EB50"),
    "Contrast beyond EB50": ("EB50 + contrast", "EB50"),
    "TF beyond EB50": ("EB50 + TF", "EB50"),
    "Joint beyond EB50": ("EB50 + TF joint", "EB50"),
    "TF beyond all": ("All + TF", "All layers"),
    "Joint beyond all": ("All + TF joint", "All layers"),
    "TF beyond genomic": ("Genomic + TF", "Genomic"),
    "Local spectra beyond TF": ("TF joint", "TF pooled"),
}
DOSE = load("layer_inputs")
SITES = load("tf_matched_substitutions")


def blocks(group, z):
    sub = SITES.loc[group.index]
    x = group.set_index("sample")
    keys = group.index
    assert np.array_equal(z["sample"][keys], x.index) and np.array_equal(sub["sample"], x.index)
    assert np.array_equal(z["rep"][keys], x.replicate) and np.array_equal(z["depth"][keys], x.depth)

    def rate(window, state):
        n = z[window + "_n"][keys].astype(float)
        n[n < 20] = np.nan
        return sum(z[window + "_" + k][keys] for k in state) / n

    m, h = rate("center", "m"), rate("center", "h")
    # Six substitution frequencies for all center windows. Each candidate is used once.
    spectra = sum(sub[[reg + "_" + k for k in SBS]].to_numpy() for reg in ("near", "core"))
    n = spectra.sum(1).astype(float)
    np.testing.assert_array_equal(n, sub.core + sub.near)
    n[n < 20] = np.nan
    features = dict(
        m=m,
        h=h,
        pool=m + h,
        two=np.column_stack([m, h]),
        core=rate("core", "mh"),
        contrast=m + h - rate("flank", "mh"),
        breadth=z["center_covered"][keys] / x.calls.values[:, None],
        local=spectra / n[:, None],
    )
    data = {key: pd.DataFrame(a, index=x.index) for key, a in features.items()}
    for name in ["CTCF", "TSS"]:
        raw = load("tf_draws_" + name).loc[group.index]
        assert np.array_equal(raw["sample"], x.index) and np.array_equal(raw.draw, keys)
        data[name] = raw.set_index("sample").filter(regex="_(low|high|hm)$")
    data.update(
        dict(
            Cells=x.filter(like="EB50_"),
            CN=x.filter(regex=r"^cn\d+$"),
            SNV=x[SBS].div(x.candidates.where(x.candidates >= 20), axis=0),
            CpG=x.filter(regex=r"^[mh]\d+$"),
        )
    )
    return x, data


def draw(item):
    (d, rep), group = item
    x, data = blocks(group, Z)
    pred = evaluate(
        x.index.to_numpy(), x.group.to_numpy(), data, MODELS, folds=[(i,) for i in range(len(x))]
    )
    return pred.assign(depth=d, replicate=rep, bits=np.log2(3) - pred.loss_bits)


def summary(pred):
    rng = np.random.default_rng(SEED)
    rows = []
    for d, g in pred.groupby("depth"):
        donors = g.groupby(["truth", "donor", "model"])[["correct", "bits"]].mean().unstack()
        indices = [
            np.where(donors.index.get_level_values("truth") == c)[0] for c in ("ALL", "AML", "Control")
        ]
        boot = [rng.choice(ix, (10000, len(ix))) for ix in indices]
        for key in ["correct", "bits"]:
            a = donors[key].copy()
            for name, (full, base) in DELTAS.items():
                a[name] = a[full] - a[base]
            observed = a.groupby(level=0).mean().mean()
            samples = np.mean([a.to_numpy()[ix].mean(axis=1) for ix in boot], axis=0)
            for j, m in enumerate(a.columns):
                lo, hi = np.quantile(samples[:, j], [0.025, 0.975])
                rows.append(
                    dict(
                        depth=d,
                        model=m,
                        metric=key,
                        estimate=observed[m],
                        lower=lo,
                        upper=hi,
                        donors=16,
                        repeats=12,
                    )
                )
    return pd.DataFrame(rows)


def native():
    """Secondary check of full-depth calls at their original, unequal read depths."""
    a = load("tf_coverage").query("group!='CNS'").set_index("sample")
    n = load("tf_native")

    def count(k):
        return n.pivot(index="sample", columns="matrix", values="center_" + k).loc[a.index]

    p = (count("m") + count("h")) / count("n").where(count("n") >= 20)
    # The proportions are defined per library. No substitution genotype is shared.
    local = a[["core", "near_only", "below", "cpg_gain_core", "cpg_loss_core", "covered_core"]].div(
        a.snvs, axis=0
    )
    data = {"Depth": np.log(a[["mean_depth_x"]]), "Count": np.log1p(a[["snvs"]]), "SNV": local, "TF": p}
    definitions = {
        "Read depth": ("Depth",),
        "SNV count": ("Count",),
        "Motif SNVs": ("SNV",),
        "TF pooled": ("TF",),
        "TF + motif SNVs": ("TF", "SNV"),
    }
    y = evaluate(
        a.index.to_numpy(), a.group.to_numpy(), data, definitions, folds=[(i,) for i in range(len(a))]
    )
    y["bits"] = np.log2(3) - y.loss_bits
    s = y.groupby(["model", "truth"])[["correct", "bits"]].mean().groupby(level=0).mean()
    save(s.reset_index(), "tf_native_diagnostics")
    print("Native depth", s)


def main():
    global Z
    with np.load(CACHE / "tf_dose.npz") as src:
        Z = dict(src)
    with ProcessPoolExecutor(10) as pool:
        predictions = pd.concat(pool.map(draw, DOSE.groupby(["depth", "replicate"])), ignore_index=True)
    save(predictions, "tf_predictions")
    all_pred = pd.concat([predictions, load("layer_predictions")], ignore_index=True)
    scores = summary(all_pred)
    old = load("layer_metrics")
    check = scores.merge(old, on=["model", "depth", "metric"])
    assert len(check) == 42
    for k in ["estimate", "lower", "upper"]:
        np.testing.assert_allclose(check[k + "_x"], check[k + "_y"], atol=1e-8)
    save(scores, "tf_metrics")
    print(scores.query("depth==.03").pivot(index="model", columns="metric", values="estimate"))
    # Confusion counts are fractions of 12 predictions per donor; no pseudo-replication.
    probs = all_pred[["p_ALL", "p_AML", "p_Control"]].to_numpy()
    best = np.isclose(probs, probs.max(1)[:, None], atol=1e-12, rtol=0)
    all_pred[["ALL", "AML", "Control"]] = best / best.sum(1)[:, None] / 12
    confusion = all_pred.groupby(["depth", "model", "truth"])[["ALL", "AML", "Control"]].sum()
    save(confusion.reset_index(), "tf_confusion")
    native()


if __name__ == "__main__":
    main()
