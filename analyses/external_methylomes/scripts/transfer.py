"""Test local models on public cases, then test public-case augmentation on local donors."""

from shared import SOURCE, OUT, grid, data, pd, np, save
from cohorts import blood
from eb50_depth import blood as estimator, fit, core, torch, predict
from native_depth import evaluate  # Adds the shared classification module to the import path.
from multimodal_diagnosis import design, predict_one
from scipy.stats import binomtest
import sys


def loci(ix):
    regions = pd.read_table(estimator.REGIONS).iloc[ix].reset_index(drop=True)
    coords = grid()
    places = []
    features = []
    for chrom, r in regions.groupby("chrom"):
        r = r.sort_values("start")
        assert (r.start.values[1:] >= r.end.values[:-1]).all()
        c = int(chrom[3:])
        first, last = coords[:, 0].searchsorted([c, c + 1])
        pos = coords[first:last, 1]
        start = pos.searchsorted(r.start)
        end = pos.searchsorted(r.end)
        sizes = end - start
        index = np.arange(sizes.sum()) + np.repeat(start - np.cumsum(sizes) + sizes, sizes)
        places.append(first + index)
        features.append(np.repeat(r.index.to_numpy(), sizes))
    return np.concatenate(places), np.concatenate(features)


def estimate(local, meta):
    torch.set_num_threads(1)
    estimator.inference.bench.WORKERS = 8
    ix = np.load(fit.OBS / "final/panel.npz")["ix"]
    places, features = loci(ix)
    model, panel, recipe, _ = estimator.prepare_model(ix, [])
    names = ["EB50_" + x for x in core.class_list(core.load_references())]
    assert set(names) == set(local.filter(like="EB50_"))
    mapping = pd.read_table(OUT / "mapping.tsv").set_index("sample")
    targets = local.groupby("depth").calls.median()
    results = []
    for row in meta.itertuples():
        n, m, h = data(row.sample)[places].astype("i4").T
        ok = n > 0
        a = features[ok]
        k = (m + h)[ok]
        u = n[ok] - k
        keys = []
        arrays = []

        def batch(depth, draw, modified, unmodified):
            total = modified + unmodified
            count = np.bincount(a[total > 0], minlength=len(ix))

            def sum_by_region(z):
                return np.bincount(a, weights=z, minlength=len(ix)).astype(int)

            arrays.append(np.stack([count, sum_by_region(total), sum_by_region(modified)]))
            keys.append(
                dict(
                    sample=row.sample,
                    study="GSE280090",
                    depth=depth,
                    draw=draw,
                    calls=total.sum(),
                    sites=count.sum(),
                    regions=(count > 0).sum(),
                )
            )

        batch("full", 0, k, u)
        rng = np.random.default_rng(210040 + int(row.sample[3:]))
        for depth, goal in targets.items():
            p = goal / mapping.loc[row.sample, "mapped_calls"]
            assert 0 < p < 1
            for rep in range(12):
                batch(str(depth), rep, rng.binomial(k, p), rng.binomial(u, p))
        predictions = predict(arrays, ix, model, panel, recipe)
        frame = pd.DataFrame(keys)
        frame[names] = predictions
        results.append(frame)
        print(row.sample, len(keys), int(frame.sites.median()), flush=True)
    return pd.concat(results, ignore_index=True)


# Keep the public fractions separate from local training until the evaluation
# direction is fixed. No public control is available.
TASKS = {
    "ALL vs controls": {"ALL": "ALL", "Control": "Control"},
    "AML vs controls": {"AML": "AML", "Control": "Control"},
    "Three classes": {"ALL": "ALL", "AML": "AML", "Control": "Control"},
    "Leukemia vs controls": {"ALL": "Leukemia", "AML": "Leukemia", "Control": "Control"},
    "ALL vs AML": {"ALL": "ALL", "AML": "AML"},
}


def predict_cases(train, test):
    """Use the same ridge penalty, scaling and denominator in each direction."""
    assert set(train["sample"]).isdisjoint(test["sample"])
    cols = train.filter(like="EB50_").columns
    assert len(cols) == 17 and train["sample"].is_unique and test["sample"].is_unique
    mat = pd.concat([train[cols], test[cols]], ignore_index=True).to_numpy()
    assert np.isfinite(mat).all()
    mask = np.arange(len(mat)) < len(train)
    parts = design({"Cells": mat}, mask, ~mask, False)
    labels = np.unique(train.group)
    p = predict_one(parts, ["Cells"], train.group.to_numpy(), labels)
    values = test[["sample", "group"]].rename(columns={"sample": "donor", "group": "truth"}).copy()
    values["predicted"] = labels[p.argmax(1)]
    values["training_donors"] = len(train)
    values["p_true"] = p[np.arange(len(p)), np.searchsorted(labels, values.truth)]
    for k, label in enumerate(labels):
        values["p_" + label] = p[:, k]
    return values


def external_summary(draws, meta):
    # Average within a case before calling it. The public dataset contains
    # no controls, so only case recalls can be reported against this endpoint.
    records, results = [], []
    for task, block in draws.groupby("task"):
        labels = sorted(set(TASKS[task].values()))
        cols = ["p_" + label for label in labels]
        cases = block.groupby(["donor", "truth"])[cols].mean().reset_index()
        cases["predicted"] = cases[cols].idxmax(axis=1).str[2:]
        cases["correct"] = cases.predicted == cases.truth
        cases["task"] = task
        records.append(cases)
        for truth, part in cases.groupby("truth"):
            hits = int(part.correct.sum())
            ci = binomtest(hits, len(part)).proportion_ci()
            results.append(dict(study="GSE280090", task=task, depth=.03, truth=truth,
                                training_local=block.training_donors.iloc[0], cases=len(part),
                                detected=hits, n_controls=0, recall=hits / len(part), lower=ci.low, upper=ci.high))
    info = meta.rename(columns={"sample": "donor"})[["donor","lineage","material","timepoint"]]
    save(pd.concat(records).merge(info, on="donor", validate="many_to_one"), "transfer")
    print(save(pd.DataFrame(results), "transfer_summary").to_string(index=False))


def transfer(local, public, meta):
    matched = public.loc[public.depth.astype(str) == "0.03"].copy()
    assert set(matched["sample"]) == set(meta["sample"]) and meta.id.is_unique
    matched = matched.merge(meta[["sample", "lineage"]], on="sample", validate="many_to_one")
    matched["group"] = matched.lineage.replace({"B-ALL": "ALL", "ETP-ALL": "ALL"})
    local = local[local.depth == .03]
    assert matched.groupby(["draw","group"]).size().unstack().eq([12,25]).all().all()
    external_calls, local_calls = [], []
    for task, groups in TASKS.items():
        for draw in range(12):
            train = local[(local.replicate == draw) & local.group.isin(groups)].sort_values("sample").copy()
            public_cases = matched[(matched.draw == draw) & matched.group.isin(groups)].sort_values("sample").copy()
            train["group"] = train.group.map(groups)
            public_cases["group"] = public_cases.group.map(groups)
            # Public test cases are never in the fitted model in this direction.
            ext = predict_cases(train, public_cases)
            external_calls.append(ext.assign(task=task, replicate=draw, depth=.03))
            # Compare augmentation using the same local test donor and draw.
            for i in train.index:
                test, other = train.loc[[i]], train.drop(index=i)
                for source, data in [("Local", other), ("Local + GSE280090", pd.concat([other, public_cases]))]:
                    call = predict_cases(data, test)
                    local_calls.append(call.assign(task=task, training=source, replicate=draw,
                                                   depth=.03, public_training=len(data)-len(other)))
    draws = save(pd.concat(external_calls, ignore_index=True), "transfer_draws")
    external_summary(draws, meta)
    save(pd.concat(local_calls, ignore_index=True), "augmented_folds")


if __name__ == "__main__":
    local = pd.read_table(SOURCE / "layer_inputs.tsv")
    registry = blood()
    all_cases = registry.blood_or_marrow & registry.lineage.isin(["B-ALL", "ETP-ALL"])
    meta = registry.loc[all_cases | registry.binary_transfer]
    assert len(meta) == 37
    if "--reuse" not in sys.argv:
        # Keep the original 36-profile measurement panel for the independent
        # motif and coverage analyses. The additional eligible case is ETP-ALL.
        source = estimate(local, meta)
        save(source[source["sample"].isin(registry.loc[registry.binary_transfer, "sample"])], "external_features")
        save(source[source["sample"].isin(registry.loc[all_cases, "sample"])], "all_features")
    core_panel = pd.read_table(OUT / "external_features.tsv", dtype={"depth": str})
    all_panel = pd.read_table(OUT / "all_features.tsv", dtype={"depth": str})
    features = pd.concat([core_panel, all_panel]).drop_duplicates()
    assert not features.duplicated(["sample", "depth", "draw"]).any()
    transfer(local, features, meta)
