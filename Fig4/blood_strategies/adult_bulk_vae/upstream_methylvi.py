"""Evaluate the released single-cell MethylVI encoder on paired bulk mixtures."""
from pathlib import Path
import fcntl
import importlib.metadata
import tempfile
import warnings

import anndata
import mudata
import numpy as np
import pandas as pd
import scvi
import torch
from scipy.sparse import csr_matrix
from scvi.external import METHYLVI
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from observations import OUT, SEED, bench, core, store_array

RESULT = OUT / "upstream_methylvi"
PROTOCOL = {
    "package": "scvi-tools==1.4.2", "regions": 1536, "hidden": 96, "latent": 16,
    "layers": 1, "epochs": 25, "batch_size": 128, "ridge_alpha": 10.0, "seed": SEED,
    "features": "Training coverage prevalence times between-supported-reference variance. Stable column-order tie break.",
    "encoder": "Upstream scvi.external.METHYLVI, CpG context only, beta-binomial likelihood, posterior mean latent coordinates.",
    "readout": "Ridge on standardized training latents and synthetic fractions followed by Euclidean simplex projection over supported states.",
    "eligibility": "At least 50 covered regions and 100 site observations on the chosen subset. Score every attempted mixture. Failure contributes 100 pp TV.",
    "split": "Four frozen original panels. Fit only simulated mixtures from the assigned fitting groups. Evaluate original outer studies, external studies and clinical libraries.",
    "scope": "Descriptive post hoc comparator after the bulk-adapted VAE decision. No clinical cell-count truth or adoption decision.",
}


def load_counts(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in ("calls", "meth", "sites", "mask", "y")}


def region_subset(data, panel):
    atlas = panel["A"][:, panel["supported"]]
    variation = np.nanvar(atlas, axis=1)
    prevalence = np.mean(data["calls"] > 0, axis=0)
    scores = np.nan_to_num(variation) * prevalence
    selected = np.argsort(-scores, kind="stable")[:PROTOCOL["regions"]]
    return np.sort(selected)


def eligible(data, features):
    sites = data["sites"][:, features]
    return ((sites > 0).sum(1) >= 50) & (sites.sum(1) >= 100)


def counts_object(data, indices, feature_ids, rows):
    mc = csr_matrix(data["meth"][np.ix_(rows, indices)], dtype=np.float32)
    cov = csr_matrix(data["calls"][np.ix_(rows, indices)], dtype=np.float32)
    obs = pd.DataFrame(index=pd.Index([f"mixture_{r}" for r in rows]))
    var = pd.DataFrame(index=pd.Index([f"region_{r}" for r in feature_ids]))
    cpg = anndata.AnnData(X=mc, obs=obs, var=var, layers={"mc": mc, "cov": cov})
    return mudata.MuData({"CG": cpg})


def simplex(values):
    """Project each row onto the unit simplex with a shared subtraction threshold."""
    descending = np.sort(values, axis=1)[:, ::-1]
    thresholds = (np.cumsum(descending, axis=1) - 1) / np.arange(1, values.shape[1] + 1)
    active = (descending > thresholds).sum(1) - 1
    return np.maximum(values - thresholds[np.arange(len(values)), active, None], 0)


def partition(name, fold):
    source = OUT / "observations" / name
    directory = RESULT / name
    directory.mkdir(exist_ok=True)
    completed = directory / "completed.json"
    input_receipt = core.stamp(source / "verified.json")
    if completed.exists():
        record = core.load_json(completed)
        assert record["input"] == input_receipt
        for item in record["outputs"]:
            core.verify(item)
        return

    for item in core.load_json(source / "verified.json")["files"]:
        core.verify(item)
    with np.load(source / "panel.npz", allow_pickle=False) as panel:
        data = load_counts(source / "training.npz")
        features = region_subset(data, panel)
        region_ids = panel["ix"][features]
        supported = panel["supported"]
        classes = panel["classes"]
    training = eligible(data, features) & (data["y"][:, ~supported].sum(1) < 1e-7)
    rows = np.flatnonzero(training)
    assert len(rows) > 100
    mdata = counts_object(data, features, region_ids, rows)
    METHYLVI.setup_mudata(mdata, mc_layer="mc", cov_layer="cov", methylation_contexts=["CG"])
    scvi.settings.seed = SEED
    net = METHYLVI(mdata, n_hidden=PROTOCOL["hidden"], n_latent=PROTOCOL["latent"],
                   n_layers=PROTOCOL["layers"], likelihood="betabinomial")
    with tempfile.TemporaryDirectory(prefix="fig4-methylvi-") as logdir:
        net.train(max_epochs=PROTOCOL["epochs"], train_size=1.0, validation_size=0,
                  shuffle_set_split=False, accelerator="cpu", devices=1,
                  batch_size=PROTOCOL["batch_size"], enable_checkpointing=False,
                  enable_progress_bar=False, logger=False, default_root_dir=logdir)
    latent = net.get_latent_representation(give_mean=True)
    scale = StandardScaler().fit(latent)
    readout = Ridge(alpha=PROTOCOL["ridge_alpha"]).fit(scale.transform(latent), data["y"][rows][:, supported])
    del data
    weights = directory / "encoder.pt"
    torch.save(net.module.state_dict(), weights)
    readout_file = directory / "readout.npz"
    store_array(readout_file, columns=features, regions=region_ids, supported=supported, classes=classes,
                latent_mean=scale.mean_, latent_scale=scale.scale_, coefficients=readout.coef_, intercept=readout.intercept_)
    outputs = [weights, readout_file]
    targets = [name] if fold >= 0 else ["GSE35069_independent_study", "GSE184269_unseen_donors", "clinical"]
    for target in targets:
        data = load_counts(source / (target + ".npz"))
        rows = np.flatnonzero(eligible(data, features))
        prediction = np.full((len(data["mask"]), len(classes)), np.nan, dtype=np.float32)
        if len(rows):
            target_mdata = counts_object(data, features, region_ids, rows)
            latent = net.get_latent_representation(adata=target_mdata, give_mean=True)
            values = simplex(readout.predict(scale.transform(latent)).astype(np.float64))
            prediction[rows] = 0
            prediction[np.ix_(rows, supported)] = values
            assert np.allclose(prediction[rows].sum(1), 1, atol=1e-6)
        dest = directory / (target + ".npz")
        store_array(dest, fractions=prediction, truth=data["y"], mask=data["mask"], classes=classes)
        outputs.append(dest)
    core.write_json(completed, {"partition": name, "training_mixtures": int(training.sum()),
                               "input": input_receipt, "outputs": [core.stamp(p) for p in outputs]})
    print(name, "upstream MethylVI completed", flush=True)


def summarize(name, parts):
    fractions = np.concatenate([p["fractions"] for p in parts])
    truth = np.concatenate([p["truth"] for p in parts])
    ok = np.isfinite(fractions).all(1)
    result = {"partition": name, "attempts": len(truth), "assessable": int(ok.sum())}
    if name != "clinical":
        valid_errors = np.abs(fractions[ok] - truth[ok]).sum(1) / 2
        errors = np.ones(len(truth))
        errors[ok] = valid_errors
        result.update(mean_TV_pp=100 * errors.mean(), median_TV_pp=100 * np.median(errors),
                      assessable_mean_TV_pp=100 * valid_errors.mean() if len(valid_errors) else "")
    return result


def main():
    if scvi.__version__ != "1.4.2":
        raise ValueError("This comparison uses scvi-tools 1.4.2")
    RESULT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    warnings.filterwarnings("ignore", category=FutureWarning, module="mudata")
    with (RESULT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = RESULT / "protocol.json"
        agreement = dict(protocol=PROTOCOL, script=core.stamp(Path(__file__)), torch_version=torch.__version__,
                         dependencies={k: importlib.metadata.version(k) for k in
                                       ["scvi-tools", "lightning", "torchmetrics", "mudata", "anndata", "numpy", "scikit-learn"]})
        if plan.exists():
            assert {k: core.load_json(plan)[k] for k in agreement} == agreement
        else:
            core.write_json(plan, dict(created=core.now(), **agreement))
        for part, fold in bench.PARTITIONS.items():
            partition(part, fold)
        scores, outer = [], []
        for part in bench.PARTITIONS:
            for file in sorted((RESULT / part).glob("*.npz")):
                if file.name == "readout.npz":
                    continue
                with np.load(file) as q:
                    d = {k: q[k] for k in ("fractions", "truth")}
                scores.append(summarize(file.stem, [d]))
                if file.stem.startswith("outer_fold"):
                    outer.append(d)
        scores.append(summarize("outer_pooled", outer))
        core.write_tsv(RESULT / "performance.tsv", scores,
                       ["partition", "attempts", "assessable", "mean_TV_pp", "median_TV_pp", "assessable_mean_TV_pp"])
        core.write_json(RESULT / "completed.json", {"completed": core.now(), "protocol": core.stamp(plan),
                 "score_file": core.stamp(RESULT / "performance.tsv"),
                 "partitions": [core.stamp(RESULT / p / "completed.json") for p in bench.PARTITIONS]})


if __name__ == "__main__":
    main()
