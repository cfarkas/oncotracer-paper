"""Thin whole blood molecules and replay the frozen EB50 estimator. No model is refitted."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

FIG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FIG.parent / "Fig4/scripts"))
import blood_cpg_influence as blood
from blood_cpg_influence import core, fit

OUT = FIG / "source_data"
DEPTHS = (0.01, 0.02, 0.03, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
SEED = 5189
REPS = 12
MIXTURES = 48


def counts(site, region, modified, keep, n):
    """Unique covered CpGs, observed calls and modified calls in each marker region."""
    _, first = np.unique(site[keep], return_index=True)
    r = region[keep]
    return np.stack(
        [
            np.bincount(r[first], minlength=n),
            np.bincount(r, minlength=n),
            np.bincount(r[modified[keep]], minlength=n),
        ]
    )


def predict(rows, ix, model, panel, recipe):
    a = np.stack(rows)
    data = core.clinical_observations(
        dict(sites=a[:, 0], calls=a[:, 1], methylated_calls=a[:, 2]), np.arange(len(ix))
    )
    data["universe"] = ix
    encoder, mixture = fit.predict(model, data, panel, recipe)
    estimates = fit.score.blood_consensus({"encoder_decoder": encoder, "BRM": mixture["pred"]})
    if not np.isfinite(estimates).all() or not np.allclose(estimates.sum(1), 1, atol=1e-5):
        raise ValueError("Undefined or unnormalized EB50 prediction")
    return estimates


def main():
    torch.set_num_threads(1)
    blood.inference.bench.WORKERS = 12
    panel_file = fit.OBS / "final/panel.npz"
    ix = np.load(panel_file)["ix"]
    model, panel, recipe, _ = blood.prepare_model(ix, [])
    ref = core.load_references()
    classes = core.class_list(ref)
    pools = core.class_pools(ref, core.external_tests(ref)["GSE184269_unseen_donors"], classes)
    assert len(pools) == 5
    rng = np.random.default_rng(SEED)
    truth = core.mixture_weights(rng, MIXTURES, np.array(sorted(pools)), len(classes), None)
    lookup = np.full(len(pd.read_table(blood.REGIONS, usecols=["chrom"])), -1)
    lookup[ix] = np.arange(len(ix))
    expected = pd.read_table(FIG.parent / "Fig4/source_data/blood_model_update/patient_projections.tsv")
    expected = expected.pivot(index="sample", columns="cell_type", values="consensus_fraction")[classes]
    meta = pd.read_table(OUT / "clinical.tsv").query("domain=='blood'")
    assert len(meta) == len(expected) == 16
    measured, simulations, rows, jobs = [], [], [], []
    print("Panel", len(ix), len(classes), len(pools), flush=True)
    for i, rec in enumerate(meta.itertuples()):
        sample = rec.sample
        with np.load(blood.READS / sample / "molecule_CpG_counts.npz") as z:
            flags = z["flags"]
            region = z["cpg_feature"][z["cpg_idx"]]
            keep = ((flags & 4) > 0) & (region >= 0) & (lookup[region] >= 0)
            read, site = z["read_idx"][keep], z["cpg_idx"][keep]
            region = lookup[region[keep]]
            modified = (flags[keep] & 8) > 0
        _, read = np.unique(read, return_inverse=True)
        nr = read.max() + 1
        doses = np.array([d for d in DEPTHS if d <= rec.mean_depth_x])
        fractions = doses / rec.mean_depth_x
        rows.append(counts(site, region, modified, np.ones(len(site), bool), len(ix)))
        jobs.append((sample, "full", rec.mean_depth_x, 0))
        for rep in range(REPS):
            rank = rng.random(nr)[read]
            for depth, pr in zip(doses, fractions):
                rows.append(counts(site, region, modified, rank < pr, len(ix)))
                jobs.append((sample, "clinical", depth, rep))
        # For every clinical coverage mask, hold the composition and the
        # simulated read states constant while reducing depth. All CpGs on one
        # molecule share a source cell. Each region shares a beta draw per molecule.
        unique, which = np.unique(read.astype(np.int64) * len(ix) + region, return_inverse=True)
        for mix, y in enumerate(truth):
            gen = np.random.default_rng(SEED + 1000 + mix)
            beta = np.full((len(classes), len(ix)), np.nan)
            for k, (choices, p) in pools.items():
                beta[k] = ref["beta"][gen.choice(choices, p=p), ix]
            available = np.isfinite(beta[sorted(pools)]).all(0)
            cells = rng.choice(len(classes), nr, p=y)
            mu = beta[cells[unique // len(ix)], unique % len(ix)]
            mu = np.clip(np.nan_to_num(mu, nan=0.5), 0.002, 0.998)
            prob = rng.beta(3 * mu, 3 * (1 - mu))
            simulated = rng.random(len(which)) < prob[which]
            rank = rng.random(nr)[read]
            for depth, pr in zip(doses, fractions):
                rows.append(counts(site, region, simulated, (rank < pr) & available[region], len(ix)))
                jobs.append((sample, "known", depth, mix))
        print(sample, len(rows), flush=True)
    for lo in range(0, len(rows), 256):
        batch = rows[lo : lo + 256]
        pred = predict(batch, ix, model, panel, recipe)
        for j, p in enumerate(pred):
            sample, kind, depth, rep = jobs[lo + j]
            target = truth[rep] if kind == "known" else expected.loc[sample].to_numpy()
            if kind == "full":
                np.testing.assert_allclose(p, target, atol=1e-5, err_msg=sample)
                continue
            record = dict(
                sample=sample,
                design=kind,
                depth=depth,
                replicate=rep,
                TV_pp=50 * np.abs(p - target).sum(),
                correlation=np.corrcoef(p, target)[0, 1],
                sites=batch[j][0].sum(),
                calls=batch[j][1].sum(),
            )
            record.update({"estimate_" + c: v for c, v in zip(classes, p)})
            if kind == "clinical":
                measured.append(record)
            else:
                simulations.append(record)
        print("Predictions checked", lo + len(batch), flush=True)
    pd.DataFrame(measured).to_csv(OUT / "clinical_depth.tsv", sep="\t", index=False)
    sim = pd.DataFrame(simulations)
    sim.to_csv(OUT / "mixture_depth.tsv", sep="\t", index=False)
    pd.DataFrame(truth, columns=classes).to_csv(
        OUT / "mixture_truth.tsv", sep="\t", index_label="replicate"
    )
    metrics = []
    for (mask, d), g in sim.groupby(["sample", "depth"]):
        y = truth[g.replicate.to_numpy()]
        p = g[["estimate_" + c for c in classes]].to_numpy()
        scores, _ = fit.score.metrics(y, p, classes)
        tp = ((y >= 0.05) & (p >= 0.05)).sum()
        metrics.append(
            dict(
                sample=mask,
                depth=d,
                precision=tp / (p >= 0.05).sum(),
                recall=tp / (y >= 0.05).sum(),
                **scores
            )
        )
    result = pd.DataFrame(metrics)
    result.to_csv(OUT / "mixture_scores.tsv", sep="\t", index=False)
    print(result.groupby("depth")[["macro_f1", "precision", "recall", "mean_TV_pp"]].mean())


if __name__ == "__main__":
    main()
