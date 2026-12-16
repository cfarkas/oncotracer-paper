"""Refit each 0.03× classifier after restricting the training and test sets to one leukemia type and controls."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import multiprocessing
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Fig5/scripts"))
from tf_diagnosis import DOSE, CACHE, blocks, MODELS as MOTIF_MODELS
from multimodal_diagnosis import design
from specimen_test import assignments, prediction

OUT = ROOT / "analyses/depth_benchmark/paired"
COUNTS = {"ALL": 6, "AML": 3}
MODELS = {
    "Copy number": ("CN",),
    "Substitutions": ("SNV",),
    "CpG states": ("CpG",),
    "Genomic": ("CN", "SNV"),
    "Combined": ("CN", "SNV", "CpG"),
    "EB50": ("Cells",),
    "All layers": ("CN", "SNV", "CpG", "Cells"),
    **MOTIF_MODELS,
}
NAMES = list(MODELS)
CONTRASTS = {
    "EB50 vs genomic": ("EB50", "Genomic"),
    "With EB50": ("All layers", "Genomic"),
    "TF beyond EB50": ("EB50 + TF", "EB50"),
    "Joint beyond EB50": ("EB50 + TF joint", "EB50"),
}


def cohort():
    meta = pd.read_table(ROOT / "Fig5/source_data/all_signature.tsv").set_index("sample", verify_integrity=True)
    meta = meta[meta.group.isin(LABELS)].sort_index()
    clinical = pd.read_table(ROOT / "Fig5/source_data/clinical.tsv").set_index("sample").loc[meta.index]
    assert clinical.donor.notna().all() and clinical.donor.is_unique
    assert meta.group.value_counts().to_dict() == {LABELS[0]: COUNTS[LABELS[0]], "Control": 7}
    assert meta.specimen.eq(clinical.registry_specimen).all()
    return meta


def draw(rep):
    # Keep the original row indices. They link the motif and chromosome features
    # from the same subsample of whole molecules.
    group = DOSE[(DOSE.depth == .03) & (DOSE.replicate == rep) & DOSE.group.isin(LABELS)]
    x, data = blocks(group, Z)
    assert x.group.loc[META.index].equals(META.group) and x.index.is_unique and len(x) == len(META)
    assert (x.actual - .03).abs().max() < .0001
    features = {k: frame.loc[META.index].to_numpy(float) for k, frame in data.items()}
    prob = np.empty((len(OPTIONS), len(META), len(MODELS)))
    for held in range(len(META)):
        train = np.delete(np.arange(len(META)), held)
        # Feature availability and scaling depend only on the training rows.
        # Reuse them across label permutations, but refit every classifier.
        parts = design(features, train, np.array([held]), False)
        for k, y in enumerate(OPTIONS):
            for j, names in enumerate(MODELS.values()):
                prob[k, held, j] = prediction(parts, names, y[train], LABELS)[0, 0]
    print("Finished draw", rep + 1, flush=True)
    return prob


def donor_metrics(y, probs):
    # Axis order is subsample, donor, model. A tie has no unique class.
    assert np.isfinite(probs).all() and not np.any(np.abs(probs - .5) < 1e-12)
    positive = (y == LABELS[0])[None, :, None]
    called = probs > .5
    correct = called == positive
    bits = np.log2(2 * np.where(positive, probs, 1 - probs))
    f1 = np.mean([2 * (a & b).sum(1) / (a.sum(1) + b.sum(1))
                  for a, b in [(positive, called), (~positive, ~called)]], axis=0)
    return {"correct": correct.mean(0), "bits": bits.mean(0)}, f1.mean(0)


def report(cube):
    rng = np.random.default_rng(8711)
    summaries, null = [], []
    for i, y in enumerate(OPTIONS):
        values, f1 = donor_metrics(y, cube[:, i])
        observed = np.array_equal(y, META.group)
        idx = [np.flatnonzero(y == c) for c in LABELS]
        if observed:
            resamples = [rng.choice(ix, (10000, len(ix))) for ix in idx]
        for metric, a in values.items():
            frame = pd.DataFrame(a, columns=NAMES)
            for name, (first, second) in CONTRASTS.items():
                frame[name] = frame[first] - frame[second]
            matrix = frame.to_numpy()
            point = np.mean([matrix[ix].mean(0) for ix in idx], axis=0)
            if observed:
                # Resample each donor's full set of predictions, paired across models.
                boot = np.mean([matrix[ix].mean(1) for ix in resamples], axis=0)
                lo, hi = np.quantile(boot, [.025, .975], axis=0)
                for j, name in enumerate(frame.columns):
                    summaries.append(dict(model=name, metric=metric, estimate=point[j], lower=lo[j],
                                          upper=hi[j], donors=len(y), depth=.03, repeats=12))
            if metric == "bits":
                null.append(dict(assignment=i, observed=observed, **dict(zip(frame.columns, point))))
        if observed:
            actual = cube[:, i]
            print(pd.Series(100 * f1, index=NAMES).round(2).to_string())
    scores = pd.DataFrame(summaries)
    perm = pd.DataFrame(null)
    assert perm.observed.sum() == 1
    tests = []
    for model in NAMES + list(CONTRASTS):
        value = perm.loc[perm.observed, model].item()
        hits = (perm[model] >= value - 1e-8).sum()
        tests.append(dict(model=model, observed_bits=value, assignments=len(perm),
                          at_least_observed=hits, raw_p=hits / len(perm)))
    tests = pd.DataFrame(tests)
    tests["q"] = false_discovery_control(tests.raw_p)
    for key, frame in [("binary_metrics", scores), ("binary_tests", tests), ("binary_assignments", perm)]:
        yield key, frame
    r, i, j = np.indices(actual.shape).reshape(3, -1)
    p = actual.ravel()
    truth = META.group.to_numpy()[i]
    pt = np.where(truth == LABELS[0], p, 1 - p)
    yield "binary_folds", pd.DataFrame(dict(platform="ONT", fold=i+1, donor=META.index.to_numpy()[i], truth=truth,
                             model=np.asarray(NAMES)[j], training_donors=len(META)-1, p_true=pt,
                             loss_bits=-np.log2(pt), brier=(1-pt)**2, correct=(pt > .5).astype(int),
                             **{"p_" + LABELS[0]: p}, p_Control=1-p, depth=.03, replicate=r, bits=np.log2(2*pt)))


def refit():
    global META, OPTIONS, Z, LABELS
    with np.load(CACHE / "tf_dose.npz") as f:
        Z = dict(f)
    results = {}
    for group, n in [("ALL", 36), ("AML", 8)]:
        LABELS = np.array([group, "Control"])
        META = cohort()
        OPTIONS = np.array(list(assignments(META.group.to_numpy(str), META.specimen.to_numpy())))
        assert len(set(map(tuple, OPTIONS))) == n
        with ProcessPoolExecutor(max_workers=int(os.getenv("DEPTH_CPUS", "8")),
                                 mp_context=multiprocessing.get_context("fork")) as pool:
            cube = np.stack(list(pool.map(draw, range(12))))
        for name, frame in report(cube):
            results.setdefault(name, []).append(frame.assign(task=group + " vs controls"))
    for key, frames in results.items():
        pd.concat(frames, ignore_index=True).to_csv(OUT / (key + ".tsv"), sep="\t",
                                                   index=False, float_format="%.11g")


if __name__ == "__main__":
    refit()
