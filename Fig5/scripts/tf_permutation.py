"""Exact diagnosis permutations within specimen type at 0.03×, refitting every fold."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from tf_diagnosis import DOSE, MODELS, blocks
from tf_common import CACHE, load, save
from specimen_test import assignments, prediction, design, LABELS

COMPARE = [
    "TF pooled",
    "TF core",
    "TF joint",
    "Read states",
    "EB50 + TF",
    "EB50 + TF joint",
    "EB50 + read states",
]
ADDITIONS = {
    "TF beyond EB50": "EB50 + TF",
    "Joint beyond EB50": "EB50 + TF joint",
    "Read states beyond EB50": "EB50 + read states",
}


def compact(train, test):
    # Preserve inner products and the L2 penalty by an orthogonal change of basis.
    # This avoids repeated fits in a 754-dimensional space with only 15 training rows.
    if train.shape[1] <= 16:
        return train, test
    full = np.vstack([train, test])
    gram = full @ full.T
    values, vectors = np.linalg.eigh(gram)
    a = vectors * np.sqrt(np.maximum(values, 0))
    np.testing.assert_allclose(a @ a.T, gram, atol=1e-8)
    return a[:-1], a[-1:]


def score(y):
    result = np.zeros((len(COMPARE), len(y)))
    for i, train, parts in FOLDS:
        truth = np.where(y[i] == LABELS)[0][0]
        for j, name in enumerate(COMPARE):
            p = prediction(parts, MODELS[name], y[train])
            result[j, i] += np.log2(3 * p[0, truth]) / 12
    values = np.mean([result[:, y == label].mean(1) for label in LABELS], axis=0)
    return dict(zip(COMPARE, values))


def main():
    global FOLDS
    meta = load("all_signature").set_index("sample").sort_index()
    y = meta.group.to_numpy(str)
    options = list(assignments(y, meta.specimen.to_numpy()))
    old = load("specimen_permutations").sort_values("assignment")
    observed = np.array([np.array_equal(y, t) for t in options])
    assert len(set(map(tuple, options))) == 1080 and np.array_equal(observed, old.observed)
    FOLDS = []
    with np.load(CACHE / "tf_dose.npz") as src:
        z = dict(src)
    for _, draw in DOSE.query("depth==.03").groupby("replicate"):
        x, data = blocks(draw, z)
        vals = {k: v.loc[meta.index].to_numpy(dtype=float) for k, v in data.items()}
        for i in range(len(y)):
            train = np.delete(np.arange(len(y)), i)
            fitted = design(vals, train, np.array([i]), False)
            FOLDS.append((i, train, {k: compact(*v) for k, v in fitted.items()}))
    expected = load("tf_metrics").query("depth==0.03 and metric=='bits'").set_index("model").estimate
    for name, value in score(y).items():
        np.testing.assert_allclose(value, expected[name], atol=1e-6)
    print("Refitting all 1,080 assignments", flush=True)
    with ProcessPoolExecutor(
        int(os.getenv("FIG5_CPUS", 26)), mp_context=multiprocessing.get_context("fork")
    ) as pool:
        out = pd.DataFrame(pool.map(score, options, chunksize=2))
    out["observed"] = observed
    out["assignment"] = old.assignment.to_numpy()
    for name, model in ADDITIONS.items():
        out[name] = out[model] - old.EB50
    results = []
    for name in COMPARE + list(ADDITIONS):
        actual = out.loc[observed, name].item()
        np.testing.assert_allclose(actual, expected[name], atol=1e-6)
        more = (out[name] >= actual - 1e-8).sum()
        results.append(
            dict(
                model=name,
                observed_bits=actual,
                assignments=len(out),
                at_least_observed=more,
                raw_p=more / len(out),
            )
        )
    s = pd.DataFrame(results)
    s["q"] = false_discovery_control(s.raw_p)
    save(out, "tf_permutations")
    save(s, "tf_permutation_tests")
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
