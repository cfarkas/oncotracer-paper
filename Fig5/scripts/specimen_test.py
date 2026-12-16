"""Exact diagnostic label assignments within blood, marrow and mixed specimens.

The null is exchangeability of diagnosis within each specimen category. It is
not a test of whether the CpG data are conditionally independent of the other
measurements. Refitting every fold keeps the donor as the permutation unit.
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
import os
import warnings
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
import numpy as np
import pandas as pd

from native_depth import OUT, SBS, write
from multimodal_diagnosis import design, predict_one

LABELS = np.array(["ALL", "AML", "Control"])
MODELS = {"Genomic": ("CN", "SNV"), "EB50": ("Cells",), "All layers": ("CN", "SNV", "CpG", "Cells")}


def assignments(y, material):
    groups = []
    for name in np.unique(material):
        idx = np.flatnonzero(material == name)
        options = []
        for a in combinations(idx, sum(y[idx] == "ALL")):
            for b in combinations(np.setdiff1d(idx, a), sum(y[idx] == "AML")):
                options.append((list(a), list(b)))
        groups.append(options)
    for choice in product(*groups):
        shuffled = np.full(len(y), "Control", dtype=y.dtype)
        for a, b in choice:
            shuffled[a] = "ALL"
            shuffled[b] = "AML"
        yield shuffled


def prediction(parts, blocks, train, classes=LABELS):
    # On rare convergence warnings, solve the same penalized objective with
    # Newton-CG. Raise an exception if it too fails to converge.
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            return predict_one(parts, blocks, train, classes)
        except ConvergenceWarning:
            x, z = [np.column_stack([parts[k][i] for k in blocks]) for i in (0, 1)]
            fit = LogisticRegression(
                C=1, class_weight="balanced", solver="newton-cg", max_iter=1000, tol=1e-7
            ).fit(x, train)
            assert np.array_equal(fit.classes_, classes)
            return fit.predict_proba(z)


def evaluate_labels(y):
    # All permutations have the same class counts. Each repeat has the same
    # held-out donor, so the standardization can be cached independently of y.
    scores = {name: np.zeros(len(y)) for name in MODELS}
    for i, train, parts in FOLDS:
        for name, blocks in MODELS.items():
            prob = prediction(parts, blocks, y[train])
            scores[name][i] += np.log2(3 * prob[0, y[i] == LABELS].item()) / 12
    row = {name: np.mean([v[y == lab].mean() for lab in LABELS]) for name, v in scores.items()}
    row["With EB50"] = row["All layers"] - row["Genomic"]
    return row


def main():
    global FOLDS
    FOLDS = []
    features = pd.read_table(OUT / "layer_inputs.tsv").query("depth==0.03")
    meta = pd.read_table(OUT / "all_signature.tsv").set_index("sample").sort_index()
    y = meta.group.to_numpy().astype(str)
    for _, rep in features.groupby("replicate"):
        x = rep.set_index("sample").loc[meta.index]
        assert np.array_equal(x.group, y) and x.candidates.min() >= 20
        blocks = {
            "CN": x.filter(regex=r"^cn\d+$").to_numpy(),
            "SNV": x[SBS].div(x.candidates, axis=0).to_numpy(),
            "CpG": x.filter(regex=r"^[mh]\d+$").to_numpy(),
            "Cells": x.filter(like="EB50_").to_numpy(),
        }
        assert [a.shape[1] for a in blocks.values()] == [22, 6, 44, 17]
        for i in range(len(y)):
            train = np.delete(np.arange(len(y)), i)
            FOLDS.append((i, train, design(blocks, train, np.array([i]), False)))
    assert len(FOLDS) == 12 * 16
    options = list(assignments(y, meta.specimen.to_numpy()))
    assert len(set(map(tuple, options))) == len(options) == 1080
    observed = np.array([np.array_equal(y, v) for v in options])
    assert observed.sum() == 1
    full = (
        pd.read_table(OUT / "layer_metrics.tsv").query("depth==0.03 and metric=='bits'").set_index("model")
    )
    for name, score in evaluate_labels(y).items():
        np.testing.assert_allclose(score, full.loc[name, "estimate"], atol=1e-6)
    workers = int(os.environ.get("FIG5_CPUS", "20"))
    print("Refitting 1,080 label assignments within specimen categories", flush=True)
    import multiprocessing

    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
        scores = pd.DataFrame(pool.map(evaluate_labels, options, chunksize=2))
    scores["observed"] = observed
    scores["assignment"] = np.arange(len(scores))
    result = []
    for name in [*MODELS, "With EB50"]:
        actual = scores.loc[observed, name].item()
        extreme = (scores[name] >= actual - 1e-9).sum()
        result.append(
            dict(
                model=name,
                observed_bits=actual,
                assignments=len(scores),
                at_least_observed=extreme,
                raw_p=extreme / len(scores),
            )
        )
    write(scores, "specimen_permutations")
    write(pd.DataFrame(result), "specimen_tests")
    print(pd.DataFrame(result))


if __name__ == "__main__":
    main()
