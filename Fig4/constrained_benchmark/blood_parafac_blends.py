"""Reproduce fixed PARAFAC substitutions in the published 17-state EB50 blood benchmark."""

import argparse
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import benchmark as bench
from blood_ensembles import blend
from estimators import solve_all

SCORE_FILE = "blood_parafac_blends.tsv"
COMPONENTS = ("encoder_decoder", "BRM", "CP")
RECIPES = {
    "encoder_PARAFAC": {"encoder_decoder": 0.5, "CP": 0.5},
    "Bayesian_PARAFAC": {"BRM": 0.5, "CP": 0.5},
    "three_equal": {"encoder_decoder": 1 / 3, "BRM": 1 / 3, "CP": 1 / 3},
}


def predict_partition(part):
    """Reconstruct the PARAFAC fit selected on this partition's calibration mixtures."""
    tuned = json.loads((bench.HERE / "comparison.json").read_text())["tuned_blood"][part]["CP"]
    original, supported_names = bench.references(part)
    label = {"CP_half": "half", "CP_full": "full"}[tuned]
    rank = max(2, round(len(supported_names) / 2)) if label == "half" else len(supported_names)
    design = bench.parafac_reference(original, rank, label)
    panel = bench.packet(bench.OBS / part / "panel.npz")
    classes, supported = panel["classes"], panel["supported"]
    np.testing.assert_array_equal(classes[supported], supported_names)
    names = (
        [part] if part in bench.score.OUTER else [bench.score.EXTERNAL, bench.score.UNSEEN, "clinical"]
    )
    datasets = {}
    for name in names:
        obs = bench.packet(bench.OBS / part / (name + ".npz"))
        kind = "measured" if name == "clinical" else "read"
        prior = bench.packet(bench.score.OLD / "predictions" / f"{part}__{name}__{kind}.npz")
        np.testing.assert_array_equal(classes, prior["classes"])
        np.testing.assert_array_equal(obs["mask"], prior["mask"])
        if name != "clinical":
            np.testing.assert_array_equal(obs["y"], prior["y"])
        sites, calls = obs["sites"], obs["calls"]
        beta = np.divide(obs["meth"], calls, out=np.zeros_like(calls, dtype=float), where=calls > 0)
        valid = ((sites > 0).sum(axis=1) >= 50) & (sites.sum(axis=1) >= 100)
        fit = solve_all(design, np.minimum(sites, 20), beta, ["CP"], valid)["CP"]
        cp = np.zeros((len(fit), len(classes)), dtype=float)
        cp[:, supported] = fit
        cp[~np.isfinite(fit).all(axis=1)] = np.nan
        components = {
            "encoder_decoder": prior["pred_encoder_decoder"],
            "BRM": prior["pred_BRM"],
            "CP": cp,
        }
        predictions = {
            **components,
            bench.score.CONSENSUS: bench.score.blood_consensus(components),
            **{m: blend(components, weights) for m, weights in RECIPES.items()},
        }
        datasets[name] = (obs["y"], classes, predictions)
    return datasets


def compare(datasets):
    """Keep the original blood decision criteria and reserve GSE184269 for reporting."""
    score = bench.score
    folds = [datasets[p] for p in score.OUTER]
    classes = folds[0][1]
    for _, names, _ in datasets.values():
        np.testing.assert_array_equal(names, classes)
    datasets["outer_pooled"] = (
        np.concatenate([d[0] for d in folds]),
        classes,
        {m: np.concatenate([d[2][m] for d in folds]) for m in folds[0][2]},
    )
    clinical = datasets["clinical"][2]
    available = {
        m: bool(
            np.isfinite(clinical[m]).all()
            and (clinical[m] >= 0).all()
            and np.allclose(clinical[m].sum(axis=1), 1, atol=2e-5)
        )
        for m in RECIPES
    }
    reference = pd.read_csv(bench.HERE / "method_scores.tsv", sep="\t")
    reference = reference[reference.panel.eq("Blood17")].set_index(["stage", "method"])
    rows = []
    for name in [*score.OUTER, "outer_pooled", score.EXTERNAL, score.UNSEEN]:
        truth, _, methods = datasets[name]
        baseline = bench.summarize(truth, methods[score.CONSENSUS], classes)
        for method, predictions in methods.items():
            metrics = bench.summarize(truth, predictions, classes)
            if method in ("CP", score.CONSENSUS):
                recorded = reference.loc[(name, "CP" if method == "CP" else "EB50")]
                for field in ("mean_TV_pp", "macro_f1", "assessment_rate"):
                    np.testing.assert_allclose(metrics[field], recorded[field], atol=1e-7, rtol=0)
            rows.append(
                dict(
                    partition=name,
                    method=method,
                    **metrics,
                    change_in_mean_error_pp=metrics["mean_TV_pp"] - baseline["mean_TV_pp"],
                    change_in_macro_f1=metrics["macro_f1"] - baseline["macro_f1"],
                )
            )
    decision = score.selection([*bench.PROTOCOL["frozen_blood_controls"], *rows], available)
    candidates = {c["method"]: c for c in decision["candidates"]}
    for row in rows:
        method = row["method"]
        if method in candidates:
            row["passes_blood_rule"] = "yes" if candidates[method]["eligible"] else "no"
            row["failed_criteria"] = ",".join(k for k, v in candidates[method]["gates"].items() if not v)
            row["selected_in_comparison"] = "yes" if method == decision["blood"] else "no"
            row["assessable_clinical_libraries"] = int(np.isfinite(clinical[method]).all(axis=1).sum())
    return pd.DataFrame(rows), decision["blood"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--output", type=Path, help="Directory for an additional copy of the score table."
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    bench.verify_sources()
    with threadpool_limits(limits=1), ProcessPoolExecutor(max_workers=min(4, args.workers)) as pool:
        datasets = {
            name: data
            for part in pool.map(predict_partition, [*bench.score.OUTER, "final"])
            for name, data in part.items()
        }
    scores, winner = compare(datasets)
    saved = bench.HERE / SCORE_FILE
    if saved.is_file():
        normalized = scores.fillna(
            {"failed_criteria": "", "passes_blood_rule": "", "selected_in_comparison": ""}
        )
        expected = pd.read_csv(saved, sep="\t").fillna(
            {"failed_criteria": "", "passes_blood_rule": "", "selected_in_comparison": ""}
        )
        pd.testing.assert_frame_equal(normalized, expected, check_dtype=False, rtol=1e-7, atol=1e-7)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=args.output, delete=False) as stream:
            scores.to_csv(stream, sep="\t", index=False)
        os.replace(stream.name, args.output / SCORE_FILE)
    print(
        scores[scores.partition.isin(["outer_pooled", bench.score.EXTERNAL, bench.score.UNSEEN])][
            ["method", "partition", "mean_TV_pp", "macro_f1"]
        ]
        .round(4)
        .to_string(index=False)
    )
    print("Selected by the fixed blood rule in this retrospective comparison:", winner)


if __name__ == "__main__":
    main()
