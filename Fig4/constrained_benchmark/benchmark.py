"""Replay the December constrained-estimator comparison on known mixtures."""

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF

# Read the pinned pure-Python distributions with their original licenses.
# This keeps the optional factorization and solver dependencies local to this benchmark.
HERE = Path(__file__).resolve().parent
FIG = HERE.parent
PAPER = FIG.parent
DEPENDENCIES = FIG / "inputs/references"
TNT_COMMIT = "e416ab4e57aa8943b3a9c7bac4cb3b02b0bff887"
sys.path[:0] = [
    str(DEPENDENCIES / "tensorly-0.9.0-py3-none-any.whl"),
    str(DEPENDENCIES / ("pytntnn-" + TNT_COMMIT + ".zip") / ("pytntnn-" + TNT_COMMIT)),
]
from tensorly import cp_to_tensor
from tensorly.decomposition import non_negative_parafac_hals
from threadpoolctl import threadpool_limits

from estimators import GRID, SOLVERS, evaluate

sys.path[:0] = [str(FIG / "read_attention"), str(FIG / "cns_fine"), str(FIG / "scripts")]
import analyze as atlas_analysis
import score

OBS = FIG / "blood_strategies/adult_bulk_vae/run_20261201/observations"
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
OUT = None  # Temporary working directory set in the parent and each worker.


def references(tag):
    if tag.startswith("Tian") or tag.startswith("Zhou"):
        tian = tag == "Tian7"
        records = atlas_analysis.read_tsv(atlas_analysis.TIAN if tian else atlas_analysis.ATLAS)
        names = (
            atlas_analysis.load_json(FIG / "inputs/atlas_manifest.json")["brain_tian"]["cell_types"]
            if tian
            else next(
                r["cells"]
                for r in atlas_analysis.load_json(FIG / "single_cell/inputs/zhou_atlas_manifest.json")
                if r["id"] == "sc_zhou_cns38"
            )
        )
        return np.asarray([[float(r[c]) for c in names] for r in records]), np.asarray(names)
    with np.load(OBS / tag / "panel.npz") as z:
        return z["A"][:, z["supported"]].astype(float), z["classes"][z["supported"]]


def parafac_reference(original, rank, label):
    """Fit the training reference with the calibrated nonnegative CP/PARAFAC design."""
    # Each marker and named reference has a measured methylated fraction and its complement.
    # These are binary outcomes, not two independently measured cytosine chemistries.
    tensor = np.stack([original, 1 - original], axis=2)
    cp = non_negative_parafac_hals(
        tensor,
        rank=rank,
        random_state=4211,
        init="random",
        normalize_factors=False,
        n_iter_max=180,
        tol=2e-6,
        verbose=False,
    )
    rec = np.maximum(0, cp_to_tensor(cp))
    fitted = np.divide(rec[:, :, 0], rec.sum(2), out=original.copy(), where=rec.sum(2) > 1e-12)
    return (0.5 * (original + fitted)) if label == "half" else fitted


def factors(tag):
    original, names = references(tag)
    assert np.isfinite(original).all() and np.min(original) >= 0 and np.max(original) <= 1
    designs = {"original": original}
    for label, rank in [("half", max(2, round(len(names) / 2))), ("full", len(names))]:
        # A 50% direct-reference anchor preserves subtype identifiability at reduced rank.
        model = NMF(n_components=rank, init="nndsvda", random_state=4211, max_iter=650, tol=1e-4)
        reconstruction = model.fit_transform(original) @ model.components_
        fitted = np.clip(reconstruction, 0.0, 1.0)
        designs["NMF_" + label] = (0.5 * (original + fitted)) if label == "half" else fitted
        designs["CP_" + label] = parafac_reference(original, rank, label)
    np.savez(OUT / (tag + "_designs.npz"), classes=names, **designs)
    print("Reference fits", tag, original.shape, flush=True)


def packet(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def tv(y, p):
    return np.where(np.isfinite(p).all(1), 50 * np.abs(p - y).sum(1), 100.0)


def summarize(y, p, classes):
    if np.isfinite(p).all(1).any():
        fin = p[np.isfinite(p).all(1)]
        assert np.min(fin) >= -1e-7
    return score.metrics(y, p, classes)[0]


def save_prediction(path, y, p, classes):
    np.savez_compressed(path, truth=y, classes=classes, **p)


def blood(part, stage):
    inputs = packet(OUT / (part + "_designs.npz"))
    inputs.pop("classes")
    original_panel = packet(OBS / part / "panel.npz")
    labels = original_panel["classes"]
    supported = original_panel["supported"]
    if stage == "development":
        tasks = ["calibration"]
        settings = None
    else:
        tasks = [part] if part != "final" else [score.EXTERNAL, score.UNSEEN, "clinical"]
        settings = json.loads((OUT / (part + "_choice.json")).read_text())
    for name in tasks:
        obs = packet(OBS / part / (name + ".npz"))
        s = obs["sites"]
        c = obs["calls"]
        m = obs["meth"]
        y = obs["y"].astype(float)
        beta = np.divide(m, c, out=np.zeros_like(m, dtype=float), where=c > 0)
        weights = np.minimum(s, 20)
        valid = ((s > 0).sum(1) >= 50) & (s.sum(1) >= 100)
        keys = None if settings is None else list(settings.values())
        preds = evaluate(inputs, weights, beta, valid, keys, numerical=stage == "evaluation")
        for method, x in list(preds.items()):
            full = np.zeros((len(y), len(labels)))
            full[:, supported] = x
            full[~np.isfinite(x).all(1)] = np.nan
            preds[method] = full
        if name == "calibration":
            defs = {
                family: min(keys, key=lambda key: tv(y, preds[key]).mean())
                for family, keys in GRID.items()
            }
            (OUT / (part + "_choice.json")).write_text(json.dumps(defs))
        if name != "calibration":
            source = (
                score.OLD
                / "predictions"
                / f'{part}__{name}__{"measured" if name=="clinical" else "read"}.npz'
            )
            prior = packet(source)
            np.testing.assert_array_equal(obs["mask"], prior["mask"])
            if name != "clinical":
                np.testing.assert_array_equal(y, prior["y"])
            np.testing.assert_allclose(
                preds["NNLS"], prior["pred_NNLS_reproducible"], rtol=5e-5, atol=3e-6, equal_nan=True
            )
            preds["EB50"] = score.blood_consensus(
                {m: prior["pred_" + m] for m in ("BRM", "encoder_decoder")}
            )
        save_prediction(OUT / f"out_blood_{part}_{name}.npz", y, preds, labels)
        print("Blood", part, name, len(y), flush=True)


def cns(panel, stage):
    inp = packet(OUT / (panel + "_designs.npz"))
    classes = inp.pop("classes")
    keys = (
        None
        if stage == "development"
        else list(json.loads((OUT / "CNS_choice.json").read_text()).values())
    )
    files = sorted(OUT.glob("cases_" + panel + "_*_" + stage + ".npz"))
    if not files:
        raise FileNotFoundError((panel, stage))
    for f in files:
        obs = packet(f)
        sites = obs["sites"]
        depth = obs["depth"]
        designs = {k: a[sites] for k, a in inp.items()}
        y = obs["truth"]
        beta = obs["modified"] / depth
        w = np.minimum(depth, 20)
        valid = np.ones(len(y), bool)
        preds = evaluate(designs, w, beta, valid, keys, numerical=(stage == "evaluation"))
        if len(obs["archived"]):
            np.testing.assert_allclose(
                preds["NNLS"], obs["archived"], rtol=1e-6, atol=2e-8, equal_nan=True
            )
        save_prediction(OUT / f.name.replace("cases_", "out_cns_"), y, preds, classes)
        print(f.name, "scored", len(y), flush=True)


def choose_cns():
    frames = []
    for panel in ("Tian7", "Zhou38"):
        for f in sorted(OUT.glob(f"out_cns_{panel}_*_development.npz")):
            z = packet(f)
            y = z["truth"]
            frames.extend(
                dict(panel=panel, mask=f.name, method=m, err=tv(y, z[m]).mean())
                for keys in GRID.values()
                for m in keys
            )
    df = pd.DataFrame(frames)
    assert df.groupby("panel")["mask"].nunique().to_dict() == {"Tian7": 6, "Zhou38": 5}
    means = df.groupby(["method", "panel"]).err.mean().groupby("method").mean()
    best = {family: min(keys, key=means.get) for family, keys in GRID.items()}
    (OUT / "CNS_choice.json").write_text(json.dumps(best))
    locked = min(best, key=lambda m: means[best[m]])
    (OUT / "CNS_selected.json").write_text(
        json.dumps(dict(challenger=locked, development=means.to_dict(), parameters=best))
    )
    print("Development-selected", locked, best[locked], flush=True)


def blood_review():
    rows = []
    per = []
    pooled = {}
    truth = []
    controls = []
    names = ["outer_fold1", "outer_fold2", "outer_fold3", score.EXTERNAL, score.UNSEEN, "clinical"]
    previous = pd.DataFrame(PROTOCOL["frozen_blood_controls"])
    clinical = None
    maxgap = {s: 0.0 for s in SOLVERS}
    raw = []
    for name in names:
        part = name if name.startswith("outer") else "final"
        defs = json.loads((OUT / (part + "_choice.json")).read_text())
        z = packet(OUT / f"out_blood_{part}_{name}.npz")
        classes = z["classes"]
        y = z["truth"]
        preds = {m: z[k] for m, k in defs.items()}
        preds["EB50"] = z["EB50"]
        for s in SOLVERS:
            maxgap[s] = max(maxgap[s], float(np.nanmax(np.abs(z[s] - z["NNLS"]))))
        raw.append(
            dict(
                part=name,
                rows=len(y),
                negative=int(np.any(z["OLS_raw"] < -1e-8, axis=1).sum()),
                valid=int(
                    (
                        (z["OLS_raw"] >= -1e-8).all(1) & np.isclose(z["OLS_raw"].sum(1), 1, atol=2e-5)
                    ).sum()
                ),
            )
        )
        if name == "clinical":
            clinical = {m: bool(np.isfinite(p).all()) for m, p in preds.items()}
            continue
        if name.startswith("outer"):
            truth.append(y)
            for m, p in preds.items():
                pooled.setdefault(m, []).append(p)
        for method, p in preds.items():
            rows.append(dict(partition=name, method=method, **summarize(y, p, classes)))
    for m, v in pooled.items():
        rows.append(
            dict(
                partition="outer_pooled", method=m, **summarize(np.vstack(truth), np.vstack(v), classes)
            )
        )
    df = pd.DataFrame(rows)
    compare = previous[
        (previous.panel == score.FULL)
        & previous.method.isin([*score.CONTROLS, score.DEFAULT, score.CONSENSUS])
    ].to_dict("records")
    decisions = score.selection([*compare, *rows], {m: v for m, v in clinical.items() if m != "EB50"})
    df.to_csv(OUT / "blood_scores.tsv", sep="\t", index=False)
    (OUT / "blood_summary.json").write_text(
        json.dumps(dict(decision=decisions, solver_difference=maxgap, raw_ols=raw), indent=2)
    )
    print(
        "Blood winner",
        decisions["blood"],
        "passes",
        [c["method"] for c in decisions["candidates"] if c["eligible"]],
    )
    print(
        df[df.partition.isin(["outer_pooled", score.EXTERNAL, score.UNSEEN])]
        .pivot(index="method", columns="partition", values=["mean_TV_pp", "macro_f1"])
        .round(4)
        .to_string()
    )


def cns_review():
    sel = json.loads((OUT / "CNS_selected.json").read_text())
    defs = sel["parameters"]
    chosen = sel["challenger"]
    scores = []
    masks = []
    raw = []
    maxgap = {s: 0.0 for s in SOLVERS}
    for tag in ("development", "evaluation", "new_coverage"):
        for panel in ("Tian7", "Zhou38"):
            files = sorted(OUT.glob(f"out_cns_{panel}_*_{tag}.npz"))
            assert files
            bloc = [packet(f) for f in files]
            y = np.concatenate([v["truth"] for v in bloc])
            classes = bloc[0]["classes"]
            for m, k in defs.items():
                p = np.concatenate([v[k] for v in bloc])
                scores.append(dict(panel=panel, stage=tag, method=m, **summarize(y, p, classes)))
                for f, z in zip(files, bloc):
                    masks.append(
                        dict(
                            panel=panel,
                            stage=tag,
                            method=m,
                            mask=f.name,
                            change=float((tv(z["truth"], z[k]) - tv(z["truth"], z["NNLS"])).mean()),
                        )
                    )
            for v in bloc:
                signed = v["OLS_raw"]
                raw.append(
                    dict(
                        panel=panel,
                        stage=tag,
                        n=len(signed),
                        negative=int((signed < -1e-8).any(1).sum()),
                        valid=int(
                            ((signed >= -1e-8).all(1) & np.isclose(signed.sum(1), 1, atol=2e-5)).sum()
                        ),
                    )
                )
                for s in SOLVERS:
                    if s in v:
                        maxgap[s] = max(maxgap[s], float(np.nanmax(np.abs(v[s] - v["NNLS"]))))
    frame = pd.DataFrame(scores)
    frame.to_csv(OUT / "cns_scores.tsv", sep="\t", index=False)
    pd.DataFrame(masks).to_csv(OUT / "cns_mask_changes.tsv", sep="\t", index=False)
    means = frame.groupby(["method", "stage"])[["mean_TV_pp", "macro_f1", "assessment_rate"]].mean()
    out = {}
    for tag in ("development", "evaluation", "new_coverage"):
        a = means.loc[(chosen, tag), :]
        b = means.loc[("NNLS", tag), :]
        out[tag] = {
            "chosen": a.to_dict(),
            "baseline": b.to_dict(),
            "error_improved": bool(a.mean_TV_pp < b.mean_TV_pp - 1e-7),
            "f1_preserved": bool(a.macro_f1 >= b.macro_f1 - 0.01),
            "coverage_preserved": bool(a.assessment_rate >= b.assessment_rate),
        }
    (OUT / "cns_summary.json").write_text(
        json.dumps(
            dict(chosen=chosen, config=defs[chosen], results=out, solver_difference=maxgap, raw_ols=raw),
            indent=2,
        )
    )
    print("CNS development-selected", chosen, defs[chosen])
    print(means.round(4).unstack("stage").to_string())


def pair(ref, n, b, y, lab):
    return evaluate({"original": ref}, n, b, np.ones(len(y), bool), ["NNLS", "QP"])


def report(group, y, lab, p):
    return [dict(group=group, method=k, **summarize(y, v, lab)) for k, v in p.items()]


def atlas():
    root = FIG / "reference_refinement/caller_versions/dorado_sup52_cpg_v2/cns_benchmark"
    manifest = pd.read_csv(root / "source_data/synthetic_manifest.tsv", sep="\t")
    z = packet(root / "cache/evaluation_counts.npz")
    print("arrays", [(k, v.shape) for k, v in z.items()])
    M, N, Y, A = [z[k] for k in ("M", "N", "Y", "A")]
    rows = []
    for (split, i), g in manifest.groupby(["reference_split", "reference_index"]):
        saved = {v: [] for v in ("NNLS", "QP")}
        truth = []
        for sample, sub in g.groupby("sample"):
            ids = sub.id.to_numpy()
            mask = (N[ids[0]] > 0) & np.isfinite(A[i]).all(1)
            assert np.all(N[ids][:, mask] == N[ids[0], mask]) and mask.sum() > 10
            den = N[ids[0], mask]
            p = pair(A[i, mask], np.minimum(den, 20), M[ids][:, mask] / den, Y[ids], [])
            for k in saved:
                saved[k].append(p[k])
            truth.extend(Y[ids])
        y = np.stack(truth)
        rows += report(split, y, list(range(y.shape[1])), {k: np.vstack(v) for k, v in saved.items()})
    finish("atlas", rows)


def donors():
    import train, train_native

    rows = []
    gather = {}
    samples = train.read_table(train.INPUT / "molecule_sources.tsv")
    for fold in (1, 2, 3):
        labels, held, sites, A, bank = train.panel(samples, fold, "CNS")
        data = train.mixtures(labels, held, bank, 240, 18000 + fold * 173 + 1000 + 2)
        y = data[0]
        beta, n = [t.numpy() for t in train.package([data])[-1][0][-2:]]
        pred = pair(A.T, n, beta, y, labels)
        prev = packet(FIG / "read_attention/predictions" / f"CNS_fold{fold}.npz")
        np.testing.assert_array_equal(prev["truth"], y)
        np.testing.assert_allclose(prev["same_panel_NNLS"], pred["NNLS"], atol=3e-5)
        pred["NNLS"] = prev["same_panel_NNLS"]
        for key, values in dict(y=y, **pred).items():
            gather.setdefault(("held_donor_molecules", key), []).append(values)
        labels, held, sites, counts, A = train_native.panel(fold)
        y, raw = [
            v.numpy() for v in train_native.mixtures(labels, held, counts, 240, 70071 + fold * 491 + 2)
        ]
        prev = packet(FIG / "read_attention/predictions" / f"Native_fold{fold}.npz")
        np.testing.assert_array_equal(prev["truth"], y)
        for name, ref, weight, beta, control in [
            (
                "held_donor_combined_sites",
                A.sum(-1).T,
                raw.sum(-1) > 0,
                raw[:, :, 1:].sum(-1) / 4,
                "site_NNLS_combined",
            ),
            (
                "held_donor_separate_sites",
                A.reshape(2, -1).T,
                np.repeat(raw.sum(-1) > 0, 2, axis=1),
                raw[:, :, 1:].reshape(len(y), -1) / 4,
                "site_NNLS_separate",
            ),
        ]:
            pred = pair(ref, weight, beta, y, labels)
            np.testing.assert_allclose(prev[control], pred["NNLS"], atol=3e-5)
            pred["NNLS"] = prev[control]
            for key, values in dict(y=y, **pred).items():
                gather.setdefault((name, key), []).append(values)
    for name in sorted({n for n, k in gather}):
        y = np.vstack(gather[name, "y"])
        rows += report(
            name, y, list(range(y.shape[1])), {k: np.vstack(gather[name, k]) for k in ("NNLS", "QP")}
        )
    finish("donors", rows)


def finish(tag, rows):
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / ("transport_" + tag + ".tsv"), sep="\t", index=False)
    print(
        frame[["group", "method", "mixtures", "assessment_rate", "mean_TV_pp", "macro_f1"]]
        .round(5)
        .to_string(index=False)
    )


def set_workspace(path):
    global OUT
    OUT = Path(path)


def run_piece(job):
    task, *args = job
    actions = {"design": factors, "CNS": cns, "blood": blood, "cross_atlas": atlas, "donors": donors}
    return actions[task](*args)


def combine(work, destination):
    """Save the paired scores and decisions. Keep the per-draw work arrays temporary."""
    blood_scores = pd.read_csv(work / "blood_scores.tsv", sep="\t").rename(
        columns={"partition": "stage"}
    )
    blood_scores.insert(0, "panel", "Blood17")
    brain_scores = pd.read_csv(work / "cns_scores.tsv", sep="\t")
    transport = pd.concat(
        [pd.read_csv(work / f"transport_{tag}.tsv", sep="\t") for tag in ("atlas", "donors")],
        ignore_index=True,
    )
    transport = transport.rename(columns={"group": "stage"}).assign(panel="CNS transfer")
    result = pd.concat([blood_scores, brain_scores, transport], ignore_index=True)
    result.to_csv(destination / "method_scores.tsv", sep="\t", index=False)
    blood_summary = json.loads((work / "blood_summary.json").read_text())
    brain_summary = json.loads((work / "cns_summary.json").read_text())
    outcome = dict(
        blood=blood_summary["decision"]["blood"],
        CNS=brain_summary["chosen"],
        blood_adoption=blood_summary["decision"]["candidates"],
        CNS_confirmations=brain_summary["results"],
        max_difference_from_NNLS_fraction={
            "blood": blood_summary["solver_difference"],
            "CNS": brain_summary["solver_difference"],
        },
        signed_OLS_blood=blood_summary["raw_ols"],
        signed_OLS_CNS=brain_summary["raw_ols"],
        tuned_CNS=json.loads((work / "CNS_choice.json").read_text()),
        tuned_blood={
            p: json.loads((work / (p + "_choice.json")).read_text()) for p in [*score.OUTER, "final"]
        },
    )
    (destination / "comparison.json").write_text(json.dumps(outcome, indent=2, allow_nan=False) + "\n")


def verify_sources():
    for name, expected in PROTOCOL["sources_sha256"].items():
        with (PAPER / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError("The frozen input has changed: " + name)


def verify_decisions():
    """Check the frozen challenge against raw simulated CpG counts and the blood selection rule."""
    table = pd.read_csv(HERE / "method_scores.tsv", sep="\t")
    report = json.loads((HERE / "comparison.json").read_text())
    blood = table[table.panel.eq("Blood17")].rename(columns={"stage": "partition"})
    controls = PROTOCOL["frozen_blood_controls"]
    clinical = {c["method"]: c["gates"]["clinical"] for c in report["blood_adoption"]}
    decision = score.selection([*controls, *blood.to_dict("records")], clinical)
    if decision["blood"] != report["blood"] or decision["candidates"] != report["blood_adoption"]:
        raise ValueError("The stored blood decision differs from its numeric benchmarks")

    counts = 0
    with zipfile.ZipFile(HERE / "known_cns_mixtures.zip") as archive:
        for panel in ("Tian7", "Zhou38"):
            ref, classes = references(panel)
            for stage in ("development", "evaluation", "new_coverage"):
                rows = table[table.panel.eq(panel) & table.stage.eq(stage)].set_index("method")
                names = [
                    s
                    for s in archive.namelist()
                    if s.startswith("cases_" + panel + "_") and s.endswith("_" + stage + ".npz")
                ]
                truth, base, candidate = [], [], []
                for name in sorted(names):
                    with archive.open(name) as stream, np.load(stream) as data:
                        design = ref[data["sites"]]
                        depth = data["depth"]
                        old_fit = atlas_analysis.solver(design, depth, "NNLS_depth")
                        new_fit = atlas_analysis.solver(design, depth, "QP_simplex")
                        modified = data["modified"]
                        truth.extend(data["truth"])
                        fitted = np.array([old_fit(m) for m in modified])
                        if len(data["archived"]):
                            np.testing.assert_allclose(fitted, data["archived"], atol=2e-8, rtol=0)
                        base.extend(fitted)
                        candidate.extend(new_fit(m) for m in modified)
                for key, pred in [("NNLS", base), ("QP", candidate)]:
                    observed = summarize(np.asarray(truth), np.asarray(pred), classes)
                    for field in ("mixtures", "mean_TV_pp", "macro_f1", "assessment_rate"):
                        np.testing.assert_allclose(
                            observed[field], rows.loc[key, field], atol=1e-7, rtol=0
                        )
                counts += len(truth)
    agg = (
        table[table.panel.isin(["Tian7", "Zhou38"])]
        .groupby(["stage", "method"], as_index=True)[["mean_TV_pp", "macro_f1", "assessment_rate"]]
        .mean()
    )
    development = agg.loc["development", "mean_TV_pp"]
    winner = development.idxmin()
    if winner != report["CNS"]:
        raise ValueError("The lowest CNS development error differs from the reported choice")
    winner_row, baseline = agg.loc[("evaluation", winner)], agg.loc[("evaluation", "NNLS")]
    if not (
        winner_row.mean_TV_pp < baseline.mean_TV_pp
        and winner_row.macro_f1 >= baseline.macro_f1 - 0.01
        and winner_row.assessment_rate >= baseline.assessment_rate
    ):
        raise ValueError("The selected CNS challenger failed held-out confirmation")
    print(f"Verified the blood selection and both CNS fits on {counts:,} known mixtures.", flush=True)


def compare_replay(result):
    keys = ["panel", "stage", "method"]

    def ordered(folder):
        return (
            pd.read_csv(folder / "method_scores.tsv", sep="\t").sort_values(keys).reset_index(drop=True)
        )

    pd.testing.assert_frame_equal(
        ordered(result), ordered(HERE), check_exact=False, rtol=1e-7, atol=1e-7
    )
    current = json.loads((result / "comparison.json").read_text())
    original = json.loads((HERE / "comparison.json").read_text())
    for key in (
        "blood",
        "CNS",
        "blood_adoption",
        "tuned_CNS",
        "tuned_blood",
        "signed_OLS_blood",
        "signed_OLS_CNS",
    ):
        if current[key] != original[key]:
            raise ValueError("Replayed decisions differ in " + key)
    print(
        "The fraction and detection scores, tuned settings and cohort decisions reproduce the saved benchmark.",
        flush=True,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--output", type=Path, help="Optionally retain the reproduced score table and decisions."
    )
    cli.add_argument("--workers", type=int, default=2, help="Parallel CPU workers.")
    cli.add_argument(
        "--verify", action="store_true", help="Verify the saved comparison against its frozen inputs."
    )
    args = cli.parse_args()
    if args.workers < 1:
        cli.error("--workers must be positive")
    verify_sources()
    if args.verify:
        with threadpool_limits(limits=1):
            verify_decisions()
        return
    panels = ("Tian7", "Zhou38")
    parts = [*score.OUTER, "final"]
    with tempfile.TemporaryDirectory(prefix="figure4_constraints_") as temp, threadpool_limits(limits=1):
        set_workspace(temp)
        with zipfile.ZipFile(HERE / "known_cns_mixtures.zip") as package:
            for name in package.namelist():
                if name != Path(name).name or not name.startswith("cases_") or not name.endswith(".npz"):
                    raise ValueError("Unexpected CNS input file " + name)
                with package.open(name) as src, (OUT / name).open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        with ProcessPoolExecutor(
            args.workers, mp_context=get_context("fork"), initializer=set_workspace, initargs=(temp,)
        ) as pool:
            list(pool.map(run_piece, [("design", p) for p in [*panels, *parts]]))
            list(
                pool.map(
                    run_piece,
                    [("CNS", p, "development") for p in panels]
                    + [("blood", p, "development") for p in parts],
                )
            )
            choose_cns()
            list(
                pool.map(
                    run_piece,
                    [("CNS", p, s) for s in ("evaluation", "new_coverage") for p in panels]
                    + [("blood", p, "evaluation") for p in parts],
                )
            )
            list(pool.map(run_piece, [("cross_atlas",), ("donors",)]))
        blood_review()
        cns_review()
        result = OUT / "report"
        result.mkdir()
        combine(OUT, result)
        compare_replay(result)
        if args.output:
            destination = args.output.resolve()
            destination.mkdir(parents=True, exist_ok=True)
            for file in result.iterdir():
                with tempfile.NamedTemporaryFile(dir=destination, delete=False) as stream:
                    temp_path = Path(stream.name)
                    with file.open("rb") as source:
                        shutil.copyfileobj(source, stream)
                temp_path.replace(destination / file.name)


if __name__ == "__main__":
    main()
