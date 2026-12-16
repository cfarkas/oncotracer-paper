"""Refit the published blood components and compare them on the original observations."""
import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
FIG = HERE.parents[1]
OLD = FIG / "blood_strategies/run_20261128"
ATT = FIG / "read_attention"
OBS = FIG / "blood_strategies/adult_bulk_vae/run_20261201/observations"
CAL = ATT / "predictions/ensemble_calibration"
sys.path[:0] = [str(FIG / "blood_strategies/scripts"), str(ATT)]
import core
import neural
import run_benchmark as bench
import score

from after_downloads import EXPECTED, check_downloads

METHODS = ("encoder_decoder", "BRM")
MIXTURES_PER_MASK = 3000


def archive(path):
    with np.load(path, allow_pickle=False) as source:
        return {key: source[key] for key in source.files}


def store(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".writing.npz")
    np.savez_compressed(temporary, **values)
    temporary.replace(path)


def same_mix(observations, predictions):
    for key in ("y", "mask", "profiles"):
        if key in observations and not np.array_equal(observations[key], predictions[key]):
            raise ValueError("Different held-out mixtures or coverage ordering in " + key)


def names_for(part):
    return [score.EXTERNAL, score.UNSEEN, "clinical"] if part == "final" else [part]


def pred_name(part, name):
    return f'{part}__{name}__{"measured" if name == "clinical" else "read"}.npz'


def fit_encoder(run, ref, patient, classes, part, fold, fit, stats, ix, device):
    folder = run / "models" / part
    folder.mkdir(parents=True, exist_ok=True)
    record_path = folder / "encoder_decoder.json"
    weights = folder / "encoder_decoder.pt"
    if record_path.exists():
        record = core.load_json(record_path)
        core.verify(record["encoder_decoder"]["model"])
        model = neural.EncoderDecoder(len(ix), classes)
        model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
        return model.eval()

    keep, held = bench.replicates(ref, fit, fold)[0]
    inner = core.ReferenceStats(ref, classes, keep)
    inner_ix = core.reproducible_panel(inner, patient, bench.ED_QUOTA)
    seed = bench.SEED + 20000 + 1000 * (fold + 2)

    def pool(group, regions, offset):
        return bench.simulate_many(ref, patient, classes, group, regions, MIXTURES_PER_MASK,
                                   seed + offset, "read", bench.TRAIN_RHOS, chunks=60, platform_shift=1.0)

    calibration = bench.simulate_many(ref, patient, classes, held, inner_ix, 48, seed + 3,
                                      "read", bench.RHO, chunks=4,
                                      allowed_classes=bench.allowed_classes(ref, classes, held, inner))
    log = lambda message: print(part, message, flush=True)
    log("Training encoder with a held-out inner partition for epoch selection")
    training = pool(keep, inner_ix, 1)
    tuned, inner_history, epochs = neural.train_encoder_decoder(
        training, calibration, inner.A[inner_ix], classes, device,
        epochs=40, minimum_epochs=10, seed=bench.SEED, log=log)
    val = bench.mask_unsupported(neural.predict_encoder_decoder(tuned, calibration, device),
                                 inner.supported, calibration["sites"])
    inner_error = 100 * float(np.nanmean(bench.tv_of(val, calibration["y"])))
    baseline = core.batch_fit(calibration, core.Panel("inner", inner_ix, inner, inner_ix),
                              "nnls", workers=bench.WORKERS)["pred"]
    nnls_error = 100 * float(np.nanmean(bench.tv_of(baseline, calibration["y"])))
    del training, tuned, inner, baseline
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    log("Fitting on every eligible training group in this partition")
    training = pool(fit, ix, 4)
    sampled = set(np.unique(training["profiles"])) - {-1}
    if sampled != set(map(int, fit)):
        raise ValueError("A fitting profile was missing from the supervised training pool")
    model, history, _ = neural.train_encoder_decoder(training, None, stats.A[ix], classes, device,
                                                      fixed_epochs=epochs, seed=bench.SEED + 1, log=log)
    model.to("cpu").eval()
    temporary = weights.with_suffix(".writing.pt")
    torch.save(model.state_dict(), temporary)
    temporary.replace(weights)
    record = core.load_json(OLD / "models" / part / "encoder_decoder.json")
    record.update(partition=part, refitted_component="encoder_decoder", partition_panel_regions=len(ix),
                  inner_panel_regions=len(inner_ix), training_mixtures=len(training["y"]),
                  inner_validation_held_studies=sorted(set(ref["study"][held])),
                  inner_validation_mixtures=len(calibration["y"]), inner_validation_NNLS_mean_TV_pp=nnls_error,
                  training_profile_ids=sorted(map(str,ref["id"][list(sampled)])),
                  partition_marker_source=core.stamp(OBS / part / "panel.npz"), completed_at=core.now())
    record["encoder_decoder"] = dict(best_epoch=epochs, inner_history=inner_history, final_history=history,
                                    inner_validation_mean_TV_pp=inner_error, model=core.stamp(weights))
    record["other_variants"] = "Targeted and gated comparators retain their original saved fits."
    core.write_json(record_path, record)
    return model


def predict(refit_model, data, panel, recipe):
    result = core.batch_fit(data, panel, "brm", workers=bench.WORKERS,
                            model=bench.brm_model(panel, recipe["lam"], recipe["outlier"], recipe["temper"]))
    ed = bench.mask_unsupported(neural.predict_encoder_decoder(refit_model, data, "cpu"),
                                panel.supported, data["sites"])
    return ed, result


def calibration(run, original, patient, classes, part, fold, model, panel, recipe, old_ix):
    target = run / "ensemble_calibration" / (part + ".npz")
    previous = archive(CAL / (part + ".npz"))
    receipt = core.load_json(CAL / (part + ".json"))
    fit, _ = core.outer_partition(original, fold)
    _, cal = bench.replicates(original, fit, fold)[0]
    oldstats = core.ReferenceStats(original, classes, fit)
    if sorted(set(original["group"][cal])) != receipt["calibration_groups"]:
        raise ValueError("The original calibration donor groups changed")
    data = bench.simulate_many(original, patient, classes, cal, old_ix, 48, receipt["seed"], "read",
                               bench.RHO, chunks=8, allowed_classes=bench.allowed_classes(original, classes, cal, oldstats))
    same_mix(data, previous)
    enc, brm = predict(model, data, panel, recipe)
    previous.update(pred_encoder_decoder=enc, pred_BRM=brm["pred"])
    store(target, previous)
    inputs = [CAL / (part + ".npz"), CAL / (part + ".json"), run / "models" / part / "encoder_decoder.json",
              run / "models" / part / "bayesian_reference.npz", run / "models" / part / "bayesian_recipe.json"]
    receipt.update(inputs=[core.stamp(p) for p in inputs], output=core.stamp(target))
    core.write_json(target.with_suffix(".json"), receipt)


def partition(run, ref, original, patient, classes, part, fold, device):
    folder = run / "models" / part
    done = folder / "evaluated.json"
    if done.exists():
        for item in core.load_json(done)["outputs"]:
            core.verify(item)
        return
    fit, test = core.outer_partition(ref, fold)
    protected = np.concatenate([test, *core.external_tests(ref).values()])
    if set(ref["group"][fit]) & set(ref["group"][protected]):
        raise ValueError("Training and assessment donors overlap")
    stats = core.ReferenceStats(ref, classes, fit)
    published_panel = archive(OBS / part / "panel.npz")
    ix = published_panel["ix"]
    oldfit, _ = core.outer_partition(original, fold)
    oldstats = core.ReferenceStats(original, classes, oldfit)
    tuning = core.load_json(OLD / "models" / part / "tuning.json")
    for method in ("BRM", "NNLS_reproducible"):
        if not np.array_equal(core.reproducible_panel(oldstats, patient, tuning[method]["quota"]), ix):
            raise ValueError("Paired calibration and assessment require the original shared CpG panel")
    if list(published_panel["classes"]) != classes or not np.array_equal(stats.supported, published_panel["supported"]):
        raise ValueError("Reference states changed in the paired comparison")
    del oldstats
    model = fit_encoder(run, ref, patient, classes, part, fold, fit, stats, ix, device)
    panel = core.Panel("brm", ix, stats, ix)
    store(folder / "bayesian_reference.npz", dict(ix=ix, mean=panel.A, variance=panel.V,
                                                  supported=panel.supported, classes=np.array(classes)))
    core.write_json(folder / "bayesian_recipe.json", dict(parameters=tuning["BRM"], groups=sorted(set(ref["group"][fit])),
                    marker_protocol="Frozen published CpG panel and Bayesian hyperparameters; study-balanced refitted moments.",
                    reference=core.stamp(folder / "bayesian_reference.npz")))
    outputs = []
    for name in names_for(part):
        data = archive(OBS / part / (name + ".npz"))
        filename = pred_name(part, name)
        previous = archive(OLD / "predictions" / filename)
        same_mix(data, previous)
        ed, brm = predict(model, data, panel, tuning["BRM"])
        lower, upper = bench.intervals(brm["concentration"])
        previous.update(pred_encoder_decoder=ed, pred_BRM=brm["pred"], regions_BRM=brm["regions"],
                        rho_BRM=brm["rho"], lower_BRM=lower, upper_BRM=upper,
                        supported_BRM=stats.supported, supported_encoder_decoder=stats.supported)
        target = run / "predictions" / filename
        store(target, previous)
        outputs.append(target)
    calibration(run, original, patient, classes, part, fold, model, panel, tuning["BRM"], ix)
    outputs.extend([folder / p for p in ("encoder_decoder.pt", "encoder_decoder.json",
                                         "bayesian_reference.npz", "bayesian_recipe.json")])
    outputs.extend([run / "ensemble_calibration" / (part + suffix) for suffix in (".npz", ".json")])
    core.write_json(done, dict(fitting_profiles=len(fit), fitting_studies=sorted(set(ref["study"][fit])),
                               protected_groups=sorted(set(ref["group"][protected])), outputs=[core.stamp(p) for p in outputs]))


def results(run, ref):
    pool = {"original": [], "refit": []}
    scores = {}
    for tag in [*score.OUTER, score.EXTERNAL, score.UNSEEN, "outer_pooled"]:
        row = {}
        for key, root in (("original", OLD), ("refit", run)):
            if tag == "outer_pooled":
                y, p = [np.concatenate(items) for items in zip(*pool[key])]
            else:
                part = tag if tag in score.OUTER else "final"
                a = archive(root / "predictions" / pred_name(part, tag))
                y, p = a["y"], score.blood_consensus({m:a["pred_"+m] for m in METHODS})
                if tag in score.OUTER:
                    pool[key].append((y, p))
            values, _ = score.metrics(y, p, core.class_list(ref))
            row.update({key+"_error":float(values["mean_TV_pp"]), key+"_f1":float(values["macro_f1"]),
                        key+"_assessable":int(values["assessable"])})
        scores[tag] = row
    clinical = archive(run / "predictions" / pred_name("final", "clinical"))
    pred = score.blood_consensus({m:clinical["pred_"+m] for m in METHODS})
    gates = {"assessable_clinical":bool(np.isfinite(pred).all() and np.allclose(pred.sum(axis=1),1,atol=2e-5))}
    for tag in ("outer_pooled", score.EXTERNAL):
        row = scores[tag]
        gates[tag+"_error"] = row["refit_error"] < row["original_error"]
        gates[tag+"_f1"] = row["refit_f1"] >= row["original_f1"] - .01
        gates[tag+"_coverage"] = row["refit_assessable"] >= row["original_assessable"]
    active = core.eligible(ref)
    paths = [*(f for f in (run / "predictions").glob("*.npz")), run / "provenance/inputs.json",
             run / "source_data/encoder_decoder_training.tsv"]
    for part in bench.PARTITIONS:
        paths.extend(run / "models" / part / name for name in ("encoder_decoder.pt", "encoder_decoder.json"))
    replacements = {str((OLD / f.relative_to(run)).relative_to(FIG)):core.stamp(f) for f in paths}
    return dict(adopted=all(gates.values()), gates=gates, scores=scores, profiles=int(active.sum()),
                studies=len(set(ref["study"][active])), calibration_directory=str(run/"ensemble_calibration"),
                replacements=replacements, completed_at=core.now(), protected_reporting_set=score.UNSEEN,
                rule="Lower pooled-fold and independent-study mean fraction error, macro F1 loss at most 0.01 on each, preserved assessment coverage and valid clinical compositions. The unseen donors are reporting-only.")


def audit_blends(run, record):
    methods = [score.CONSENSUS, *score.ensembles.CANDIDATES]
    rows, _, clinical = score.historical(refit_run=run)
    choices = score.selection(rows, {m:clinical[m] for m in methods})
    by = {(r["partition"],r["method"]):r for r in rows}
    assessments = []
    for choice in choices["candidates"]:
        method = choice["method"]
        comparisons = {}
        for part in ("outer_pooled", score.EXTERNAL):
            base = record["scores"][part]
            row = by[part, method]
            comparisons[part] = dict(
                lower_error=bool(row["mean_TV_pp"] < base["original_error"]),
                preserved_f1=bool(row["macro_f1"] >= base["original_f1"]-.01),
                preserved_coverage=bool(row["assessable"] >= base["original_assessable"]))
        assessments.append(dict(method=method, refit_protocol=choice, versus_published=comparisons,
            passes_both=bool(choice["eligible"] and all(all(v.values()) for v in comparisons.values()))))
    table = run/"source_data/refit_blend_scores.tsv"
    columns = ["partition","method","mixtures","assessable","mean_TV_pp","macro_f1","macro_precision","macro_recall","absent_FPR_pct"]
    frame = pd.DataFrame([r for r in rows if r["method"] in methods])
    temporary = table.with_suffix(".writing.tsv")
    frame[columns].to_csv(temporary, sep="\t", index=False, float_format="%.12g")
    temporary.replace(table)
    calibration = run/"ensemble_calibration"
    inputs = [run/"predictions"/pred_name(part,name) for part in bench.PARTITIONS for name in names_for(part)]
    inputs.extend(calibration/(part+".json") for part in bench.PARTITIONS)
    inputs.extend(score.VAE/"predictions"/(part+"__"+name+".npz") for part in bench.PARTITIONS for name in names_for(part))
    inputs.extend(OLD/"predictions"/pred_name(part,name) for part in bench.PARTITIONS for name in names_for(part))
    inputs.extend((ATT/"ensemble_protocol.json", Path(__file__), Path(score.__file__), Path(score.ensembles.__file__)))
    receipt = run/"provenance/refit_blend_comparison.json"
    core.write_json(receipt, dict(candidate_count=len(methods)-1, reference=score.CONSENSUS,
        decision_partitions=["outer_pooled",score.EXTERNAL], reporting_only=score.UNSEEN,
        table=core.stamp(table), inputs=[core.stamp(path) for path in inputs],
        weights={part:score.ensembles.fitted(part,calibration)[0] for part in bench.PARTITIONS},
        comparisons=assessments))
    return core.stamp(receipt)


def training_history(run):
    old = pd.read_csv(OLD / "source_data/encoder_decoder_training.tsv", sep="\t")
    records = []
    for part in bench.PARTITIONS:
        data = core.load_json(run / "models" / part / "encoder_decoder.json")
        variant = data["encoder_decoder"]
        for h in variant["inner_history"]:
            records.append(dict(partition=part, variant="encoder_decoder", stage="inner", epoch=h["epoch"],
                                validation_mean_TV_pp=100*h["validation_mean_TV"], train_cross_entropy=h["train_cross_entropy"],
                                train_reconstruction=h["train_reconstruction"], open_gate_fraction=h["open_gate_fraction"],
                                mean_open_probability=h["mean_open_probability"], inner_NNLS_mean_TV_pp=data["inner_validation_NNLS_mean_TV_pp"],
                                best_epoch=variant["best_epoch"]))
    pd.concat([pd.DataFrame(records),old[old.variant!="encoder_decoder"]],ignore_index=True).to_csv(
        run / "source_data/encoder_decoder_training.tsv",index=False,sep="\t")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--blends-only", action="store_true", help="Evaluate all nine published blends on the completed reference refit.")
    args = parser.parse_args()
    run = args.run.resolve()
    if args.blends_only:
        target = run/"candidate_decision.json"
        record = core.load_json(target)
        for item in record["replacements"].values():
            core.verify(item)
        record["blend_comparison"] = audit_blends(run,record)
        core.write_json(target,record)
        return
    verification = core.load_json(run / "verified_collections.json")
    completed={r["collection"] for r in verification["collections"]
               if r["status"]=="complete" and not r.get("unverified_partial_bytes")}
    if completed!=EXPECTED:
        current,pending=check_downloads()
        alternate=verification.get("equivalent_primary_sequencing_source")
        if (completed!=EXPECTED-{"malignant"} or not alternate or pending or
            current.get("equivalent_primary_sequencing_source",alternate)!=alternate):
            raise ValueError("A complete verified source is required for all six collections")
    receipt = core.load_json(run / "provenance/incremental_reference_preparation.json")
    for item in receipt["outputs"]:
        core.verify(item)
    config = core.load_json(OLD / "provenance/inputs.json")
    ref = core.load_references(run / "inputs/references.npz")
    original = core.load_references(config["references"]["path"])
    patient = core.load_patients(config["patients"]["path"])
    classes = core.class_list(ref)
    if classes != config["classes"] or not np.array_equal(original["features"], ref["features"]):
        raise ValueError("Clinical features or state labels changed")
    for key, ids in core.external_tests(original).items():
        new = core.external_tests(ref)[key]
        if not np.array_equal(original["id"][ids],ref["id"][new]):
            raise ValueError("External donor membership or ordering changed")
    config.update(references=core.stamp(run/"inputs/references.npz"), created_at=core.now())
    core.write_json(run/"provenance/inputs.json", config)
    bench.WORKERS = 6
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 8*1024**3 else "cpu"
    for part, fold in bench.PARTITIONS.items():
        print("Refitting", part, "on", device, flush=True)
        partition(run, ref, original, patient, classes, part, fold, device)
    training_history(run)
    record = results(run, ref)
    record["blend_comparison"] = audit_blends(run,record)
    core.write_json(run / "candidate_decision.json", record)
    print("Blood refit decision", record["adopted"], record["gates"], flush=True)


if __name__ == "__main__":
    main()
