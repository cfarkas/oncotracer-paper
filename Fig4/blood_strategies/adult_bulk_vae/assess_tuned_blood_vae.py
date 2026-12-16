"""Apply the locked bVAE to known mixtures and the blood cohort used in Figure 4."""
from collections import Counter
import json
import sys
from pathlib import Path

from tune_blood_vae import (ARCHIVE, DEST, FIG, METHOD, ORIGINAL, P, PARTS, SEED,
                            components, core, np, observation, pd, record_table, score,
                            store_array, torch, vae)
sys.path.insert(0, str(FIG / "scripts"))
import blood_donor_panel as donor

METHODS = (score.CONSENSUS, "bulk_vae", METHOD)
DECISION = DEST / "development_decision.json"


def locked_models():
    key = core.load_json(DEST / "model_lock.json")
    for item in [key["protocol"], key["training_code"], key["inner_scores"], *key["weights"].values(),
                 *key["split_receipts"].values()]:
        core.verify(item)
    models = {}
    for part in PARTS:
        panel, args, ed = components(part)
        head = vae.BulkVAE(*args)
        head.load_state_dict(torch.load(key["weights"][part]["path"], weights_only=True, map_location="cpu"))
        anchor = vae.BulkVAE(*args)
        receipt = core.load_json(ARCHIVE / "models" / part / "bulk_vae" / "fit.json")["weights"]
        core.verify(receipt)
        anchor.load_state_dict(torch.load(receipt["path"], weights_only=True, map_location="cpu"))
        models[part] = (panel, args, ed, head.eval(), anchor.eval())
    return models


def apply(models, data):
    panel, args, ed, head, anchor = models
    prep = vae.encode_data(data, args[0], ed, panel["supported"], "cpu", SEED + 3)
    tuned = vae.predict(head, prep, SEED + 2)[0]
    original = vae.predict(anchor, prep, SEED + 2)[0]
    return tuned, original, prep["ed"], prep["ok"]


def known(part, name, models):
    data = observation(part, name)
    y, classes, pred = score.old_set(part, name)
    np.testing.assert_array_equal(y, data["y"])
    np.testing.assert_array_equal(classes, models[0]["classes"])
    with np.load(score.blood_result(f"predictions/{part}__{name}__read.npz")) as z:
        for col in ["mask", "profiles"]:
            np.testing.assert_array_equal(data[col], z[col])
    tuned, anchor, ed, ok = apply(models, data)
    np.testing.assert_allclose(anchor, pred["bulk_vae"], atol=2e-6, rtol=2e-6)
    np.testing.assert_allclose(ed[ok], pred[score.DEFAULT][ok], atol=2e-5, rtol=1e-5)
    np.testing.assert_array_equal(ok, np.isfinite(pred[score.DEFAULT]).all(1))
    pred[METHOD] = tuned
    return y, classes, pred, data["mask"]


def persist_known(name, values, lock_hash):
    y, classes, pred, mask = values
    store_array(DEST / "predictions" / (name + ".npz"), y=y, classes=classes, mask=mask,
                model_lock_sha256=np.array(lock_hash), **{method:pred[method] for method in METHODS})


def assess_set(values, name, methods):
    y, classes, pred, _ = values
    rows = []
    for m in methods:
        metrics, _ = score.metrics(y, pred[m], classes)
        rows.append(dict(method=m, partition=name, **metrics))
    return rows


def usable(matrix):
    return bool(np.isfinite(matrix).all() and (matrix >= -1e-8).all() and
                np.allclose(matrix.sum(1), 1, atol=2e-5))


def patients(models):
    panel = models[0]
    original_names, classes, archived = score.clinical_predictions()
    np.testing.assert_array_equal(panel["classes"], classes)
    pred, anchor, ed, valid = apply(models, observation("final", "clinical"))
    np.testing.assert_allclose(anchor, archived["bulk_vae"], atol=2e-6, rtol=2e-6)
    archived_valid = {m:usable(v) for m,v in archived.items()}
    application = FIG.parent / "run_settings/ont_nov2026_pool/state/blood_application/applied.json"
    receipt = core.load_json(application)
    new_names = list(receipt["samples"])
    raw = []
    for name in new_names:
        item = next(x for x in receipt["measured_inputs"] if Path(x["path"]).parent.name == name)
        core.verify(item)
        with np.load(item["path"]) as data:
            raw.append({k:data[k] for k in ("sites","calls","methylated_calls")})
    added = {k:np.stack([r[k] for r in raw]) for k in raw[0]}
    measured = core.clinical_observations(added, panel["ix"])
    new_pred, new_anchor, new_ed, new_valid = apply(models, measured)
    names = list(original_names) + new_names
    if len(set(names)) != len(names):
        raise ValueError("A clinical sample was repeated")
    active = pd.read_csv(FIG / "read_attention/source_data/blood_clinical_consensus.tsv", sep="\t")
    if set(names) != set(active["sample"]) or not active.method.isin([score.CONSENSUS,score.DEFAULT]).all():
        raise ValueError("Clinical prediction scope or current method has changed")
    route = pd.read_csv(FIG / "read_attention/source_data/cohort_assignments.tsv", sep="\t")
    if set(names) != set(route.loc[route.atlas.eq("Blood17"), "sample"]):
        raise ValueError("Clinical coverage differs from the current Figure 4 blood cohort")
    def ordered(column):
        return active.pivot(index="sample", columns="cell_type", values=column).loc[names, classes].to_numpy()
    if not np.all(np.r_[valid,new_valid]):
        raise ValueError("Measured blood specimens lack coverage")
    np.testing.assert_allclose(np.vstack((ed, new_ed)), ordered("encoder_fraction"), atol=2e-5, rtol=1e-5)
    full = np.vstack((pred, new_pred))
    matrices = dict(zip(METHODS, [ordered("consensus_fraction"), np.vstack((anchor,new_anchor)), full]))
    rows = [dict(sample=s, cell_type=c, **{m:float(matrices[m][i,j]) for m in METHODS})
            for i,s in enumerate(names) for j,c in enumerate(classes)]
    record_table(DEST / "clinical_fractions.tsv", rows)
    return archived_valid, usable(full), len(names)


def select(models, lock_hash):
    prior = core.load_json(FIG / "read_attention/source_data/decision.json")
    if prior["blood"] != score.CONSENSUS or core.sha256(FIG / "read_attention/source_data/decision.json") != P["historical_artifacts_sha256"]["decision.json"]:
        raise ValueError("Published decision changed; evaluate the current incumbent explicitly")
    existing, clinical_ok, sample_count = patients(models["final"])
    outer = []
    scored = []
    for name in [*score.OUTER, score.EXTERNAL]:
        values = known(name if name in score.OUTER else "final", name,
                       models[name if name in score.OUTER else "final"])
        persist_known(name, values, lock_hash)
        scored.extend(assess_set(values, name, values[2]))
        if name in score.OUTER:
            outer.append(values)
    pooled = (np.concatenate([v[0] for v in outer]), outer[0][1],
              {m:np.concatenate([v[2][m] for v in outer]) for m in outer[0][2]},
              np.concatenate([v[3] for v in outer]))
    scored.extend(assess_set(pooled, "outer_pooled", pooled[2]))
    historical = score.selection(scored, existing)
    if historical["blood"] != prior["blood"] or historical["candidates"] != prior["candidates"]:
        raise ValueError("Could not reproduce the published adoption decision and safeguards")
    scores = pd.DataFrame(scored).set_index(["method","partition"])
    coverage = {p:bool(scores.loc[(METHOD,p),"assessable"] >= scores.loc[(score.CONSENSUS,p),"assessable"])
                for p in ("outer_pooled",score.EXTERNAL)}
    choice = score.selection(scored, {**existing, METHOD:clinical_ok})
    candidate = next(c for c in choice["candidates"] if c["method"] == METHOD)
    # Apply the additional explicit coverage check without changing its clinical gate.
    if candidate["eligible"] and not all(coverage.values()):
        choice = historical
    path = DEST / "development_scores.tsv"
    record_table(path, scored)
    core.write_json(DECISION, dict(selected=choice["blood"], incumbent=score.CONSENSUS,
               research_candidate=METHOD, eligible=bool(candidate["eligible"] and all(coverage.values())),
               gates=candidate["gates"], coverage_vs_EB50=coverage, blood_specimens=sample_count,
               original_decision_reproduced=True, prior_candidates=len(existing), phase="before reporting evaluation",
               selection_partitions=[*score.OUTER, "outer_pooled", score.EXTERNAL],
               reporting_only=score.UNSEEN, model_lock=core.stamp(DEST / "model_lock.json"),
               scores=core.stamp(path), clinical_fractions=core.stamp(DEST / "clinical_fractions.tsv"),
               evaluator=core.stamp(__file__), cohort_policy=core.stamp(FIG / "read_attention/cohort_policy.json"),
               selection_code=core.stamp(FIG / "read_attention/score.py")))
    print("Development decision recorded before the six-donor reporting evaluation", flush=True)


def reporting(models, lock_hash):
    path = DEST / "predictions" / (score.UNSEEN + ".npz")
    if path.is_file():
        data = vae.load(path)
        if str(data["model_lock_sha256"]) != lock_hash:
            raise ValueError("Reporting predictions belong to a different lock")
        values = data["y"], data["classes"], {m:data[m] for m in METHODS}, data["mask"]
    else:
        values = known("final", score.UNSEEN, models["final"])
        persist_known(score.UNSEEN, values, lock_hash)
    dev = pd.read_csv(DEST / "development_scores.tsv", sep="\t")
    rows = dev.loc[dev.method.isin(METHODS)].to_dict("records") + assess_set(values, score.UNSEEN, METHODS)
    record_table(DEST / "benchmark_scores.tsv", rows)
    y, _, pred, _ = values
    truth = y.astype(float) >= P["threshold"]
    exact = {m:(np.isfinite(pred[m]).all(1) & ((pred[m].astype(float) >= P["threshold"]) == truth).all(1))
             for m in METHODS}
    comparisons = []
    for m in METHODS[1:]:
        a, b = exact[score.CONSENSUS], exact[m]
        comparisons.append(dict(method=m, comparator=score.CONSENSUS, mixtures=len(y), both_correct=int((a&b).sum()),
                       EB50_only=int((a&~b).sum()), candidate_only=int((~a&b).sum()), neither=int((~a&~b).sum()),
                       EB50_exact=int(a.sum()), candidate_exact=int(b.sum())))
    record_table(DEST / "reporting_exact_sets.tsv", comparisons)


def sensitivity():
    data = pd.read_csv(DEST / "clinical_fractions.tsv", sep="\t")
    groups = pd.read_csv(donor.ALL_DONORS, sep="\t")[["sample","group"]].drop_duplicates()
    if groups["sample"].duplicated().any():
        raise ValueError("Clinical group changed for a donor")
    groups = dict(zip(groups["sample"],groups["group"]))
    original = pd.read_csv(donor.ALL_TESTS, sep="\t").set_index("cell_type")
    results = []
    for method in METHODS:
        native = data[["sample","cell_type",method]].rename(columns={method:"fraction"}).assign(domain="blood")
        _, tests = donor.compare(groups, native, list(original.index), "ALL")
        if method == score.CONSENSUS:
            np.testing.assert_allclose(tests.loc[original.index, original.columns], original, atol=5e-8, rtol=5e-8)
        results.extend(tests.rename_axis("cell_type").reset_index().assign(method=method).to_dict("records"))
    record_table(DEST / "all_vs_controls.tsv", results)
    return Counter(groups.values())


def main():
    import fcntl
    with (DEST / "model_lock.json").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        models = locked_models()
        lock_hash = core.sha256(DEST / "model_lock.json")
        if not DECISION.exists():
            select(models, lock_hash)
        decision = core.load_json(DECISION)
        for key in ("model_lock","scores","clinical_fractions","cohort_policy","selection_code","evaluator"):
            core.verify(decision[key])
        reporting(models, lock_hash)
        groups = sensitivity()
        print("Selected:", decision["selected"], "; clinical contrast:", dict(groups), flush=True)


if __name__ == "__main__":
    main()
