#!/usr/bin/env python3
"""Train fresh MEnet models and assess them without changing accepted Figure 4 inputs."""
import argparse, copy, importlib.util, json, math, os, re, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import torch.nn.functional as F
from expanded_common import *

ARCHITECTURE = PAPER / "Supp3/raw_data/MEnet/source/MEnet/models.py"
spec = importlib.util.spec_from_file_location("expanded_published_menet", ARCHITECTURE)
published = importlib.util.module_from_spec(spec)
spec.loader.exec_module(published)

def mixture_weights(rng, count, available, n_classes):
    weights = np.zeros((count, n_classes), np.float32)
    for i in range(count):
        n = 1 if i % 4 == 0 else len(available) if i % 4 == 3 else int(rng.integers(1, min(6, len(available)) + 1))
        chosen = rng.choice(available, n, replace=False)
        weights[i, chosen] = rng.dirichlet(np.full(n, .7))
    return weights

def split_groups(reference, labels, fold):
    usable = labels != ""
    train = np.flatnonzero(usable & ((reference["fold"] != fold) if fold >= 0 else True))
    test = np.flatnonzero(usable & (reference["fold"] == fold)) if fold >= 0 else np.array([], int)
    if set(reference["group"][train]) & set(reference["group"][test]):
        raise ValueError("Training/test donor or study-group leakage")
    return train, test

def select_features(reference, labels, classes, train, maximum=10000):
    beta = reference["beta"]
    columns = []
    supported = []
    for label in classes:
        ids = train[labels[train] == label]
        supported.append(len(ids) > 0)
        if not len(ids):
            columns.append(np.full(beta.shape[1], np.nan))
            continue
        # Equal weight per study, then per donor/profile within study.
        means = []
        for study in sorted(set(reference["study"][ids])):
            x = beta[ids[reference["study"][ids] == study]]
            den = np.isfinite(x).sum(axis=0)
            means.append(np.divide(np.nansum(x, axis=0), den,
                                   out=np.full(beta.shape[1], np.nan), where=den > 0))
        means = np.array(means)
        den = np.isfinite(means).sum(axis=0)
        columns.append(np.divide(np.nansum(means, axis=0), den,
                                 out=np.full(beta.shape[1], np.nan), where=den > 0))
    A = np.array(columns).T.astype(np.float32)
    supported = np.array(supported)
    valid = np.isfinite(A[:, supported]).all(axis=1)
    rank = np.zeros(beta.shape[1], np.float32)
    selected = set()
    indices = np.flatnonzero(supported)
    for offset, i in enumerate(indices):
        for j in indices[offset+1:]:
            difference = np.abs(A[:, i] - A[:, j])
            eligible = np.flatnonzero(valid & (difference >= .15))
            chosen = eligible[np.argsort(-difference[eligible], kind="stable")[:128]]
            selected.update(chosen.tolist())
            rank[chosen] = np.maximum(rank[chosen], difference[chosen])
    ix = np.array(sorted(selected), int)
    if len(ix) > maximum:
        ix = np.sort(ix[np.argsort(-rank[ix], kind="stable")[:maximum]])
    if len(ix) < 100:
        raise ValueError(f"Only {len(ix)} complete training-only markers")
    A = A[ix]
    imputation = A[:, supported].mean(axis=1)
    A[:, ~supported] = imputation[:, None]
    return ix, A, imputation, supported

class Simulator:
    def __init__(self, reference, patients, labels, classes, groups, ix, A, imputation, seed, training):
        self.rng = np.random.default_rng(seed)
        self.classes = classes
        self.ix = ix
        self.groups = groups
        self.B = reference["beta"][:, ix].copy()
        self.n = patients["sites"][:, ix].astype(np.int32)
        self.imputation = imputation
        self.training = training
        self.available = np.array([i for i, c in enumerate(classes) if np.any(labels[groups] == c)], int)
        self.pools = {}
        for i in self.available:
            ids = groups[labels[groups] == classes[i]]
            self.pools[i] = [ids[reference["study"][ids] == s] for s in sorted(set(reference["study"][ids]))]
            if training:
                self.B[ids] = np.where(np.isfinite(self.B[ids]), self.B[ids], A[:, i])
        if not len(self.available):
            raise ValueError("No labeled reference profiles in split")
    def draw(self, count, patient=None):
        rng = self.rng
        weights = mixture_weights(rng, count, self.available, len(self.classes))
        beta = np.zeros((count, len(self.ix)), np.float32)
        valid = np.ones_like(beta, bool)
        for i in self.available:
            pools = self.pools[i]
            choices = rng.integers(0, len(pools), count)
            ids = np.array([rng.choice(pools[k]) for k in choices])
            x = self.B[ids]
            valid &= np.isfinite(x) | (weights[:, i, None] == 0)
            beta += weights[:, i, None] * np.nan_to_num(x, nan=0)
        pi = rng.integers(0, len(self.n), count) if patient is None else np.full(count, patient)
        n = self.n[pi].copy()
        n[~valid] = 0
        if self.training:
            n = rng.binomial(n, rng.uniform(.65, 1., count)[:, None])
            beta = np.clip(beta + rng.normal(0, .01, beta.shape), 0, 1)
        m = rng.binomial(n, np.clip(beta, 0, 1))
        x = np.divide(m, n, out=np.broadcast_to(self.imputation, beta.shape).copy(), where=n > 0).astype(np.float32)
        return x, weights, n

class GPUSimulator:
    """Same training mixture design, with large mask/binomial arrays sampled on CUDA."""
    def __init__(self, simulator, device, seed):
        self.sim = simulator
        self.device = device
        self.B = torch.as_tensor(simulator.B, device=device)
        self.n = torch.as_tensor(simulator.n, dtype=torch.float32, device=device)
        self.imputation = torch.as_tensor(simulator.imputation, device=device)
        self.generator = torch.Generator(device=device).manual_seed(seed)
    def draw(self, count):
        sim = self.sim
        w = mixture_weights(sim.rng, count, sim.available, len(sim.classes))
        weights = torch.as_tensor(w, device=self.device)
        beta = torch.zeros((count, len(sim.ix)), device=self.device)
        for i in sim.available:
            pools = sim.pools[i]
            choices = sim.rng.integers(0, len(pools), count)
            ids = np.array([sim.rng.choice(pools[k]) for k in choices])
            beta += weights[:, i, None] * self.B[torch.as_tensor(ids, device=self.device)]
        pi = torch.as_tensor(sim.rng.integers(0, len(self.n), count), device=self.device)
        n = self.n[pi]
        retain = .65 + .35 * torch.rand((count,1), device=self.device, generator=self.generator)
        n = torch.binomial(n, retain.expand_as(n), generator=self.generator)
        beta = (beta + .01 * torch.randn(beta.shape, device=self.device, generator=self.generator)).clamp(0,1)
        m = torch.binomial(n, beta, generator=self.generator)
        x = torch.where(n>0, m/n.clamp_min(1), self.imputation)
        return x, weights, n

def predict(model, x, device):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([
            torch.softmax(model(torch.as_tensor(x[i:i+128], device=device)), dim=1).cpu().numpy()
            for i in range(0, len(x), 128)
        ])

def new_model(features, classes, device):
    return published.MEnet(features, 128, .1, 3, "tanh", classes).to(device)

def train_one(reference, patients, task, fold, seed, cfg, run):
    labels = reference[task]
    classes = sorted(set(labels) - {""})
    train, test = split_groups(reference, labels, fold)
    ix, A, imputation, supported = select_features(reference, labels, classes, train, cfg["max_features"])
    out = run / "models" / f"{task}_fold{fold}_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    identity = dict(reference=sha(BASE / "inputs/references.npz"), patients=sha(BASE / "inputs/patients.npz"),
                    script=sha(__file__), architecture=sha(ARCHITECTURE), config=cfg,
                    task=task, fold=fold, seed=seed, features=ix.tolist())
    receipt = out / "training.json"
    model = new_model(len(ix), len(classes), cfg["device"])
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if old["inputs"] != identity:
            raise ValueError("Completed model inputs changed; choose a new --run-name")
        assert sha(out / "weights.pt") == old["weights"]["sha256"]
        model.load_state_dict(torch.load(out / "weights.pt", weights_only=True, map_location=cfg["device"]))
        return dict(model=model, ix=ix, A=A, imputation=imputation, supported=supported,
                    classes=classes, train=train, test=test, receipt=old)
    torch.manual_seed(seed)
    if cfg["device"].startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    # Initialize after fixing the seed.
    model = new_model(len(ix), len(classes), cfg["device"])
    sim = Simulator(reference, patients, labels, classes, train, ix, A, imputation, seed, True)
    validation = Simulator(reference, patients, labels, classes, train, ix, A, imputation, seed + 100000, True)
    vx, vy, vn = validation.draw(384)
    good = ((vn > 0).sum(axis=1) >= 50) & (vn.sum(axis=1) >= 100)
    if not good.any():
        raise ValueError("No adequate-coverage training validation mixtures")
    vx, vy = vx[good], vy[good]
    gpu_sim = GPUSimulator(sim, cfg["device"], seed+200000) if cfg["device"].startswith("cuda") else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    best, best_state, best_step, stale = np.inf, None, 0, 0
    history = []
    started = time.monotonic()
    for step in range(1, cfg["max_steps"] + 1):
        if gpu_sim is not None:
            x, y, n = gpu_sim.draw(cfg["batch_size"])
        else:
            drawn = sim.draw(cfg["batch_size"])
            x, y, n = [torch.as_tensor(a, device=cfg["device"]) for a in drawn]
        good = ((n > 0).sum(dim=1) >= 50) & (n.sum(dim=1) >= 100)
        if int(good.sum()) < 2:
            continue
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(x[good])
        target = y[good]
        loss = -(target * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        if step % cfg["validation_every"] == 0 or step == cfg["max_steps"]:
            p = predict(model, vx, cfg["device"])
            score = float(-(vy * np.log(np.clip(p, 1e-8, 1))).sum(axis=1).mean())
            tv = float(np.median(np.abs(p - vy).sum(axis=1) / 2))
            history.append(dict(step=step, training_loss=float(loss.detach().cpu()),
                validation_cross_entropy=score, validation_median_TV=tv,
                elapsed_seconds=time.monotonic() - started))
            if score < best - 1e-4:
                best, best_step, stale = score, step, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            write_tsv(out / "learning_curve.tsv", history)
            update_status("training", run=str(run), task=task, fold=fold, seed=seed,
                          step=step, maximum_steps=cfg["max_steps"], validation_median_TV=tv,
                          validation_is_training_reference_simulation=True)
            print(task, "fold", fold, "step", step, "training-simulation TV", round(tv, 4), flush=True)
            if step >= 1000 and stale >= 8:
                break
    if best_state is None:
        raise ValueError("Training performed no valid updates")
    model.load_state_dict(best_state)
    torch.save(best_state, out / "weights.pt")
    np.savez_compressed(out / "features.npz", indices=ix, A=A, imputation=imputation, supported=supported,
                        classes=np.array(classes))
    meta = dict(status="complete", completed_at=now(), inputs=identity, weights=stamp(out / "weights.pt"),
        seconds=time.monotonic() - started, best_step=best_step, executed_steps=step,
        training_groups=sorted(set(reference["group"][train])),
        heldout_groups=sorted(set(reference["group"][test])), features=len(ix),
        classes=classes, supported_training_classes=[c for c, ok in zip(classes, supported) if ok],
        early_stopping="Independent simulated mixtures of training references; outer test data not used",
        pretrained_weights_used=False, device=cfg["device"])
    write_json(receipt, meta)
    return dict(model=model, ix=ix, A=A, imputation=imputation, supported=supported,
                classes=classes, train=train, test=test, receipt=meta)

def matched_nnls(A, x, n, supported):
    good = n > 0
    weights = np.sqrt(np.minimum(n[good], 20))
    coef = nnls(A[good][:, supported] * weights[:, None], x[good] * weights, maxiter=10000)[0]
    if not np.isfinite(coef).all() or coef.sum() <= 0:
        raise ValueError("NNLS returned no finite composition")
    out = np.zeros(A.shape[1])
    out[supported] = coef / coef.sum()
    return out

def evaluate_fold(reference, patients, task, fold, model, cfg):
    labels, classes = reference[task], model["classes"]
    sim = Simulator(reference, patients, labels, classes, model["test"], model["ix"], model["A"],
                    model["imputation"], cfg["seed"] + 900000 + fold, False)
    rows, truth_rows = [], []
    for pi, sid in enumerate(patients["samples"]):
        x, truth, n = sim.draw(cfg["mixtures_per_sample"], pi)
        predictions = predict(model["model"], x, cfg["device"])
        for i in range(len(x)):
            supported_truth = not np.any((truth[i] > 0) & ~model["supported"])
            enough = (n[i] > 0).sum() >= 50 and n[i].sum() >= 100
            reason = "" if supported_truth and enough else "heldout_class_missing_in_training" if not supported_truth else "insufficient_joint_reference_and_sample_coverage"
            baseline = np.full(len(classes), np.nan)
            if not reason:
                try:
                    baseline = matched_nnls(model["A"], x[i], n[i], model["supported"])
                except Exception as error:
                    reason = "nnls_failure:" + str(error)
            # Both methods receive the same attempts, adequacy rule and worst-case penalty.
            for method, pred in (("expanded_MEnet", predictions[i]), ("matched_NNLS", baseline)):
                tv = float(np.abs(pred - truth[i]).sum() / 2) if not reason else 1.
                rows.append(dict(task=task, fold=fold, coverage_sample=str(sid), replicate=i,
                    method=method, evaluable=not bool(reason), reason=reason, total_variation=tv,
                    observed_regions=int((n[i] > 0).sum()), simulated_CpGs=int(n[i].sum())))
            for k, label in enumerate(classes):
                truth_rows.append(dict(task=task, fold=fold, coverage_sample=str(sid), replicate=i,
                    cell_type=label, true_fraction=float(truth[i, k]), predicted_fraction=float(predictions[i, k]),
                    evaluable=not bool(reason), error=abs(float(predictions[i,k] - truth[i,k])) if not reason else 1.))
    return rows, truth_rows

def assessment(rows, per_class):
    summaries = []
    for fold in [-1, 0, 1, 2]:
        for method in ("expanded_MEnet", "matched_NNLS"):
            rr = [r for r in rows if r["method"] == method and (fold == -1 or r["fold"] == fold)]
            error = np.array([r["total_variation"] for r in rr])
            summaries.append(dict(fold=fold, method=method, attempted=len(rr),
                evaluable=sum(r["evaluable"] for r in rr), median_TV=float(np.median(error)),
                mean_TV=float(error.mean()), p90_TV=float(np.quantile(error, .9))))
    key = {(r["fold"], r["method"]): r for r in summaries}
    candidate, baseline = key[-1, "expanded_MEnet"], key[-1, "matched_NNLS"]
    improvement = (baseline["median_TV"] - candidate["median_TV"]) / max(baseline["median_TV"], 1e-8)
    gates = dict(median_TV_at_most_15pp=candidate["median_TV"] <= .15,
        p90_TV_at_most_30pp=candidate["p90_TV"] <= .30,
        relative_median_improvement_at_least_10percent=improvement >= .10,
        improves_mean_TV_each_fold=all(key[f,"expanded_MEnet"]["mean_TV"] < key[f,"matched_NNLS"]["mean_TV"] for f in (0,1,2)),
        all_attempts_evaluable=candidate["evaluable"] == candidate["attempted"])
    classes = []
    for label in sorted({r["cell_type"] for r in per_class}):
        positive = [r for r in per_class if r["cell_type"] == label and r["true_fraction"] > 0]
        negative = [r for r in per_class if r["cell_type"] == label and r["true_fraction"] == 0 and r["evaluable"]]
        valid = [r for r in positive if r["evaluable"]]
        mae = float(np.mean([r["error"] for r in valid])) if valid else None
        fp = float(np.mean([r["predicted_fraction"] > .05 for r in negative])) if negative else None
        folds = sorted({r["fold"] for r in valid})
        classes.append(dict(cell_type=label, positive_attempts=len(positive), evaluable_positive=len(valid),
            validation_folds=";".join(map(str,folds)),
            mean_positive_absolute_error=mae, false_positive_rate=fp,
            supported=bool(len(valid)>=30 and len(folds)>=2 and mae is not None and mae<=.10 and fp is not None and fp<=.10),
            scope="conditional on evaluable mixtures with all components represented in training"))
    shared = []
    for method in ("expanded_MEnet", "matched_NNLS"):
        rr=[r for r in rows if r["method"]==method and r["reason"]!="heldout_class_missing_in_training"]
        error=np.array([r["total_variation"] for r in rr])
        shared.append(dict(method=method,attempted=len(rr),
            structurally_unrepresented_attempts=sum(r["method"]==method and r["reason"]=="heldout_class_missing_in_training" for r in rows),
            evaluable=sum(r["evaluable"] for r in rr), median_TV=float(np.median(error)) if len(error) else None,
            mean_TV=float(error.mean()) if len(error) else None,
            scope="Secondary prespecified shared-class comparison; coverage failures retained; full primary assessment unchanged"))
    return dict(gates=gates, passes_global_synthetic_gates=all(gates.values()), summary=summaries,
                shared_class_summary=shared, class_assessment=classes,
                relative_median_TV_improvement=improvement)

def project(patients, task, models, report, run, cfg):
    predictions = []
    for model in models:
        ix = model["ix"]
        x = np.where(np.isfinite(patients["X"][:, ix]), patients["X"][:, ix],
                     model["imputation"]).astype(np.float32)
        predictions.append(predict(model["model"], x, cfg["device"]))
    p = np.stack(predictions)
    rows = []
    quality = {r["cell_type"]: r for r in report["class_assessment"]}
    ix = models[0]["ix"]
    for i, sid in enumerate(patients["samples"]):
        observed_regions=int(np.isfinite(patients["X"][i,ix]).sum())
        observed_CpGs=int(patients["sites"][i,ix].sum())
        adequate=observed_regions>=50 and observed_CpGs>=100
        for j, label in enumerate(models[0]["classes"]):
            rows.append(dict(sample=str(sid), task=task, cell_type=label,
                percent=100*float(p[:,i,j].mean()) if adequate else None,
                raw_model_percent=100*float(p[:,i,j].mean()),
                seed_min_percent=100*float(p[:,i,j].min()) if adequate else None,
                seed_max_percent=100*float(p[:,i,j].max()) if adequate else None, selected_regions=len(ix),
                observed_regions=observed_regions, observed_CpGs=observed_CpGs,
                class_supported=quality[label]["supported"],
                global_gates_passed=report["passes_global_synthetic_gates"],
                estimate_status="exploratory_candidate" if adequate else "insufficient_observed_evidence",
                denominator="modeled normal blood/marrow reference states; not whole-sample cell count or blast purity"))
    write_tsv(run / "source_data" / f"{task}_patient_percentages.tsv", rows)
    np.savez_compressed(run / "source_data" / f"{task}_patient_predictions.npz",
                        fractions=p, samples=patients["samples"], classes=np.array(models[0]["classes"]))
    return rows

def real_mixtures(model, run, cfg):
    z = np.load(BASE / "inputs/laboratory_mixtures.npz")
    metadata = read_tsv(BASE / "inputs/laboratory_mixtures.tsv")
    ix, classes = model["ix"], model["classes"]
    x = np.where(np.isfinite(z["beta"][:,ix]), z["beta"][:,ix], model["imputation"]).astype(np.float32)
    predictions = predict(model["model"], x, cfg["device"])
    rows = []
    for i, record in enumerate(metadata):
        target = json.loads(record["truth"])
        truth = np.array([target.get(c,0) for c in classes])
        if abs(truth.sum()-1)>.005:
            raise ValueError("Mixture taxonomy is incomplete")
        baseline = matched_nnls(model["A"], x[i], z["observations"][i,ix], model["supported"])
        for method, values in (("expanded_MEnet",predictions[i]),("matched_NNLS",baseline)):
            rows.append(dict(sample=record["id"], method=method, total_variation=float(abs(values-truth).sum()/2),
                observed_regions=int(np.isfinite(z["beta"][i,ix]).sum()),
                interpretation="laboratory mixtures, array platform; shared donors with reference possible; not independent ONT validation"))
    write_tsv(run / "source_data/laboratory_mixture_assessment.tsv", rows)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--mixtures-per-sample", type=int, default=48)
    parser.add_argument("--run-name", default="menet_v1")
    parser.add_argument("--task", choices=["broad","fine","both"], default="both")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_name):
        parser.error("--run-name must be a single directory name")
    if args.max_steps < 200 or args.batch_size < 2 or args.threads < 1:
        parser.error("Need at least 200 steps, batch size >=2 and threads >=1")
    run = BASE / "runs" / args.run_name
    for directory in ("models","source_data","provenance","logs"):
        (run/directory).mkdir(parents=True, exist_ok=True)
    prep = json.loads((BASE / "provenance/preparation.json").read_text())
    for item in prep["outputs"]:
        assert sha(item["path"]) == item["sha256"], "Changed prepared input"
    reference = dict(np.load(BASE / "inputs/references.npz"))
    patients = dict(np.load(BASE / "inputs/patients.npz"))
    cfg = dict(seed=20261121, device=args.device, max_steps=args.max_steps, batch_size=args.batch_size,
               threads=args.threads, mixtures_per_sample=args.mixtures_per_sample, max_features=10000,
               validation_every=200, missing_input="training-reference mean; no synthetic site recovery",
               single_CpG_simulation="binomial approximation at region level; within-molecule correlations not simulated")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; use --device cpu explicitly")
        torch.cuda.set_per_process_memory_fraction(.33, torch.device(args.device))
    run_identity = dict(configuration=cfg, preparation=stamp(BASE/"provenance/preparation.json"),
        architecture=stamp(ARCHITECTURE), training_script=stamp(__file__),
        torch_version=torch.__version__, cuda_version=torch.version.cuda,
        GPU=torch.cuda.get_device_name(0) if args.device.startswith("cuda") else None)
    manifest_path = run/"inputs.json"
    if manifest_path.exists():
        existing=json.loads(manifest_path.read_text())
        if any(existing.get(key)!=value for key,value in run_identity.items()):
            raise ValueError("Run identity changed; choose a new --run-name")
    else:
        write_json(manifest_path,dict(**run_identity,started_at=now()))
    all_percentages, reports = [], {}
    for task in ("broad","fine") if args.task=="both" else (args.task,):
        rows, class_rows = [], []
        for fold in range(3):
            model = train_one(reference, patients, task, fold, cfg["seed"]+fold, cfg, run)
            update_status("heldout_evaluation", task=task, fold=fold, run=str(run))
            r, cr = evaluate_fold(reference, patients, task, fold, model, cfg)
            rows.extend(r);class_rows.extend(cr)
            del model
            if args.device.startswith("cuda"):torch.cuda.empty_cache()
        report = assessment(rows, class_rows)
        reports[task] = report
        write_tsv(run/"source_data"/f"{task}_heldout_mixtures.tsv", rows)
        write_tsv(run/"source_data"/f"{task}_heldout_cell_errors.tsv", class_rows)
        write_tsv(run/"source_data"/f"{task}_assessment.tsv", report["summary"])
        write_tsv(run/"source_data"/f"{task}_shared_class_assessment.tsv", report["shared_class_summary"])
        write_tsv(run/"source_data"/f"{task}_class_assessment.tsv", report["class_assessment"])
        write_json(run/"source_data"/f"{task}_assessment.json", report)
        models = [train_one(reference,patients,task,-1,cfg["seed"]+100+i,cfg,run) for i in range(3)]
        all_percentages.extend(project(patients,task,models,report,run,cfg))
        if task=="broad":real_mixtures(models[0],run,cfg)
        del models
        if args.device.startswith("cuda"):torch.cuda.empty_cache()
    # Explicitly preserve the accepted publication until the candidate comparison is reviewed.
    write_tsv(run/"source_data/candidate_patient_percentages.tsv",all_percentages)
    decision = dict(completed_at=now(), status="completed", task_acceptance={t:r["passes_global_synthetic_gates"] for t,r in reports.items()},
        figure4_changed=False, ready_for_publication_review=all(r["passes_global_synthetic_gates"] for r in reports.values()),
        accepted_source_retained=True, independent_clinical_validation=False,
        reason="Candidate evaluated against matched NNLS; promotion additionally requires review against the current accepted projections.")
    write_json(run/"publication_decision.json",decision)
    write_json(run/"provenance/training.json",dict(completed_at=now(),status="complete",
        script=stamp(__file__), source_preparation=stamp(BASE/"provenance/preparation.json"),
        models=[stamp(p) for p in sorted((run/"models").glob("*/training.json"))],
        source_data=[stamp(p) for p in sorted((run/"source_data").iterdir()) if p.is_file()]))
    update_status("training_and_assessment_complete", run=str(run), **decision)
    print(json.dumps(decision,indent=2),flush=True)

if __name__=="__main__":
    main()
