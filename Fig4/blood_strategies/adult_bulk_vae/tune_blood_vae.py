"""Nested loss tuning for the blood bVAE. Run with the Fig4 environment Python."""
import argparse
import itertools
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
import torch

import model as vae
from observations import HERE, FIG, OUT as ARCHIVE, ORIGINAL, SEED, core, store_array

sys.path.insert(0, str(FIG / "read_attention"))
import score

DEST = HERE / "tuning_20261208"
PROTOCOL = DEST / "protocol.json"
P = json.loads(PROTOCOL.read_text())
PARTS = (*score.OUTER, "final")
GRID = tuple(itertools.product(P["tv_weights"], P["detection_weights"]))
METHOD = "tuned_bulk_vae"
ANCHOR = (1, 0)
torch.set_num_threads(1)


def record_table(path, rows):
    frame = pd.DataFrame(rows)
    temp = path.with_suffix(".partial")
    frame.to_csv(temp, index=False, sep="\t", float_format="%.12g")
    temp.replace(path)


def observation(part, name):
    directory = ARCHIVE / "observations" / part
    receipt = json.loads((directory / "verified.json").read_text())
    item = next(x for x in receipt["files"] if Path(x["path"]).name == name + ".npz")
    core.verify(item)
    return vae.load(directory / (name + ".npz"))


def components(part):
    panel = observation(part, "panel")
    matrix, shift, ery = vae.decoder(panel, {}, False)
    folder = ARCHIVE / "models" / part / "bulk_vae"
    fit = json.loads((folder / "fit.json").read_text())
    core.verify(fit["original_encoder"])
    core.verify(fit["training_script"])
    ed = vae.neural.EncoderDecoder(len(panel["ix"]), list(panel["classes"]))
    ed.load_state_dict(torch.load(fit["original_encoder"]["path"], weights_only=True, map_location="cpu"))
    return panel, (matrix, shift, panel["supported"], ery), ed.eval()


def prepare_fit(part, tmp):
    directory = ARCHIVE / "observations" / part
    receipt = json.loads((directory / "verified.json").read_text())
    train_groups, inner_groups = [set(receipt["fitting"][x]["groups"]) for x in ("training", "calibration")]
    if train_groups & inner_groups or (train_groups | inner_groups) & set(receipt["protected_groups"]):
        raise ValueError("A protected group overlaps the fit in " + part)
    panel, args, ed = components(part)
    for name, offset in [("training", 0), ("calibration", 1)]:
        prep = vae.encode_data(observation(part, name), args[0], ed, panel["supported"], "cpu", SEED + offset)
        store_array(Path(tmp) / part / (name + ".npz"), **prep)
    print(part, "training and inner calibration prepared", flush=True)


def fit_head(prep, args, tv_weight, detection_weight):
    torch.manual_seed(SEED)
    head = vae.BulkVAE(*args)
    opt = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.007)
    data = vae.tensors(prep)
    valid = prep["ok"] & (prep["y"][:, ~args[2]].sum(1) < 1e-6)
    eligible = torch.from_numpy(np.flatnonzero(valid))
    if len(eligible) <= 100:
        raise ValueError("Insufficient fitting mixtures")
    for epoch in range(32):
        head.train()
        perm = eligible[torch.randperm(len(eligible))]
        for rows in perm.split(128):
            batch = {key: value[rows] for key, value in data.items()}
            loss = head.loss(batch)
            loc = head.posterior(batch["inputs"])[0]
            frac = head.fractions(loc)
            truth = batch["y"]
            if tv_weight != 1:
                loss = loss + (tv_weight - 1) * (frac - truth).abs().sum(1).mean() / 2
            if detection_weight:
                known = truth >= P["threshold"]
                positives = known.sum(0)
                tested = head.support & (positives > 0)
                if tested.any():
                    soft = torch.sigmoid((frac - P["threshold"]) / P["soft_threshold_width"])
                    soft_f1 = 2 * (soft * known).sum(0) / (soft.sum(0) + positives).clamp_min(1e-8)
                    loss = loss + detection_weight * (1 - soft_f1[tested].mean())
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite objective at epoch {epoch + 1}")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 3)
            opt.step()
    return head.eval()


def run_config(part, pair, tmp):
    t, d = pair
    directory = Path(tmp) / part
    panel, args, _ = components(part)
    if pair == ANCHOR:
        fit = json.loads((ARCHIVE / "models" / part / "bulk_vae" / "fit.json").read_text())
        core.verify(fit["weights"])
        head = vae.BulkVAE(*args)
        head.load_state_dict(torch.load(fit["weights"]["path"], weights_only=True, map_location="cpu"))
        path = Path(fit["weights"]["path"])
    else:
        head = fit_head(vae.load(directory / "training.npz"), args, t, d)
        path = directory / f"tv{t}_d{d}.pt"
        torch.save(head.state_dict(), path)
    cal = vae.load(directory / "calibration.npz")
    pred = vae.predict(head, cal, SEED + 2)[0]
    metrics, _ = score.metrics(cal["y"], pred, panel["classes"])
    print(f"{part} inner TV weight {t} detection weight {d} finished", flush=True)
    return dict(partition=part, tv_weight=t, detection_weight=d, **metrics), path


def train_and_lock(workers):
    import shutil
    lock_path = DEST / "model_lock.json"
    if lock_path.exists():
        lock = json.loads(lock_path.read_text())
        for item in [lock["protocol"], lock["training_code"], lock["inner_scores"], *lock["weights"].values()]:
            core.verify(item)
        print("Existing locked fits verified", flush=True)
        return
    protocol_hash = core.sha256(PROTOCOL)
    code_hash = core.sha256(__file__)
    (DEST / "models").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fig4-bvae-tuning-") as tmp:
        with ProcessPoolExecutor(max_workers=min(workers, len(PARTS))) as executor:
            tasks = [executor.submit(prepare_fit, part, tmp) for part in PARTS]
            for task in as_completed(tasks):
                task.result()
        with ProcessPoolExecutor(max_workers=workers) as executor:
            tasks = [executor.submit(run_config, part, pair, tmp) for pair in GRID for part in PARTS]
            evaluations = [task.result() for task in as_completed(tasks)]
        scored = sorted(evaluations, key=lambda x:(x[0]["partition"], x[0]["tv_weight"], x[0]["detection_weight"]))
        winners, weights, rows = {}, {}, []
        for part in PARTS:
            part_rows = [(r, path) for r, path in scored if r["partition"] == part]
            peak = max(r["macro_f1"] for r, _ in part_rows)
            acceptable = [(r, path) for r, path in part_rows if r["macro_f1"] >= peak - P["inner_f1_tolerance"]]
            best, source = min(acceptable, key=lambda x:(x[0]["mean_TV_pp"], -x[0]["macro_f1"],
                                                          x[0]["tv_weight"], x[0]["detection_weight"]))
            dest = DEST / "models" / (part + ".pt")
            shutil.copyfile(source, dest.with_suffix(".partial"))
            dest.with_suffix(".partial").replace(dest)
            weights[part] = core.stamp(dest)
            winners[part] = {k: best[k] for k in ("tv_weight", "detection_weight", "macro_f1", "mean_TV_pp")}
            rows.extend(dict(**r, selected=(r is best)) for r, _ in part_rows)
        record_table(DEST / "inner_scores.tsv", rows)
    if protocol_hash != core.sha256(PROTOCOL) or code_hash != core.sha256(__file__):
        raise ValueError("Training code or protocol changed since training began")
    core.write_json(lock_path, dict(protocol=core.stamp(PROTOCOL), training_code=core.stamp(__file__),
        inner_scores=core.stamp(DEST / "inner_scores.tsv"), weights=weights, selected=winners,
        split_receipts={part:core.stamp(ARCHIVE / "observations" / part / "verified.json") for part in PARTS},
        versions=dict(torch=str(torch.__version__), numpy=np.__version__)))
    print("Locked four models from inner calibration only", flush=True)


if __name__ == "__main__":
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    with (DEST / "protocol.json").open("r") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        train_and_lock(args.workers)
