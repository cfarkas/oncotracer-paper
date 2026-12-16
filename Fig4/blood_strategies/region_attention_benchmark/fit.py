"""Train the three fixed seeds in each donor-disjoint partition and lock their weights."""
import argparse
import fcntl
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
STRATEGIES = HERE.parent
FIG = STRATEGIES.parent
sys.path.insert(0, str(STRATEGIES / "scripts"))
import core
from region_transformer import BloodRegionTransformer
import region_transformer
ARCHIVE = STRATEGIES / "adult_bulk_vae/run_20261201/observations"
PROTOCOL = HERE / "protocol.json"
P = json.loads(PROTOCOL.read_text())
PARTS = ("outer_fold1", "outer_fold2", "outer_fold3", "final")
KEYS = ("meth", "calls", "sites")


def observed(part, name):
    directory = ARCHIVE / part
    receipt = core.load_json(directory / "verified.json")
    item = next(i for i in receipt["files"] if Path(i["path"]).name == name + ".npz")
    core.verify(item)
    with np.load(directory / (name + ".npz"), allow_pickle=False) as z:
        return {key:z[key] for key in z.files}


def verify_groups(part, data):
    receipt = core.load_json(ARCHIVE / part / "verified.json")
    train, cal = [set(receipt["fitting"][k]["groups"]) for k in ("training", "calibration")]
    with np.load(core.REFERENCES) as z:
        actual_ids = np.unique(data["profiles"])
        actual = set(z["group"][actual_ids[actual_ids >= 0]])
    if not actual.issubset(train) or train & cal or (train | cal) & set(receipt["protected_groups"]):
        raise ValueError("Donor or study crossed a fitting boundary in " + part)
    return len(train), len(actual)


def build(panel):
    return BloodRegionTransformer(panel["A"], panel["supported"], P["width"], P["heads"])


def packed(counts, limit, generator):
    m,c,s = counts
    visible = (c > 0) & (s > 0)
    keys = torch.rand(c.shape, device=c.device, generator=generator).masked_fill(~visible,-1)
    region = keys.topk(min(limit,c.shape[1]), dim=1, sorted=False).indices
    return tuple(v.gather(1, region) for v in counts), region


def fit_one(part, seed, device, panel, train, indices, signature):
    out = HERE / "models" / part
    out.mkdir(parents=True, exist_ok=True)
    recipe = out / f"seed_{seed}.json"
    if recipe.is_file():
        existing = core.load_json(recipe)
        if existing["signature"] != signature: raise ValueError("Cached fit belongs to a different protocol")
        core.verify(existing["weights"])
        return
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed)
    model = build(panel).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=P["lr"], weight_decay=P["decay"])
    history = []
    m,c,s,y = train
    for epoch in range(1, P["epochs"]+1):
        order = indices[torch.randperm(len(indices), device=device, generator=rng)]
        total = torch.zeros((), device=device)
        for rows in order.split(P["batch"]):
            counts, region = packed(tuple(x.index_select(0,rows) for x in (m,c,s)), P["training_region_limit"], rng)
            hidden = torch.rand(counts[0].shape, generator=rng,device=device) < P["random_hidden"]
            pred = model(*counts, visible=~hidden, region_index=region)
            loss = model.training_loss(pred,y[rows],*counts,hidden,
                       detection_weight=P["detection_loss_weight"],reconstruction_weight=P["reconstruction_loss_weight"],
                       region_index=region)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3, error_if_nonfinite=True)
            opt.step()
            total += loss.detach()*len(rows)
        history.append(float(total.cpu())/len(order))
        if not np.isfinite(history[-1]): raise ValueError("Nonfinite training objective")
        if epoch in (1,8,16,24,32): print(f"{part} seed {seed} epoch {epoch}/{P['epochs']} training loss {history[-1]:.4f}",flush=True)
    weights = out / f"seed_{seed}.pt"
    temp = weights.with_suffix(".partial")
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},temp)
    temp.replace(weights)
    core.write_json(recipe, dict(partition=part,seed=seed,training_mixtures=len(indices),training_loss=history,
                    signature=signature,weights=core.stamp(weights)))


def train_all(device):
    signature = {str(p.name):core.sha256(p) for p in (PROTOCOL,Path(__file__),Path(region_transformer.__file__))}
    lockfile = HERE / "model_lock.json"
    if lockfile.is_file():
        locked = core.load_json(lockfile)
        if locked["signature"] != signature: raise ValueError("The existing lock uses different training code")
        for item in locked["receipts"]:
            core.verify(item)
            core.verify(core.load_json(item["path"])["weights"])
        print("Verified the twelve frozen fits",flush=True)
        return
    fits = []
    for part in PARTS:
        training = observed(part,"training")
        panel = observed(part,"panel")
        verify_groups(part,training)
        valid = (training["y"][:,~panel["supported"]].sum(1)<1e-6)
        indices = torch.as_tensor(np.flatnonzero(valid),device=device)
        if not len(indices): raise ValueError("No training mixtures")
        data = tuple(torch.as_tensor(training[k],device=device) for k in (*KEYS,"y"))
        del training
        for seed in P["seeds"]:
            fit_one(part,seed,device,panel,data,indices,signature)
            fits.append(core.stamp(HERE / "models" / part / f"seed_{seed}.json"))
        del data, indices
    core.write_json(lockfile,dict(signature=signature,receipts=fits,training_only=True,
                    partition_receipts=[core.stamp(ARCHIVE/p/"verified.json") for p in PARTS],
                    torch=str(torch.__version__),device=str(device)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu",choices=("cuda","cpu"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with PROTOCOL.open("r") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        train_all(torch.device(args.device))
