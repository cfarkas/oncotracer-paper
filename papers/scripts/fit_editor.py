"""Fit and evaluate low-rank query/value adapters. The local base checkpoint stays read-only."""

import argparse
import json
import math
import random
import time
import os
from pathlib import Path
from collections import Counter
from importlib.metadata import version
import torch
from torch import nn
from safetensors.torch import save_file, load_file
from transformers import AutoTokenizer, Qwen3ForCausalLM
from tasks import PROMPTS

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "model"
SOURCE = ROOT / "analysis/exercises.jsonl"
REV = "cdbee75f17c01a7cc42f958dc650907174af0554"
BASE = Path(
    os.getenv(
        "QWEN_CHECKPOINT",
        str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots" / REV),
    )
)
SEED = 677
RANK = 8
LAYERS = 10
DEVICE = "cuda"


class LowRank(nn.Module):
    """The frozen projection plus BA scaled by alpha/rank. Initialize the update at zero."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(RANK, base.in_features, device=DEVICE, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, RANK, device=DEVICE, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        low = nn.functional.linear(x.float(), self.A)
        return self.base(x) + (2 * nn.functional.linear(low, self.B)).to(dtype=x.dtype)


def load():
    torch.manual_seed(SEED)
    random.seed(SEED)
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True, padding_side="left")
    net = Qwen3ForCausalLM.from_pretrained(
        BASE, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(DEVICE)
    net.requires_grad_(False)
    for m in net.model.layers[-LAYERS:]:
        a = m.self_attn
        a.q_proj = LowRank(a.q_proj)
        a.v_proj = LowRank(a.v_proj)
    params = {name: p for name, p in net.named_parameters() if p.requires_grad}
    return tok, net, params


def encode(tok, example):
    return tok.apply_chat_template(
        [{"role": "user", "content": PROMPTS[example["task"]] + example["source"]}],
        add_generation_prompt=True,
        tokenize=True,
    )


def dataset(tok):
    sets = {"train": [], "validation": [], "test": []}
    for line in SOURCE.read_text().splitlines():
        r = json.loads(line)
        src = encode(tok, r)
        target = tok.encode(r["target"], add_special_tokens=False) + [tok.eos_token_id]
        assert 0 < len(src) + len(target) <= 512
        sets[r["split"]].append((src, target, r))
    ids = {s: {v[2]["pmcid"] for v in ex} for s, ex in sets.items()}
    assert sum(len(z) for z in ids.values()) == len(set.union(*ids.values())) == 120
    return sets


def batches(rows, batch=6, shuffle=False):
    ordered = sorted(rows, key=lambda item: len(item[0]) + len(item[1]))
    packed = [ordered[n : n + batch] for n in range(0, len(rows), batch)]
    if shuffle:
        random.shuffle(packed)
    return packed


def losses(net, tok, batch):
    length = max(len(p) + len(t) - 1 for p, t, _ in batch)
    ids = []
    mask = []
    row = []
    pos = []
    labels = []
    for i, (prefix, target, _) in enumerate(batch):
        tokens = prefix + target[:-1]
        pad = length - len(tokens)
        ids.append(tokens + [tok.pad_token_id] * pad)
        mask.append([1] * len(tokens) + [0] * pad)
        row.extend([i] * len(target))
        pos.extend(range(len(prefix) - 1, len(tokens)))
        labels.extend(target)

    def tensor(x):
        return torch.tensor(x, dtype=torch.long, device=DEVICE)

    hidden = net.model(input_ids=tensor(ids), attention_mask=tensor(mask), use_cache=False).last_hidden_state
    # Only target positions contribute to the objective. Ignore prompt and padding.
    logits = net.lm_head(hidden[tensor(row), tensor(pos)]).float()
    ce = nn.functional.cross_entropy(logits, tensor(labels), reduction="none")
    parts = ce.split([len(z[1]) for z in batch])
    return torch.stack([part.mean() for part in parts])


@torch.no_grad()
def score(net, tok, rows):
    net.eval()
    sums = Counter()
    sizes = Counter()
    details = []
    for b in batches(rows):
        for loss, (_, t, r) in zip(losses(net, tok, b).tolist(), b):
            k = r["task"]
            sums[k] += loss * len(t)
            sizes[k] += len(t)
            details.append({"pmcid": r["pmcid"], "task": k, "tokens": len(t), "nll": loss})
    scores = {k: sums[k] / sizes[k] for k in sorted(sizes)}
    return {**scores, "task_mean": sum(scores.values()) / len(scores)}, details


@torch.no_grad()
def generate(net, tok, rows, limit=56):
    net.eval()
    out = []
    for n in range(0, len(rows), 6):
        batch = rows[n : n + 6]
        prompts = [encode(tok, r) for r in batch]
        x = tok.pad([{"input_ids": p} for p in prompts], padding=True, return_tensors="pt").to(DEVICE)
        ids = net.generate(
            **x,
            max_new_tokens=limit,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
            temperature=None,
            top_k=None,
            top_p=None,
        )
        out.extend(tok.batch_decode(ids[:, x.input_ids.shape[1] :], skip_special_tokens=True))
    return [t.strip() for t in out]


def main():
    start = time.time()
    tok, net, params = load()
    sets = dataset(tok)
    print("Training", sum(p.numel() for p in params.values()), "low-rank weights", flush=True)
    config = dict(
        base="Qwen/Qwen3-4B-Instruct-2507",
        revision=REV,
        rank=RANK,
        alpha=2 * RANK,
        last_layers=LAYERS,
        projections=["q_proj", "v_proj"],
        seed=SEED,
        base_dtype="bfloat16",
        adapter_dtype="float32",
        trainable=sum(p.numel() for p in params.values()),
        batch_size=6,
        epochs=2,
        optimizer="AdamW",
        peak_lr=0.0002,
        versions={d: version(d) for d in ("torch", "safetensors", "transformers")},
        gpu=torch.cuda.get_device_name(),
        samples={k: len(v) for k, v in sets.items()},
    )
    (MODEL / "config.json").write_text(json.dumps(config, indent=2))
    optim = torch.optim.AdamW(params.values(), lr=config["peak_lr"], weight_decay=0.01)
    steps = config["epochs"] * len(batches(sets["train"]))
    log = []
    optstep = 0
    best = math.inf
    val = []
    for epoch in range(config["epochs"] + 1):
        if epoch > 0:
            net.train()
            for batch in batches(sets["train"], shuffle=True):
                optstep += 1
                rate = (
                    config["peak_lr"]
                    * min(1, optstep / 8)
                    * (0.15 + 0.85 * (1 + math.cos(math.pi * (optstep - 1) / steps)) / 2)
                )
                optim.param_groups[0]["lr"] = rate
                optim.zero_grad(set_to_none=True)
                loss = losses(net, tok, batch).mean()
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite objective")
                loss.backward()
                grad = nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
                optim.step()
                log.append(
                    dict(
                        epoch=epoch,
                        step=optstep,
                        loss=round(loss.item(), 6),
                        gradient_norm=round(grad.item(), 6),
                        lr=rate,
                        seconds=round(time.time() - start, 2),
                    )
                )
                if optstep % 10 == 0:
                    print(log[-1], flush=True)
                    (MODEL / "learning.json").write_text(json.dumps(log, indent=1))
        metrics, _ = score(net, tok, sets["validation"])
        val.append({"epoch": epoch, **metrics})
        print("Validation", val[-1], flush=True)
        if epoch and metrics["task_mean"] < best:
            best = metrics["task_mean"]
            chosen = epoch
            save_file(
                {k: p.detach().cpu().contiguous() for k, p in params.items()}, MODEL / "editor.safetensors"
            )
    (MODEL / "learning.json").write_text(json.dumps(log, indent=1))
    result = {
        "validation": val,
        "best_epoch": chosen,
        "criterion": "Mean of three task-specific validation token losses",
    }
    heldout = [r for _, _, r in sets["test"] if r["task"] == "chart"]
    predictions = []
    scores = {}
    # Test data are scored only after checkpoint selection. The original projection is BA = 0.
    for name in ("base", "adapter"):
        with torch.no_grad():
            if name == "base":
                for k, p in params.items():
                    if k.endswith(".B"):
                        p.zero_()
            else:
                state = load_file(MODEL / "editor.safetensors")
                assert params.keys() == state.keys()
                for k, p in params.items():
                    p.copy_(state[k])
        scores[name], details = score(net, tok, sets["test"])
        (MODEL / (name + "_test.json")).write_text(json.dumps(details, indent=1))
        answers = generate(net, tok, heldout, limit=12)
        scores[name]["charts_exact"] = sum(
            x.strip(" .").lower() == r["target"].lower() for x, r in zip(answers, heldout)
        )
        scores[name]["charts_total"] = len(answers)
        predictions.extend(
            dict(model=name, pmcid=r["pmcid"], expected=r["target"], answer=x)
            for r, x in zip(heldout, answers)
        )
        print("Held out", name, scores[name], flush=True)
    result.update(
        test=scores,
        seconds=round(time.time() - start, 2),
        peak_GB=round(torch.cuda.max_memory_allocated() / 1e9, 2),
    )
    (MODEL / "metrics.json").write_text(json.dumps(result, indent=2))
    (MODEL / "chart_predictions.json").write_text(json.dumps(predictions, indent=1))
    print("Complete", result, flush=True)


def advise():
    tok, net, params = load()
    state = load_file(MODEL / "editor.safetensors")
    assert params.keys() == state.keys()
    with torch.no_grad():
        for k, p in params.items():
            p.copy_(state[k])
    queries = json.loads((ROOT / "analysis/questions.json").read_text())
    for task, limit in [("chart", 12), ("heading", 30), ("edit", 72)]:
        inputs = [x for x in queries if x["task"] == task]
        for r, t in zip(inputs, generate(net, tok, inputs, limit)):
            r["suggestion"] = t
    (ROOT / "analysis/suggestions.json").write_text(json.dumps(queries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--advise", action="store_true")
    if parser.parse_args().advise:
        advise()
    else:
        main()
