"""Test actual sentence restoration once on the preselected checkpoint."""

from fit_editor import load, generate, MODEL, SOURCE, load_file, torch
from collections import Counter
from difflib import SequenceMatcher
import json
import re
import unicodedata


def norm(sentence):
    return " ".join(unicodedata.normalize("NFKC", sentence).split())


def numbers(sentence):
    return Counter(re.findall(r"\d+(?:[.,]\d+)*", norm(sentence)))


rows = [
    r
    for r in map(json.loads, SOURCE.read_text().splitlines())
    if r["split"] == "test" and r["task"] == "edit"
]
tok, net, param = load()
report = {}
for model in ("base", "adapter"):
    if model == "adapter":
        weights = load_file(MODEL / "editor.safetensors")
        with torch.no_grad():
            for k, v in param.items():
                v.copy_(weights[k])
    answers = generate(net, tok, rows, limit=95)
    measurements = []
    for row, answer in zip(rows, answers):
        ref = norm(row["target"])
        output = norm(answer)
        measurements.append(
            dict(
                pmcid=row["pmcid"],
                exact=ref == output,
                number_tokens_match=numbers(output) == numbers(ref),
                reference_has_numbers=bool(numbers(ref)),
                similarity=round(SequenceMatcher(None, ref, output, autojunk=False).ratio(), 4),
            )
        )
    report[model] = dict(
        n=len(rows),
        exact=sum(r["exact"] for r in measurements),
        number_token_mismatches=sum(not r["number_tokens_match"] for r in measurements),
        mean_similarity=round(sum(r["similarity"] for r in measurements) / len(rows), 4),
        scores=measurements,
    )
    print(model, {k: v for k, v in report[model].items() if k != "scores"}, flush=True)
(MODEL / "sentence_check.json").write_text(json.dumps(report, indent=2))
