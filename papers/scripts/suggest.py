"""Single local editorial request. Returns a draft, never writes to a study document."""

import argparse
from collections import Counter
import json
import re
from fit_editor import MODEL, load, generate, load_file, torch
from tasks import PROMPTS, PLOT_RULES


def numbers(s):
    return Counter(re.findall(r"[−+\-]?\d+(?:[.,]\d+)*(?:%|×)?", s))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=list(PROMPTS))
    parser.add_argument(
        "source", help="A sentence or short caption. Use [figure] for the unknown chart type."
    )
    q = vars(parser.parse_args())
    if len(q["source"]) > 1000:
        parser.error("Submit one sentence or a single short caption.")
    tok, net, params = load()
    state = load_file(MODEL / "editor.safetensors")
    with torch.no_grad():
        for k, p in params.items():
            p.copy_(state[k])
    answer = generate(net, tok, [q], limit=dict(chart=14, edit=90, heading=30)[q["task"]])[0]
    flags = []
    if q["task"] == "chart" and answer.lower().strip(" .") not in dict(PLOT_RULES):
        flags.append("unrecognized chart")
    if q["task"] != "chart":
        if numbers(answer) - numbers(q["source"]):
            flags.append("new numeric token")
        if q["task"] == "edit" and numbers(q["source"]) - numbers(answer):
            flags.append("missing numeric token")
    print(
        json.dumps(
            dict(**q, suggestion=answer, warnings=flags, review_required=True), indent=2, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
