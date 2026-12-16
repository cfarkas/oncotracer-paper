"""Build article-disjoint editorial exercises from matching PMC PDFs and JATS text."""

from collections import Counter
import csv
import json
import random
import re
import unicodedata
from xml.etree import ElementTree as ET
import pymupdf as pdf
from layout import HERE, hashfile

OUT = HERE / "analysis"
from tasks import PLOT_RULES


def clean(x):
    return " ".join("".join(x.itertext()).split()) if x is not None else ""


def key(text):
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKC", text).lower().replace("\u00ad", ""))


def sentences(t):
    return [z.strip() for z in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", t) if z.strip()]


def verbose(sentence, i):
    # Corruptions preserve all scientific tokens. The authentic published wording is the target.
    subs = [
        (r"\busing\b", "through the utilization of"),
        (r"\bto\b", "in order to"),
        (r"\bwas\b", "was found to be"),
        (r"\bwere\b", "were found to be"),
        (r"\bshowed\b", "showed the fact that"),
        (r"\bbecause\b", "due to the fact that"),
        (r"\bcan\b", "has the potential to"),
    ]
    rng = random.Random(i)
    rng.shuffle(subs)
    res = sentence
    for k, v in subs:
        if re.search(k, res):
            res = re.sub(k, v, res, 1)
            break
    prefix = rng.choice(
        [
            "Of note, ",
            "In the context of the present analysis, ",
            "With regard to these findings, ",
            "Overall, ",
            "In this particular study, ",
            "Taken together, ",
            "",
        ]
    )
    if prefix or sentence == res:
        res = (
            (prefix or "In particular, ")
            + (res[0].lower() if re.match(r"[A-Z][a-z]", res) else res[0])
            + res[1:]
        )
    return res


def examples(r, split):
    code = r["pmcid"]
    rng = random.Random(code)
    assert hashfile(HERE / r["file"]) == r["sha256"]
    with pdf.open(HERE / r["file"]) as doc:
        text = key(" ".join(p.get_text() for p in doc))
    tree = ET.parse(OUT / "xml" / (code + ".xml"))

    def included(t):
        s = key(t)
        return len(s) > 16 and (s in text or (len(s) > 75 and s[:33] in text and s[-30:] in text))

    rows = []

    def add(task, source, target):
        rows.append(dict(pmcid=code, split=split, task=task, source=source, target=target))

    paragraphs = tree.findall(".//article-meta/abstract//p") + tree.findall("./body/sec/p")
    good = [
        s
        for p in paragraphs
        for s in sentences(clean(p))
        if 11 <= len(s.split()) <= 31
        and s[-1] == "."
        and re.match("^[A-Z]", s)
        and not re.search(r"[\[\]{};]|et al\.|Fig\.|Table |https?://|[a-z]\d+\.$|^\d+|[a-z]\d+,|<\|", s)
        and (s.count("(") == s.count(")"))
        and included(s)
    ]
    good = list(dict.fromkeys(good))
    rng.shuffle(good)
    for j, s in enumerate(good[:2]):
        add("edit", verbose(s, code + str(j)), s)
    captions = tree.findall(".//fig/caption")
    headings = []
    plots = []
    for cap in captions:
        cs = clean(cap)
        start = clean(cap.find("title")).strip().rstrip(".")
        if not start and sentences(cs):
            start = sentences(cs)[0].rstrip(".")
        desc = cs[len(start) :].lstrip(" .")
        if (
            4 <= len(start.split()) <= 18
            and len(desc.split()) > 20
            and not re.search(r"[;|\n:()]|^Fig\.|[.?!] ", start)
            and included(start)
        ):
            headings.append((" ".join(desc.split()[:68]), start))
        for fragment in sentences(cs):
            if len(fragment.split()) < 8 or len(fragment) > 460 or not included(fragment):
                continue
            matches = [(name, rg) for name, rg in PLOT_RULES if re.search(rg, fragment, re.I)]
            if len(matches) != 1:
                continue
            name, rg = matches[0]
            sample = re.sub(rg, "[figure]", fragment, flags=re.I)
            if "<|" not in sample:
                plots.append((sample, name))
    rng.shuffle(headings)
    rng.shuffle(plots)
    for src, tgt in headings[:1]:
        add("heading", src, tgt)
    used = set()
    for src, tgt in plots:
        if tgt in used:
            continue
        add("chart", src, tgt)
        used.add(tgt)
        if len(used) >= 3:
            break
    return rows, len(captions), len(text)


def main():
    papers = list(csv.DictReader((HERE / "catalog.csv").open()))
    random.Random(341).shuffle(papers)
    # Shuffle within topics and interleave before allocating the fixed 80/10/10 split.
    papers.sort(key=lambda v: v["topic"])
    rows = []
    stats = []
    seen = set()
    for i, r in enumerate(papers):
        split = "test" if i % 10 == 4 else ("validation" if i % 10 == 7 else "train")
        examples_, captions, chars = examples(r, split)
        count = 0
        for ex in examples_:
            if key(ex["source"]) in seen:
                continue
            seen.add(key(ex["source"]))
            rows.append(ex)
            count += 1
        stats.append(
            dict(
                pmcid=r["pmcid"],
                split=split,
                xml_figures=captions,
                alphanumeric_pdf_chars=chars,
                examples=count,
            )
        )
        if i % 20 == 19:
            print(i + 1, "papers processed", flush=True)
    with (OUT / "splits.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=stats[0].keys())
        w.writeheader()
        w.writerows(stats)
    with (OUT / "exercises.jsonl").open("w") as f:
        for ex in rows:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(
        Counter((v["task"], v["split"]) for v in rows),
        Counter(v["target"] for v in rows if v["task"] == "chart"),
    )
    print("document counts", Counter(v["split"] for v in stats if v["examples"]))


if __name__ == "__main__":
    main()
