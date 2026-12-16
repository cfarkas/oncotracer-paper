"""Local editorial prompts. Clinical files are never part of model training."""

import re
import json
from pathlib import Path

here = Path(__file__).resolve().parents[1]
root = here.parent
q = []
for prefix in ["Fig", "Supp"]:
    for i in range(1, 7):
        key = prefix + str(i)
        text = next((root / key).glob("*_legend.txt")).read_text().strip()
        body = text.split(". ", 2)[-1]
        q.append(dict(panel=key, task="heading", source=" ".join(body.split()[:74])))
q.extend(
    dict(panel=p, task="chart", source=v)
    for p, v in [
        (
            "Fig1C",
            "[figure] of classifier scores for each tumor with a common zero-to-one scale, aligned to labeled sample rows.",
        ),
        ("Fig2B", "[figure] of variant concordance and two-sided confidence intervals for matched samples."),
        (
            "Fig3E",
            "[figure] of the association between nuclear staining and copy number, showing each tumor and the fitted regression.",
        ),
        ("Fig4F", "[figure] of DNA fractions for 38 reference states across eleven tumor samples."),
        (
            "Fig5J",
            "[figure] comparing the distribution of motif methylation among three disease groups, showing individual patient values.",
        ),
        (
            "Fig6K",
            "[figure] of fluorescence in nuclei and perinuclear rings, showing medians and quantiles for individual cells.",
        ),
        ("Supp3A", "[figure] showing how two models estimate the same mixture from methylation profiles."),
        (
            "Supp4C",
            "[figure] of counts and row percentages for known versus predicted presence across cell types.",
        ),
        (
            "Supp5A",
            "[figure] of the comparison between three machine learning approaches each evaluated on a held-out donor.",
        ),
        (
            "Supp6B",
            "[figure] showing precision and recall as the sequencing depth increases for patient samples.",
        ),
        (
            "Graphical_Abstract",
            "[figure] illustrating native DNA threading through a nanopore and the methylation states read along it.",
        ),
    ]
)
doc = (root / "run_settings/paper_figures/manuscript_sources/Genome_Research.md").read_text().splitlines()
for n, para in enumerate(doc, 1):
    if len(para) < 90 or "ONCO" in para or para.startswith(("#", "@")):
        continue
    sentences = re.split("(?<=[.!?]) (?=[A-Z])", para)
    for j, s in enumerate(sentences[:2]):
        if 9 < len(s.split()) < 37 and "[" not in s and "Fig." not in s:
            q.append(dict(panel=f"text_{n}_{j + 1}", task="edit", source=s))
(here / "analysis/questions.json").write_text(json.dumps(q, indent=1, ensure_ascii=False))
print("Editorial requests", len(q))
