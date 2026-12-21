"""Check the rendered panels against their evidence and build receipts.

Run after review_paper_code.py and the figure rebuild. The reading guide below
distinguishes statistical contrasts from plots of samples, controls and methods.
It does not infer significance from a plotted asterisk or a raw P value alone.
"""

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pymupdf as pdf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "run_settings/paper_code_review"
STUDY = ROOT / "Fig8/provenance/panel_tests.tsv"
LAYOUT = {
    "Fig1": "Copy number and depth|Profile similarity|Paired specimens",
    "Fig2": "Sequence variant candidates|Assay agreement|Gene-level copy number|Template counts|Candidate rearrangements",
    "Fig3": "Lymphoma histology|Variant counts|Sequence consequences|Selected coding variants|Nuclear staining and clinical features",
    "Fig4": "Methylation embedding|Blood lineages|Blood cell states|CNS lineages|Tian cell types|Zhou cell types|ALL versus controls",
    "Fig5": "Motif coverage|Motif variants|Chromosome profiles|Site versus flank replication|Motif centers between groups|Read examples|Motifs by tissue|Leukemia subtype contrast|Paired motif comparison|Clinical and cell associations",
    "Fig6": "Marrow case|Spanning reads|Promoter methylation|Linked genes|Culture flow cytometry|Marrow immunostaining|CNS case|Spanning reads|Promoter methylation|Linked genes|CNS immunostaining",
    "Fig7": "Training design|TAOK3 reads|UEVLD reads|Six candidate blocks|Within-read patterns|Site and flank distributions|Switches across factors|Blood cell map|Single-cell groups|Reference contrasts|Mixed reads",
    "Fig8": "Cell mixture and reference binding sites|Measured and residual contrasts|Eight shared factors|CpG modification across EB50 marker regions|Transfer of ALL and AML classifier|SHAP contributions|Individual marker models|Classifier performance",
    "Supp1": "|".join(["Candidate breakpoint and translations"] * 14),
    "Supp2": "Template depth|ClinVar observations|Variant evidence|Read counts",
    "Supp3": "Model design|Training curves|Blood benchmarks|Brain benchmarks",
    "Supp4": "Pooled recall|Precision and specificity|Confusion matrices|Method performance",
    "Supp5": "Single-layer methods|Held-out predictions|Confusion matrices|Information gain|Paired specimens|Depth sampling|Public augmentation",
    "Supp6": "Coverage|Composition by depth|Split-read comparison|Simulation|ALL markers|Depth pairs|Recovery curves|Culture flow cytometry",
    "Supp7": "Factor screen|Position contrasts|External contact maps|Boundary 5mC|EBF1 domain|PDGFRA region|Boundary 5hmC|Pooled boundary differences",
}
# Each status refers to the displayed endpoint, not to every result in a panel.
EVIDENCE = {
    "Fig3E": ("Adjusted", "Copy-number association q = 0.023. Other shown contrasts were inconclusive."),
    "Fig4G": ("Nominal", "Unadjusted, two-sided group tests only. Keep the raw P labels."),
    "Fig5C": ("Adjusted", "One of two chromosome-profile comparisons passed correction."),
    "Fig5D": (
        "Adjusted",
        "630 of 648 site–flank contrasts recurred with the same sign in the external series.",
    ),
    "Fig5E": (
        "No adjusted finding",
        "Lowest nominal P values. None of 6,032 comparisons passed correction.",
    ),
    "Fig5F": ("Illustration", "Read examples from E. No evidence of differential occupancy."),
    "Fig5G": (
        "Adjusted",
        "Tissue comparisons corrected across 80 tests. Tissue and diagnosis differ together.",
    ),
    "Fig5H": (
        "Nominal",
        "Fourteen motifs selected in GSE280090. The separate local comparison is nominal.",
    ),
    "Fig5I": ("Adjusted", "Paired sign tests."),
    "Fig5J": ("Adjusted", "Some comparisons survive. Retain the inconclusive associations for context."),
    "Fig6C": ("Adjusted", "Participant-level pairing. Reads are repeated measurements."),
    "Fig6I": ("Adjusted", "Participant-level pairing. Reads are repeated measurements."),
    "Fig7B": ("Illustration", "Example of the discovery screen in D."),
    "Fig7C": ("Illustration", "Example of the discovery screen in D."),
    "Fig7D": ("No adjusted finding", "Exploratory blocks. None passed genome-wide correction."),
    "Fig7E": ("Adjusted", "Two-switch pattern in peripheral blood. Marrow is descriptive."),
    "Fig7G": (
        "Adjusted",
        "The corrected tests apply to this study. Public profiles provide a separate comparison.",
    ),
    "Supp7A": ("Adjusted", "Three distant motif sets passed the position screen."),
    "Supp7B": ("Adjusted", "Keep both positions and the separate interaction family."),
    "Supp7C": ("Adjusted", "External contact maps come from different individuals."),
    "Supp7D": ("Adjusted", "Within-profile boundary and interior comparison."),
    "Supp7E": ("Adjusted", "EBF1 domain. Keep both marks and the nonsignificant estimate."),
    "Supp7F": ("Illustration", "Reference domain and tumor data without matched normal brain."),
    "Supp7G": ("Adjusted", "Holm-adjusted within-profile comparison."),
    "Supp7H": (
        "Adjusted",
        "Holm-adjusted contrasts. The largest cohort contributes 157 of 177 profiles.",
    ),
}
REUSE = {"C": "Reuses eight residual tests from B."}


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tsv(name, rows):
    with (OUT / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def panels():
    with STUDY.open() as f:
        tests = list(csv.DictReader(f, delimiter="\t"))
    for t in tests:
        value = float(t["q"] or t["p"])
        assert 0 <= value < 0.05
        assert t["symbol"] == "*" * sum(value < cut for cut in [0.05, 0.01, 0.001, 0.0001])
    for name, topics in LAYOUT.items():
        dest = ROOT / ("Fig7/updates/complete" if name == "Fig7" else name)
        stem = ("Supplementary_Figure_" if name.startswith("Supp") else "Figure_") + name[-1]
        folder = OUT / "logs" if name in {"Fig7", "Fig8", "Supp7"} else OUT
        receipt = json.loads((folder / (name + ".json")).read_text())
        labels = topics.split("|")
        assert len(labels) == receipt["subpanels"], name
        for f, sha in receipt["files"].items():
            assert digest(ROOT / f) == sha, f
        assert (dest / (stem + "_legend.txt")).stat().st_size
        for i, topic in enumerate(labels):
            letter = chr(65 + i)
            key = name + letter
            status, detail = EVIDENCE.get(
                key, ("Descriptive", "Methods, measured values or performance estimates.")
            )
            file = dest / "subpanels" / (stem + "_" + letter + ".pdf")
            assert file.with_suffix(".png").stat().st_size > 0
            with pdf.open(file) as doc:
                assert len(doc) == 1
                text = " ".join(doc[0].get_text().split())
            if name == "Fig8" and letter == "A":
                status = "Schematic"
                detail = "Illustrates EBF1 contrasts from the same public profiles as panel B."
            elif key == "Fig8D":
                with (dest / "composition/results/marker_signal.tsv").open() as handle:
                    signal = list(csv.DictReader(handle, delimiter="\t"))
                assert len(signal) == 272 and sum(t["top_three"] == "True" for t in signal) == 48
                assert "CpGs measured" in text and "Top 3 EB50 shares" in text
                assert "associations" not in text.lower() and "Raw P" not in text
                symbols = Counter(t["symbol"] for t in tests if t["panel"] == "D")
                assert symbols and symbols == Counter(re.findall(r"\*+", text)), key
                status = "Adjusted"
                detail = "Cell marker contrasts within study and material, adjusted across 102 tests. Rings show the three largest EB50 shares per person."
            elif key == "Fig8E":
                results = dest / "composition/results"
                with (results / "subtype_predictions.tsv").open() as handle:
                    codes = {r["sample"] for r in csv.DictReader(handle, delimiter="\t")
                             if r["evaluation"] == "Study transfer"}
                assert len(codes) == 9 and all(code in text for code in codes)
                assert "Five-fold cross-validation" in text and "Study predictions" in text
                status = "Prediction"
                detail = "Five public folds and nine study cases. Intervals across five starts describe model variability."
            elif key in {"Fig8F", "Fig8G"}:
                results = dest / "composition/results"
                with (results / "subtype_importance.tsv").open() as handle:
                    ranking = list(csv.DictReader(handle, delimiter="\t"))
                assert len(ranking) == 17 and all(r["state"].replace("Naive", "Naïve") in text for r in ranking)
                status = "Prediction"
                if key == "Fig8F":
                    assert "SHAP by case" in text
                    magnitudes = Counter(f"{float(r['mean_abs_shap']):.3f}" for r in ranking)
                    assert not (magnitudes - Counter(text.split())), key
                    detail = "Signed SHAP contributions to the ALL score in nine cases. Bars show mean absolute contributions."
                else:
                    assert "One marker set at a time" in text and "Macro F1" in text
                    detail = "Ridge logistic models use one marker set each, with the same five public folds and nine study cases."
            elif key == "Fig8H":
                results = dest / "composition/results"
                expected_labels = Counter()
                with (results / "subtype_metrics.tsv").open() as handle:
                    for row in csv.DictReader(handle, delimiter="\t"):
                        if row["evaluation"] in {"Public CV", "Study transfer"}:
                            expected_labels[row["correct"] + "/" + row["n"]] += 1
                            for field in ("balanced_accuracy", "aml_f1", "all_f1", "macro_f1", "roc_auc"):
                                expected_labels[f"{float(row[field]):.3f}"] += 1
                assert not (expected_labels - Counter(text.split())), key
                assert "Performance" in text and sum(expected_labels.values()) == 60
                status = "Prediction"
                detail = "Five classifiers fitted on public data. Each cohort shows counts, balanced accuracy, both class F1 scores, macro F1 and area under the ROC curve."
            elif name == "Fig8":
                subset = [t for t in tests if t["panel"] == letter]
                expected = Counter(t["symbol"] for t in subset)
                assert expected and expected == Counter(re.findall(r"\*+", text)), key
                status = "Adjusted"
                detail = f"{len(subset)} significant annotation(s). " + REUSE.get(
                    letter, "See B-D Figure tests."
                )
            yield dict(
                figure=name,
                panel=letter,
                subject=topic,
                evidence=status,
                interpretation=detail,
                source=file.relative_to(ROOT).as_posix(),
                pdf_sha256=digest(file),
            )


def scripts():
    with (OUT / "paper_scripts.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert all(
        row["review"] in {"parsed", "C++ syntax verified", "offline Nextflow preview"} for row in rows
    )
    groups = defaultdict(list)
    for row in rows:
        p = Path(row["path"])
        assert digest(ROOT / p) == row["sha256"], p
        if (
            p.parts[0] in LAYOUT
            or p.parts[:2] in [("run_settings", "paper_figures"), ("papers", "scripts")]
        ) and row["role"] not in {"archived evidence", "historical run provenance"}:
            groups[row["sha256"]].append(p)
    duplicates = [paths for paths in groups.values() if len(paths) > 1]
    return rows, sum(map(len, groups.values())), duplicates


def main():
    rows = list(panels())
    assert len(rows) == 109 and set(EVIDENCE) <= {r["figure"] + r["panel"] for r in rows}
    tsv("panel_audit.tsv", rows)
    programs, current, duplicates = scripts()
    print(f"{len(LAYOUT)} figures, {len(rows)} panels, {len(programs)} source files checked")
    print(
        f"{current} figure and publication programs, {len(duplicates)} identical groups outside archived records"
    )
    for group in duplicates:
        print("Duplicates", ", ".join(str(p) for p in group))
    print(Counter(r["evidence"] for r in rows))


if __name__ == "__main__":
    main()
