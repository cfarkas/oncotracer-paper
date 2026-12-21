"""Render the single-layer clinical benchmark from donor-held-out predictions."""

import hashlib
import json
from pathlib import Path
import tempfile
import sys

import matplotlib

matplotlib.use("Agg")
from matplotlib import colors, pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT.parent
sys.path.insert(0, str(PAPER))
from run_settings.paper_figures.supplement_style import (
    FONT, HEAT, INK, MUTED, RULE, TEAL, RUST, PURPLE, brace, key, text_color,
)
DATA = PAPER / "analyses/single_layer_diagnosis"
INPUTS = (
    "predictions.tsv",
    "metrics.tsv",
    "sequence_coverage.tsv",
    "direct_substitution_counts.tsv",
    "probabilities.tsv",
    "probabilistic_scores.tsv",
    "design.json",
    "sequence_receipt.json",
)
METHODS = ("cnv_chromosomes", "native_sbs6", "methyl_eb50")
GROUPS = ("ALL", "AML", "Control")
NAMES = ("Copy number", "Substitutions", "Methylation")
HUES = (TEAL, RUST, PURPLE)
PAGE = (648, 834)
DEPTH = PAPER / "analyses/depth_benchmark/paired/performance.tsv"
AUGMENT = DEPTH.with_name("augmentation.tsv")
BOUNDS = {
    "A": (3, 2, 645, 206),
    "B": (3, 209, 645, 348),
    "C": (3, 349, 645, 503),
    "D": (3, 505, 332, 645),
    "E": (334, 505, 645, 645),
    "F": (3, 652, 332, 832),
    "G": (334, 652, 645, 832),
}
DPI = 450


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(filename):
    return pd.read_csv(DATA / filename, sep="\t")


def blend(color, amount):
    return (1 - amount) + amount * np.array(colors.to_rgb(color))


def label(ax, x, y, value, size=8.2, color=INK, bold=False, **kwargs):
    return ax.text(
        x,
        y,
        str(value),
        fontsize=size,
        color=color,
        fontweight="bold" if bold else "normal",
        va="center",
        **kwargs,
    )


def rule(ax, x1, y1, x2, y2, color=RULE, width=0.65, **kwargs):
    ax.plot([x1, x2], [y1, y2], color=color, lw=width, solid_capstyle="butt", **kwargs)


def box(ax, x, y, w, h, face, edge="none", width=0.5):
    return ax.add_patch(Rectangle((x, y), w, h, fc=face, ec=edge, lw=width))


def layer_key(ax, x, y, word, color, size=8.65):
    box(ax, x, y - 2.7, 6.5, 5.4, color, INK, 0.42)
    return label(ax, x + 10, y, word, size, color, True)


def circle(ax, x, y, r, face, edge="none", width=0.7):
    return ax.add_patch(Circle((x, y), r, fc=face, ec=edge, lw=width))


def arrow(ax, x1, y1, x2, y2, color=MUTED, scale=7):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=scale,
            shrinkA=0,
            shrinkB=0,
            lw=0.85,
            color=color,
        )
    )


def heading(ax, letter, title):
    x, y, _, _ = BOUNDS[letter]
    label(ax, x + 3, y + 9, letter, 13.2, INK, True)
    label(ax, x + 25, y + 9, title, 10.3, INK, True)
    rule(ax, x+4, y+19, BOUNDS[letter][2]-5, y+19, RULE, .65)


def dataset():
    pred = read("predictions.tsv")
    if pred.duplicated(["cohort", "method", "estimator", "library_id"]).any():
        raise ValueError("A donor has duplicate predictions for a fitted method")
    scores = read("metrics.tsv").set_index(["cohort", "method", "estimator"], verify_integrity=True)
    primary = pred[
        (pred.cohort == "blood_3class") & (pred.estimator == "centroid") & pred.method.isin(METHODS)
    ]
    truth = primary[["library_id", "sample", "truth"]].drop_duplicates()
    if (
        not truth.library_id.is_unique
        or not truth["sample"].is_unique
        or truth.truth.value_counts().to_dict() != {"ALL": 6, "AML": 3, "Control": 7}
        or not primary.training_n.eq(15).all()
    ):
        raise ValueError("The 16-donor diagnostic cohort or hold-out definition changed")
    truth = truth.set_index("library_id").sort_values("sample")
    order = [k for group in GROUPS for k in truth.index[truth.truth == group]]
    truth = truth.loc[order]
    calls = primary.pivot(index="library_id", columns="method", values="prediction").loc[
        order, list(METHODS)
    ]
    if not calls.isin(GROUPS).all().all():
        raise ValueError("At least one of the three primary classifications was unscored")
    matrices = {}
    for method in METHODS:
        matrix = (
            pd.crosstab(truth.truth, calls[method])
            .reindex(index=GROUPS, columns=GROUPS, fill_value=0)
            .to_numpy()
        )
        summary = scores.loc["blood_3class", method, "centroid"]
        hits = np.diag(matrix)
        recall = np.mean(hits / matrix.sum(1))
        f1 = np.mean(2 * hits / (matrix.sum(0) + matrix.sum(1)))
        if not (
            matrix.sum() == summary.total == summary.called == 16
            and hits.sum() == summary.correct
            and np.isclose(recall, summary.balanced_recall_all)
            and np.isclose(f1, summary.macro_f1_all)
        ):
            raise ValueError(f"Donor confusion matrix and summary disagree for {method}")
        matrices[method] = matrix
    probability = read("probabilities.tsv")
    bits = read("probabilistic_scores.tsv").set_index("method", verify_integrity=True)
    for method in ("prior_only", *METHODS):
        g = (
            probability[probability.method == method]
            .set_index("library_id", verify_integrity=True)
            .loc[order]
        )
        probs = g[["p_ALL", "p_AML", "p_control"]].to_numpy()
        correct = probs[np.arange(len(g)), [GROUPS.index(t) for t in truth.truth]]
        train_prior = np.array([(truth.truth.drop(idx) == truth.at[idx, "truth"]).mean() for idx in order])
        loss = -np.log2(correct)
        if not (
            np.allclose(probs.sum(1), 1)
            and np.allclose(loss, g.log_loss_bits)
            and np.allclose(-np.log2(train_prior), g.prior_loss_bits)
            and np.isclose((g.prior_loss_bits - loss).mean(), bits.at[method, "gain_bits_per_donor"])
        ):
            raise ValueError("Probabilistic score differs from held-out donor probabilities")
    no_call = scores.loc["blood_3class", "sequence_panel", "centroid"]
    if no_call.called or pd.notna(no_call.accuracy_among_calls):
        raise ValueError("Targeted-panel abstentions must be distinguished from incorrect classifications")
    return truth, calls, scores, matrices, bits


def methods_panel(ax, truth):
    controls = int(truth.truth.eq("Control").sum())
    heading(ax, "A", "Single-layer classification")
    xs = (11, 222, 433)
    for x, name, c in zip(xs, NAMES, HUES):
        layer_key(ax, x + 2, 47, name, c, 9.35)

    x = xs[0]
    tracks = [x + 12, x + 24, x + 24, x + 39, x + 39, x + 54, x + 54, x + 66, x + 66, x + 81]
    depths = [87, 87, 79, 79, 85, 85, 91, 91, 82, 82]
    ax.fill_between(tracks, depths, 94, facecolor=blend(TEAL, 0.76), linewidth=0)
    ax.plot(tracks, depths, c=INK, lw=0.55)
    rule(ax, x + 11, 94, x + 81, 94, INK, 0.48)
    rule(ax, x + 11, 76, x + 11, 94, INK, 0.48)
    arrow(ax, x + 89, 85, x + 108, 85, INK)
    for i, value in enumerate((3, 4, 5, -3, -4, 6, 8, 2, 3, -3, 3, 5, 5, -4, -2, 3, 5, 2, 2, -3, 5, 3)):
        yy = 85 - value
        box(ax, x + 117 + 3.3 * i, min(85, yy), 2.6, abs(value), TEAL, "black", 0.44)
    rule(ax, x + 116, 85, x + 190, 85, "black", 0.75)
    label(ax, x + 4, 104, "Regional read depth", 8.0)
    label(ax, x + 111, 104, "22 autosomal ratios", 8.0)
    label(ax, x + 3, 117, "Normalize depth within each library", 7.8, MUTED)

    x = xs[1]
    for j, seq in enumerate(("ACTGA", "ATTGA")):
        for i, base in enumerate(seq):
            xx = x + 13 + 8.8 * i
            if i == 1 and j == 1:
                box(ax, xx - 3.6, 82, 7.2, 9, blend(RUST, 0.46), INK, 0.35)
            label(ax, xx, 77 + 10 * j, base, 8.1, ha="center", fontfamily="DejaVu Sans Mono")
    ax.add_patch(
        Polygon([[x + 19.6, 68], [x + 24.0, 68], [x + 21.8, 72]], closed=True, fc=RUST, ec=INK, lw=0.38)
    )
    arrow(ax, x + 71, 85, x + 95, 85, INK)
    for j, h in enumerate((7, 10, 17, 5, 13, 7)):
        box(ax, x + 108 + j * 11, 93 - h, 9, h, blend(RUST, 0.5 + 0.08 * j), "black", 0.75)
    rule(ax, x + 107, 93, x + 173, 93, "black", 0.85)
    label(ax, x + 3, 104, "Observed variants", 8.0)
    label(ax, x + 102, 104, "Class proportions", 8.0)
    classes = ["C>A", "C>G", "C>T", "T>A", "T>C", "T>G"]
    assert list(read("direct_substitution_counts.tsv").columns[-6:]) == classes
    label(ax, x + 3, 117, "     ".join(classes), 8.25, RUST, True)

    x = xs[2]
    for j in range(3):
        y = 75 + 7 * j
        rule(ax, x + 3, y, x + 39, y, INK, 0.55)
        for k in range(4):
            circle(ax, x + 7 + 8 * k, y, 1.9, PURPLE if (j + k) % 3 else "white", INK, 0.45)
    rule(ax, x + 41, 82, x + 49, 82, INK, 0.5)
    rule(ax, x + 49, 76, x + 49, 89, INK, 0.5)
    for y, model in ((76, "Encoder–decoder"), (89, "Bayesian mixture")):
        rule(ax, x + 49, y, x + 55, y, INK, 0.5)
        box(ax, x + 55, y - 4.9, 72, 9.8, "white", INK, 0.46)
        label(ax, x + 91, y, model, 7.35, ha="center")
        rule(ax, x + 127, y, x + 134, y, INK, 0.5)
    rule(ax, x + 134, 76, x + 134, 89, INK, 0.5)
    arrow(ax, x + 134, 82, x + 144, 82, INK)
    x0 = x + 147
    for length, tone in ((15, 1.0), (11, 0.50), (10, 0.28), (10, 0.72)):
        box(ax, x0, 77.5, length, 9, blend(PURPLE, tone), "black", 0.75)
        x0 += length
    label(ax, x + 2, 104, "Modified CpG reads", 8.0)
    label(ax, x + 142, 104, "50:50 mean", 8.0)
    label(ax, x + 2, 117, "Estimate 17 cell fractions from reference profiles", 7.8, MUTED)

    # All three feature sets are tested separately with the same donor split.
    for mid in (108, 321, 535):
        rule(ax, mid, 123, mid, 128, INK, 0.48)
    rule(ax, 108, 128, 535, 128, INK, 0.48)
    arrow(ax, 321, 128, 321, 136, INK, 5.4)
    label(
        ax,
        321,
        144,
        f"Patients ({len(truth)-controls}) + controls ({controls})   ·   Leave-one-out validation for each layer",
        9.15,
        INK,
        True,
        ha="center",
    )
    for xx, title in [
        (14, "Hold out one participant"),
        (224, "Fit three group means"),
        (441, "Predict the diagnosis"),
    ]:
        label(ax, xx, 158, title, 8.6, INK, True)
    for i in range(16):
        circle(
            ax, 17 + (i % 8) * 7.6, 171 + (i // 8) * 7.5, 2.35, "white" if i == 15 else "#9A9A9A", INK, 0.48
        )
    label(ax, 84, 175, "15 train  /  1 test", 7.9)
    arrow(ax, 185, 175, 210, 175, INK)
    for i, c in enumerate(("#262626", "#9A9A9A", "#FFFFFF")):
        circle(ax, 228 + 9 * i, 174, 3.2, c, INK, 0.5)
    label(ax, 259, 174, "One profile per diagnosis", 8.0)
    arrow(ax, 406, 175, 432, 175, INK)
    for j in range(3):
        rule(ax, 445, 167 + 6 * j, 461, 173, INK, 0.65)
    circle(ax, 461, 173, 2.4, "white", INK, 0.7)
    label(ax, 470, 174, "Assign the closest group", 8.0)
    label(ax, 14, 194, "Repeat for each participant", 8.0, MUTED)
    label(ax, 224, 194, "Standardize on the training set", 8.0, MUTED)
    label(ax, 441, 194, "Compare with the recorded diagnosis", 8.0, MUTED)


def donor_panel(ax, truth, calls):
    heading(ax, "B", "Held-out predictions")
    circle(ax, 501, 218, 3.5, INK, INK)
    label(ax, 510, 218, "Correct", 7.8)
    circle(ax, 563, 218, 3.5, "white", MUTED)
    label(ax, 572, 218, "Incorrect", 7.8)
    label(ax, 605, 264, "Correct", 8.4, INK, True, ha="center")
    label(ax, 13, 264, "Study ID", 8.0, MUTED)
    locations = {}
    left, step = 108, 26.5
    for group in GROUPS:
        sub = truth.loc[truth.truth == group]
        positions = left + step * np.arange(len(sub))
        group_name = "Controls" if group == "Control" else group
        label(ax, np.mean(positions), 241, f"{group_name} ({len(sub)})", 8.8, INK, True, ha="center")
        brace(ax, ax.transData, positions[0] - 12, positions[-1] + 12, 252, -2.6, .6)
        for (idx, r), x in zip(sub.iterrows(), positions):
            locations[idx] = x
            label(ax, x, 264, r["sample"].split("-", 1)[-1], 7.8, MUTED, ha="center")
        left = positions[-1] + step + 12
    for i, (method, title, c) in enumerate(zip(METHODS, NAMES, HUES)):
        y = 282 + i * 24
        layer_key(ax, 13, y, title, c)
        correct = calls[method].eq(truth.truth)
        for idx, okay in correct.items():
            circle(ax, locations[idx], y, 5.0, c if okay else "white", c, 1.0).set_gid(
                "agreement-" + method + "-" + truth.at[idx, "sample"]
            )
        label(ax, 605, y, f"{correct.sum()}/{len(correct)}", 9.5, INK, True, ha="center")


def confusion_panel(ax, scores, matrices):
    heading(ax, "C", "Confusion matrices")
    label(ax, 209, 358, "Recorded ↓     Predicted →", 8.15, INK, True)
    label(ax, 504, 358, "Row (%)", 8.1, INK, True, ha="right")
    key(ax, 516, 350.8, 112, 6)
    for x, pct in zip((516, 572, 628), (0, 50, 100)):
        rule(ax, x, 357, x, 359, INK, .5)
        label(ax, x, 362.6, str(pct), 6.9, ha="center")
    for i, (method, name, c) in enumerate(zip(METHODS, NAMES, HUES)):
        x = 11 + 211 * i
        layer_key(ax, x, 385, name, c, 9.0)
        m = matrices[method]
        x0, y0, dx, dy = x + 52, 408, 44.4, 22
        for col, group in enumerate(GROUPS):
            label(ax, x0 + dx * (col + 0.5), 401, group, 8.2, ha="center")
        for row, group in enumerate(GROUPS):
            label(ax, x0 - 6, y0 + dy * (row + 0.5), group, 8.2, ha="right")
            for col, value in enumerate(m[row]):
                share = value / m[row].sum()
                xx, yy = x0 + col * dx, y0 + row * dy
                fill = HEAT(float(share))
                box(ax, xx, yy, dx, dy, fill, "white", .55)
                label(ax, xx + dx/2, yy + 6.8, value, 8.85, text_color(fill), True, ha="center").set_gid(
                    f"matrix-count-{method}-{row}-{col}"
                )
                label(ax, xx + dx/2, yy + 16.2, f"{share:.1%}", 7.15,
                      text_color(fill), ha="center").set_gid(f"matrix-percent-{method}-{row}-{col}")
        box(ax, x0, y0, 3*dx, 3*dy, "none", INK, .84)
        r = scores.loc["blood_3class", method, "centroid"]
        label(
            ax,
            x + 107,
            486,
            f"Balanced recall {100*r.balanced_recall_all:.1f}%    Macro F1 {100*r.macro_f1_all:.1f}%",
            8.15,
            ha="center",
        )


def probability_panel(ax, bits):
    heading(ax, "D", "Information gain")
    label(ax, 323, 514, "Logistic regression", 8.1, MUTED, ha="right")
    left, scale = 106, 398
    for i, (method, name, c) in enumerate(zip(METHODS, NAMES, HUES)):
        y = 548 + i * 28
        gain = bits.at[method, "gain_bits_per_donor"]
        x = left + scale * gain
        label(ax, 13, y, name, 8.35)
        rule(ax, left, y, x, y, c, 1.9)
        circle(ax, x, y, 3.7, c, INK, 0.45)
        label(ax, x + 8, y, f"{gain:.3f}", 8.0)
    rule(ax, left, 534, left, 618, INK, 0.75)
    rule(ax, left, 618, left + scale * 0.5, 618, INK, 0.75)
    for k in range(6):
        x = left + scale * k / 10
        rule(ax, x, 618, x, 621, INK, 0.55)
        label(ax, x, 627, f"{k/10:g}", 7.6, ha="center")
    label(ax, left + scale * 0.25, 638, "Gain (bits per participant)", 8.1, bold=True, ha="center")


def platform_panel(ax, scores):
    heading(ax, "E", "Paired specimens   ·   Patients (5) + controls (2)")
    for x, fill, word in ((493, "white", "Illumina"), (559, "#676767", "Nanopore")):
        box(ax, x, 527, 8, 5, fill, "black", 0.8)
        label(ax, x + 12, 529.5, word, 7.8)
    pairs = (
        ("Copy number", "illumina_cnv", METHODS[0]),
        ("Substitutions", "illumina_observed_sbs6", METHODS[1]),
        ("Methylation", None, METHODS[2]),
    )
    left, scale = 432, 26
    for i, ((name, illumina, ont), c) in enumerate(zip(pairs, HUES)):
        y = 548 + 28 * i
        label(ax, 343, y, name, 8.2)
        for dy, method, fill in ((-3.7, illumina, "white"), (3.7, ont, c)):
            if method is None:
                label(ax, left + 2, y + dy, "Not assayed", 7.45, MUTED)
                continue
            r = scores.loc["paired_all_controls", method, "centroid"]
            width = scale * r.correct
            box(ax, left, y + dy - 2.75, width, 5.5, fill, "black", 0.9)
            label(ax, left + width + 4, y + dy, f"{int(r.correct)}/{int(r.total)}", 7.75)
    rule(ax, left, 618, left + 7 * scale, 618, "black", 0.95)
    for n in range(8):
        x = left + scale * n
        rule(ax, x, 618, x, 621, "black", 0.85)
        label(ax, x, 627, n, 7.3, ha="center")
    label(ax, left + 3.5 * scale, 638, "Correct classifications", 8.1, bold=True, ha="center")


def depth_panel(ax, paired):
    if not paired:
        return public_cases(ax)
    key, x, y, w = "F", 11, 697, 314
    task = "Paired"
    title = "0.03×  ·  ALL and controls"
    rows = [("Illumina", "Genomic"), ("ONT", "Genomic"), ("ONT", "CpG states"),
            ("ONT", "EB50"), ("ONT", "All layers")]
    subtitle = "Patients (5) + controls (2)   ·   Paired specimens"
    heading(ax, key, title)
    table = pd.read_table(DEPTH)
    selected = table[(table.task == task) & (table.metric == "macro_f1")].set_index(["platform", "model"])
    label(ax, x, y-11, subtitle, 8.25, INK, True)
    label(ax, x+w-2, y-11, "Macro F1 (%)", 8.25, INK, True, ha="right")
    at = lambda v: x + 103 + v*(w-136)/100
    for tick in range(0, 101, 25):
        rule(ax, at(tick), y+1, at(tick), y+108, "#d2dce1", .47)
        label(ax, at(tick), y+118, tick, 7.8, ha="center")
    rule(ax, at(0), y+108, at(100), y+108, INK, .61)
    for j, (platform, model) in enumerate(rows):
        r = selected.loc[(platform, model)]
        assert r.donors == 7 and np.isclose(r.depth, .03)
        name = {"CpG states":"CpG rates", "EB50 + TF":"EB50 + motifs"}.get(model, model)
        title = f"{platform} · {name}"
        c = RUST if platform=="Illumina" else (TEAL if model=="Genomic" else PURPLE)
        yy = y + 10 + 21 * j
        label(ax, x, yy, title, 8.2, INK, model=="EB50")
        rule(ax, at(r.minimum), yy, at(r.maximum), yy, c, 1.25)
        dot = ax.scatter([at(r["mean"])], [yy], s=22, color=c, marker="s" if platform=="Illumina" else "o",
                         edgecolor="white", linewidth=.45, zorder=4)
        dot.set_gid(f"depth-{key}-{j}")
        label(ax, x+w-2, yy, f'{r["mean"]:.1f}', 8.3, c, True, ha="right").set_gid(f"depth-score-{key}-{j}")


def public_cases(ax):
    """Both estimates for each task use the same local test donors."""
    heading(ax, "G", "Adding public leukemia cases at 0.03×")
    scores = pd.read_table(AUGMENT).query("metric == 'macro_f1'").set_index("task")
    series = [("local", "Local", 576, "#a11932", "D"), ("augmented", "Pooled", 619, "#12396f", "o")]
    label(ax, 342, 686, "Local test groups", 8.1, INK, True)
    label(ax, 497, 686, "Macro F1 (%)", 8.1, INK, True, ha="center")
    for _, name, x, col, _ in series:
        label(ax, x, 686, name, 8.2, col, True, ha="center")
    def at(pct):
        return 445 + 2.08*(pct - 50)
    for tick in range(50, 101, 10):
        rule(ax, at(tick), 698, at(tick), 805, "#d2dce1", .47)
        label(ax, at(tick), 816, tick, 7.6, ha="center")
    rule(ax, at(50), 805, at(100), 805, INK, .61)
    groups = pd.read_table(AUGMENT.with_name("augmentation_recall.tsv")).query("training == 'Local'")
    for i, task in enumerate(["ALL vs controls", "AML vs controls", "Leukemia vs controls",
                              "ALL vs AML", "Three classes"]):
        counts = groups[groups.task == task].set_index("truth").donors
        names = {"ALL": "ALL", "AML": "AML", "Leukemia": "Leukemia", "Control": "Ctrl"}
        name = " + ".join(f"{short} ({counts[k]})" for k, short in names.items() if k in counts)
        r = scores.loc[task]
        y = 707 + 21*i
        assert int(counts.sum()) == int(r.donors)
        label(ax, 342, y, name, 7.45 if i == 4 else 8.1, INK, i < 2)
        rule(ax, at(r.local), y, at(r.augmented), y, "#71828b", 1.3)
        for field, _, x, col, marker in series:
            v = r[field]
            ax.scatter([at(v)], [y], s=23, color=col, marker=marker, edgecolor="white", linewidth=.48, zorder=4)
            label(ax, x, y, f"{v:.1f}", 8.45, col, True, ha="center").set_gid(f"depth-score-G-{i}-{field}")


def render():
    truth, calls, scores, matrices, bits = dataset()
    plt.rcParams.update(
        {
            "font.family": FONT,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "oncotracer-supp5",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
    w, h = PAGE
    fig = plt.figure(figsize=(w / 72, h / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
    ax.set_axis_off()
    methods_panel(ax, truth)
    donor_panel(ax, truth, calls)
    confusion_panel(ax, scores, matrices)
    probability_panel(ax, bits)
    platform_panel(ax, scores)
    depth_panel(ax, True)
    depth_panel(ax, False)
    stem = "Supplementary_Figure_5"
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp)
        for suffix in ("pdf", "png", "svg"):
            dest = stage / (stem + "." + suffix)
            fig.savefig(dest, dpi=DPI)
        plt.close(fig)
        panels = [dict(panel=k, box=list(v)) for k, v in BOUNDS.items()]
        inputs = [DEPTH, AUGMENT, AUGMENT.with_name("augmentation_recall.tsv")] + [DATA / f for f in INPUTS] + [
            PAPER / "run_settings/paper_figures" / f
            for f in ("single_layer_diagnosis.py", "single_layer_variants.py", "supplement_style.py")
        ]
        receipt = dict(
            figure="Supp5",
            pages=1,
            overview_panels=panels,
            donors=len(truth),
            coordinate_unit="PDF points from top left",
            size_pt=PAGE,
            png_dpi=DPI,
            script_sha256=sha(Path(__file__)),
            inputs={str(p.relative_to(PAPER)): sha(p) for p in inputs},
            outputs={p.name: sha(p) for p in sorted(stage.glob(stem + ".*"))},
        )
        for name in receipt["outputs"]:
            (stage / name).replace(ROOT / name)
        (stage / "rendering.json").write_text(json.dumps(receipt, indent=2) + "\n")
        (stage / "rendering.json").replace(ROOT / "provenance/rendering.json")


if __name__ == "__main__":
    render()
