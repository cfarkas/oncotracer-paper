"""Lay out a one-page reading copy of the local assay comparisons."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

from supplementary_tables import assay_evidence
ROOT = Path(__file__).resolve().parents[2] / "dossiers/reports"
WIDTH, HEIGHT = 648, 898
INK = "#15191c"
ACCENT = "#11586a"


def table(fig, top, title, columns, rows, *, left=28, width=592, step=16.2):
    """Headings name the population and unit. Align estimates in fixed columns."""

    def label(x, y, s, bold=False, center=False, size=9.2, color=INK):
        fig.text(
            (left + x) / WIDTH,
            1 - (top + y) / HEIGHT,
            str(s),
            fontsize=size,
            va="center",
            ha="center" if center else "left",
            color=color,
            weight="bold" if bold else "normal",
        )

    def rule(y, lw):
        fig.add_artist(
            Line2D(
                [left / WIDTH, (left + width) / WIDTH],
                [1 - (top + y) / HEIGHT] * 2,
                c=INK,
                lw=lw,
                transform=fig.transFigure,
            )
        )

    label(0, 0, title, True, size=11, color=ACCENT)
    rule(12, 0.9)
    for j, (x, heading) in enumerate(columns):
        label(x, 23, heading, True, j > 0, size=8.9)
    rule(34, 0.5)
    for i, row in enumerate(rows):
        assert len(row) == len(columns)
        for j, ((x, _), v) in enumerate(zip(columns, row)):
            label(x, 34 + (i + 0.5) * step, v, center=j > 0)
    rule(34 + len(rows) * step, 0.85)


def main():
    df = assay_evidence()

    def subset(kind):
        return df.loc[df.record_type == kind]

    def primary(part):
        return part[
            (part.sensitivity == "Original")
            & (
                ((part.platform == "ONT") & (part.model == "All ONT layers"))
                | ((part.platform == "Illumina") & (part.model == "CNV + variants"))
            )
        ]

    def bits(v):
        return f"{v:+.3f}".replace("-", "−") if pd.notna(v) else "No cases"

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    fig.text(
        28 / WIDTH,
        1 - 24 / HEIGHT,
        "Leukemia classification by platform",
        fontsize=13.3,
        weight="bold",
        color=INK,
    )
    cohort = subset("cellular_cohort_membership")
    counts = []
    for label, rows in [
        ("Matched specimen", cohort[cohort.relationship == "Matched specimen"]),
        ("Same donor, separate blood draws", cohort[cohort.relationship == "Same donor, different draws"]),
        (
            "Platform-exclusive leukemia",
            cohort[(cohort.relationship == "Platform-exclusive donor") & (cohort.truth == "Leukemia")],
        ),
        (
            "Platform-exclusive controls",
            cohort[(cohort.relationship == "Platform-exclusive donor") & (cohort.truth == "Control")],
        ),
    ]:
        counts.append(
            [label, rows.donor.nunique(), sum(rows.platform == "ONT"), sum(rows.platform == "Illumina")]
        )
    assert sum(r[1] for r in counts) == 18
    table(
        fig,
        49,
        "Cellular specimens",
        [(0, "Relationship"), (295, "Donors"), (425, "Nanopore"), (544, "Illumina")],
        counts,
    )
    pred = primary(subset("fixed_donor_prediction"))
    assert pred.donor.nunique() == 11
    rows = []
    for donor, g in pred.sort_values(["truth", "donor"], ascending=[False, True]).groupby(
        "donor", sort=False
    ):
        v = g.set_index("platform").p_true
        label = "Separate draws" if len(g) == 2 else g.specimen.iloc[0]
        rows.append(
            [
                donor,
                g.group.iloc[0],
                label,
                *[f"{v[c]:.1%}" if c in v else "—" for c in ["ONT", "Illumina"]],
            ]
        )
    table(
        fig,
        173,
        "Probability assigned to the recorded class in 11 held-out donors",
        [(0, "Donor"), (130, "Group"), (282, "Specimen"), (425, "Nanopore"), (544, "Illumina")],
        rows,
    )
    cv = subset("multimodal_cross_validation").set_index(["cohort", "platform", "model"])
    scores = primary(subset("fixed_assay_score")).set_index(["subset", "platform"])
    rows = [
        [
            "Matched specimens, cross-validation",
            bits(cv.at[("Paired", "ONT", "All ONT layers"), "gain_over_uniform_bits"]),
            bits(cv.at[("Paired", "Illumina", "CNV + variants"), "gain_over_uniform_bits"]),
        ]
    ]
    for key, name in [
        ("All additional specimens", "All test specimens"),
        ("Common peripheral-blood groups", "Peripheral blood, AML and controls"),
        ("Platform-exclusive donors", "Platform-exclusive donors"),
    ]:
        rows.append([name, *[bits(scores.at[(key, p), "gain_bits"]) for p in ("ONT", "Illumina")]])
    table(
        fig,
        411,
        "Class-balanced gain over equal probabilities (bits)",
        [(0, "Cohort"), (425, "Nanopore"), (544, "Illumina")],
        rows,
    )
    rows = []
    for r in (
        subset("exact_platform_comparison")
        .sort_values(["contrast", "sensitivity"], ascending=[False, True])
        .itertuples()
    ):
        rows.append(
            [
                "Controls" if r.contrast == "Unpaired controls" else "AML and controls",
                r.sensitivity,
                bits(r.ont_minus_illumina_gain_bits),
                f"{r.extreme:.0f}/{r.assignments:.0f}",
                f"{r.p_two_sided:.3f}",
            ]
        )
    table(
        fig,
        536,
        "Peripheral blood, two-sided exact tests",
        [
            (0, "Comparison"),
            (172, "Input range"),
            (323, "Nanopore − Illumina (bits)"),
            (466, "Extreme / total"),
            (562, "P"),
        ],
        rows,
    )
    rows = []
    for key, label in [
        ("CNV + variants", "Copy number + variants"),
        ("Genomics + 5mC/5hmC", "Add 5mC and 5hmC"),
        ("All ONT layers", "Add EB50 cell fractions"),
    ]:
        rows.append([label, f'{cv.at[("ONT blood and marrow","ONT",key),"balanced_accuracy"]:.1%}'])
    table(
        fig,
        662,
        "Nanopore, three classes (n=16)",
        [(0, "Cumulative inputs"), (223, "Balanced accuracy")],
        rows,
        width=278,
    )
    effects = subset("input_contribution").set_index("input").input_gain_bits
    rows = [
        [label, bits(effects[k])]
        for k, label in [
            ("CNV", "Copy number"),
            ("Variants", "Substitutions"),
            ("5mC", "5mC"),
            ("5hmC", "5hmC"),
            ("Cell fractions", "EB50 cell fractions"),
        ]
    ]
    table(
        fig,
        662,
        "Contribution to the full model",
        [(0, "Input"), (212, "Gain (bits)")],
        rows,
        left=343,
        width=277,
    )
    notes = [
        "The binary models distinguish leukemia from controls. Both use copy number and variants. Nanopore also",
        "uses CpG modification rates and EB50 fractions. Dashes indicate an unavailable assay. One AML donor",
        "provided different blood draws for the two platforms. Training-range estimates limit inputs to the fitted range.",
        "The three-class analysis separates acute lymphoblastic leukemia, acute myeloid leukemia (AML) and controls.",
        "Input gain equals the increase in class-balanced log loss when the model omits that input. The CSV includes",
        "all predictions, additional models, modification measurements and exact tests.",
    ]
    for i, s in enumerate(notes):
        fig.text(28 / WIDTH, 1 - (804 + i * 13) / HEIGHT, s, fontsize=8.8, color=INK)
    fig.savefig(
        ROOT / "platform_comparison.pdf", metadata={"Title": "Platform comparison", "CreationDate": None}
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
