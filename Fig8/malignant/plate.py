"""Editable vector graphics for the composition-adjusted factor analysis."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.patches import Circle, Ellipse, Rectangle
from scipy.stats import gaussian_kde

FIG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FIG / "composition"))
sys.path[:0] = [str(FIG / "scripts"), str(FIG.parent / "Fig5/scripts")]
from paper_panels import Page
from matplotlib.lines import Line2D
from results import read, contrast_data, STUDIES, PUBLIC, DEST

INK = "#14191d"
GRID = "#e1e6e9"
from model import cell, arrow, helix, blend

BLUE = "#49629d"
RED = "#bd4a37"
GREEN = "#4d9c65"
PLUM = "#643c87"
TEAL = "#007d79"
OCHRE = "#b15d16"
SLATE = "#627386"

# Coordinates in design units. The print scale also controls type and stroke widths.
BASE_WIDTH = 1200
WIDTH = 1320
POINTS_PER_UNIT = 1.5
# Keep the original 361.8 pt schematic. The panels below it have fixed heights.
HEATMAP_TOP = 361.8 / POINTS_PER_UNIT
VIOLIN_TOP = HEATMAP_TOP + 646
LOWER_TOP = VIOLIN_TOP + 320
MARKER_TOP = LOWER_TOP + 246
METRICS_TOP = MARKER_TOP + 356
HEIGHT = METRICS_TOP + 168
TILES = dict(
    A=(0, 0, WIDTH, HEATMAP_TOP),
    B=(0, HEATMAP_TOP, WIDTH, VIOLIN_TOP),
    C=(0, VIOLIN_TOP, WIDTH, LOWER_TOP),
    D=(0, LOWER_TOP, 592, HEIGHT),
    E=(592, LOWER_TOP, WIDTH, MARKER_TOP),
    F=(592, MARKER_TOP, 1004, METRICS_TOP),
    G=(1004, MARKER_TOP, WIDTH, METRICS_TOP),
    H=(592, METRICS_TOP, WIDTH, HEIGHT),
)
TESTS = pd.read_table(DEST / "panel_tests.tsv")
DIVERGE = mpl.colors.LinearSegmentedColormap.from_list(
    "methylation", ["#302a72", "#6684bf", "#fcfcfa", "#ec8976", "#a31720"], 257
)


def test(panel, endpoint=None, study=None):
    selected = TESTS[TESTS.panel.eq(panel)]
    if endpoint is not None:
        selected = selected[selected.endpoint == endpoint]
    if study is not None:
        selected = selected[selected.study == study]
    (row,) = selected.itertuples()
    return row


def annotation(row):
    v = row.p if pd.isna(row.q) else row.q
    prefix = "P" if pd.isna(row.q) else "q"
    value = " < 0.0001" if v < 0.0001 else f" = {v:.4f}" if v < 0.01 else f" = {v:.3f}"
    return prefix + value + "  " + row.symbol


class Sheet(Page):
    W = WIDTH

    def __init__(self, only=False):
        h = TILES["A"][3] - TILES["A"][1]
        Page.__init__(
            self,
            8,
            h if only else TILES["D"][3],
            {"A": TILES["A"]} if only else TILES,
        )
        self.SCALE = POINTS_PER_UNIT
        self.fig.set_size_inches(self.W * self.SCALE / 72, self.H * self.SCALE / 72)
        # An isolated rebuild must write beside its own inputs, even with shared drawing code.
        self.folder = FIG
        self.s = self.SCALE
        mpl.rcParams.update(
            {
                "font.family": "Liberation Sans",
                "font.size": 11.6 * self.s,
                "axes.linewidth": self.s,
                "text.color": INK,
                "axes.labelcolor": INK,
                "axes.edgecolor": INK,
                "svg.hashsalt": "mixture-methylation",
                "xtick.labelsize": 11.8 * self.s,
                "ytick.labelsize": 11.8 * self.s,
                "axes.labelsize": 12.4 * self.s,
                "pdf.fonttype": 42,
            }
        )
        for key, (x, y, r, b) in self.TILES.items():
            self.panel(key)

    def rule(self, x, r, y, c="#acbec8", lw=0.82):
        self.fig.add_artist(
            Line2D(
                [x / self.W, r / self.W],
                [1 - y / self.H] * 2,
                transform=self.fig.transFigure,
                lw=lw * self.s,
                c=c,
            )
        )

    def txt(self, x, y, t, size=11.8, b=False, col=INK, **kw):
        return self.label(x, y, t, size, "bold" if b else "normal", col, "center", **kw)

    def plot(self, x, y, w, h):
        ax = self.axes(x, y, w, h)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=3 * self.s, width=0.78 * self.s)
        return ax

    def swatch(self, x, y, t, c, m="o", s=11.7):
        self.fig.add_artist(
            Line2D(
                [x / self.W],
                [1 - y / self.H],
                marker=m,
                ms=self.s * 7,
                markeredgewidth=0,
                markerfacecolor=c,
                transform=self.fig.transFigure,
            )
        )
        self.label(x + 9, y, t, s, "normal", INK)

    def canvas(self, x, y, w, h):
        ax = self.axes(x, y, w, h)
        ax.set(xlim=(0, w), ylim=(h, 0))
        ax.set_axis_off()
        return ax


def beeswarm(val, dy, max_x):
    """Separate coincident points along the category axis. Keep measurements unchanged."""
    occupied = []
    offsets = np.zeros(len(val))
    for i in np.argsort(val, kind="stable"):
        for shift in (
            np.r_[0, np.array([[k, -k] for k in range(1, 22)]).ravel()] * max_x
        ):
            if all(
                ((val[i] - level) / dy) ** 2 + ((shift - v) / max_x) ** 2 >= 0.999
                for level, v in occupied
            ):
                occupied.append((val[i], shift))
                offsets[i] = shift
                break
    return offsets


def signed(value):
    return f"{value:+.2f}".replace("-", "−")


def schematic(f):
    from matplotlib.patches import FancyBboxPatch, Polygon

    # Center the four drawings as a unit to preserve the geometry of the cells.
    offset = (f.W - BASE_WIDTH) / 2
    # Lift the drawings into the gap below the titles, keeping the cells round.
    rise = 8
    ax = f.canvas(offset, 0, BASE_WIDTH, HEATMAP_TOP)
    ax.set_ylim(HEATMAP_TOP + rise, rise)
    heading, detail, source = 184, 204, 224
    for x, title in [
        (128, "Blood and bone marrow"),
        (424, "Cell composition"),
        (742, "Factor binding regions"),
        (1048, "EBF1  ·  B-ALL minus AML"),
    ]:
        f.txt(offset + x, 20, title, 16, True)
    # A blood collection tube, mixed cell population and native DNA passing through a pore.
    ax.add_patch(
        FancyBboxPatch(
            (29, 58),
            34,
            106,
            boxstyle="round,pad=0,rounding_size=16",
            ec="#557787",
            fc="#edf6f9",
            lw=1.45,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (32, 91),
            28,
            70,
            boxstyle="round,pad=0,rounding_size=14",
            ec="none",
            fc="#bf4843",
        )
    )
    ax.add_patch(Rectangle((32, 93), 28, 20, fc="#bf4843", ec="none"))
    ax.add_patch(Ellipse((46, 93), 28, 6, fc="#9e2c3a", ec="#962938", lw=0.5))
    ax.add_patch(Rectangle((36, 71), 3, 77, facecolor="white", alpha=0.51))
    ax.add_patch(
        FancyBboxPatch(
            (24, 49),
            44,
            21,
            boxstyle="round,pad=0,rounding_size=4",
            ec="#594071",
            fc="#8c67a3",
            lw=1.45,
        )
    )
    for x in range(28, 67, 5):
        ax.plot([x, x], [53, 66], color="#bca3cc", lw=1.5)
    for u, v, r, k in [
        (98, 77, 18, 3),
        (134, 63, 14, 0),
        (122, 105, 19, 1),
        (91, 127, 14, 2),
        (126, 149, 15, 3),
    ]:
        cell(ax, u, v, r, k, u)
    arrow(ax, (153, 107), (175, 107))
    # Native strand through the nanopore and lipid membrane.
    for x in list(range(179, 199, 6)) + list(range(228, 249, 6)):
        ax.plot([x, x], [94, 110], lw=2.1, c="#e6bc79")
        for v in (92, 112):
            ax.add_patch(Circle((x, v), 3.05, fc="#e5b556", ec="#c8993d", lw=0.4))
    for side in [-1, 1]:
        points = np.array(
            [(6, 88), (16, 77), (26, 78), (24, 90), (15, 97), (11, 120), (6, 120)]
        )
        ax.add_patch(
            Polygon(
                np.c_[213 + side * points[:, 0], points[:, 1]],
                fc="#76adbe",
                ec="#387889",
                lw=1,
            )
        )
    y = np.linspace(49, 164, 150)
    x = 213 + np.sin((y - 99) / 11) * np.minimum(14, abs(y - 101) * 0.28)
    ax.plot(x, y, color=TEAL, lw=2.4)
    for j in (15, 34, 97, 121):
        ax.add_patch(
            Circle((x[j], y[j]), 3.7, fc=PLUM if j != 34 else "white", ec=PLUM, lw=1)
        )
    f.txt(offset + 137, heading, "Native nanopore reads", 14.1, True)
    f.txt(offset + 137, detail, "5mC + 5hmC at CpGs", 13.1)
    f.txt(offset + 137, source, "52 profiles in two cohorts", 12.6)
    arrow(ax, (256, 109), (293, 109))
    # Reference panel and per-sample fractions.
    for k, (y, c) in enumerate(
        zip([59, 94, 129, 164], ["#5871ae", "#ce705f", "#438f87", "#c69739"])
    ):
        cell(ax, 320, y, 13.5, k, 19 + k)
        ax.plot([342, 440], [y, y], color="#616e78", lw=1.1)
        for j in range(7):
            xx = 348 + j * 14
            ax.add_patch(
                Circle(
                    (xx, y),
                    4.6,
                    fc=(
                        c
                        if "1010110011110100010110101011"[7 * k + j] == "1"
                        else "white"
                    ),
                    ec=c,
                    lw=1.15,
                )
            )
    arrow(ax, (450, 109), (478, 109))
    y = 48
    for height, c in zip(
        [32, 49, 19, 24], ["#5871ae", "#ce705f", "#438f87", "#c69739"]
    ):
        ax.add_patch(Rectangle((488, y), 47, height, fc=c, ec="white", lw=1.3))
        y += height
    f.txt(offset + 416, heading, "17 reference cell states", 14.1, True)
    f.txt(offset + 416, detail, "EB50 estimates their DNA fractions", 12.7)
    f.txt(offset + 416, source, "from 9,496 marker regions", 12.7)
    arrow(ax, (553, 109), (587, 109))
    # Matched 1 kb bins, separated by 5 kb. Profiles are illustrative.
    centers = [633, 741, 849]
    for i, x in enumerate(centers):
        c = [SLATE, TEAL, SLATE][i]
        f.txt(offset + x, 58 - rise, ["Flank", "Site", "Flank"][i], 13.5, True, c)
        ax.add_patch(
            Rectangle((x - 32, 76), 64, 94, ec="none", fc=blend(c, "white", 0.88))
        )
    for y, pat, c in [(103, "111010001111", PLUM), (149, "111011101101", TEAL)]:
        ax.plot([598, 884], [y, y], lw=1.45, color=c)
        for k, x in enumerate(centers):
            for j in range(4):
                xx = x - 22 + j * 14.5
                ax.plot([xx, xx], [y, y - 8], c=c, lw=0.9)
                ax.add_patch(
                    Circle(
                        (xx, y - 11),
                        4.5,
                        fc=c if pat[k * 4 + j] == "1" else "white",
                        ec=c,
                        lw=1.1,
                    )
                )
    f.txt(offset + 741, heading, "Site minus flanking DNA", 14.1, True)
    f.txt(offset + 741, detail, "Measured in reads", 12.9, True, PLUM)
    f.txt(offset + 741, source, "Expected from cell mixture", 12.9, True, TEAL)
    arrow(ax, (892, 109), (919, 109))
    # The three spans share an origin and a scale, and are the actual EBF1 contrast.
    measured = test("B", "EBF1 Observed").estimate
    residual = test("B", "EBF1 Residual").estimate
    for y, title, value, c in [
        (63, "Measured", measured, PLUM),
        (106, "Expected", measured - residual, TEAL),
        (149, "Residual", residual, INK),
    ]:
        f.label(offset + 935, y - rise, title, 12.8, "bold", c)
        ax.add_patch(Rectangle((1140 + value * 28, y - 7), -value * 28, 14, fc=c))
        f.label(offset + 1187, y - rise, signed(value), 12.4, "bold", c, "right")
    ax.plot([1140, 1140], [44, 166], color=INK, lw=0.9)
    f.txt(offset + 1056, heading, "Residual = measured − expected", 14.1, True)
    f.txt(
        offset + 1056,
        detail,
        f"{signed(measured)} − ({signed(measured - residual)}) = {signed(residual)}",
        13.8,
        True,
    )
    f.txt(offset + 1056, source, "GSE280090  ·  percentage points", 12.7)


def ramp(f, x, y, width, cmap, values, labels):
    axis = f.axes(x, y, width, 9)
    axis.imshow(np.linspace(*values, 256)[None, :], cmap=cmap, aspect="auto")
    axis.set_axis_off()
    for xx, label in zip(np.linspace(x, x + width, len(labels)), labels):
        f.txt(xx, y + 19, label, 11.5)


def heatmaps(f, data):
    top = TILES["B"][1]
    half = f.W / 2
    f.txt(half / 2, top + 17, "Measured  ·  site minus flanks", 16, True)
    f.txt(1.5 * half, top + 17, "Residual  ·  measured minus expected", 16, True)
    colors = {"AML": RED, "ALL": BLUE, "Control": GREEN}
    sources = {PUBLIC: "#425570", STUDIES[0]: "#e4aa45"}
    f.swatch(47, top + 49, "GSE280090 (36)", sources[PUBLIC], "s", 12.6)
    f.swatch(178, top + 49, "This Study (16)", sources[STUDIES[0]], "s", 12.6)
    f.txt(half - 129, top + 49, "Difference from study row mean (pp)", 12.6)
    ramp(f, half - 2, top + 40, 130, DIVERGE, (-5, 5), ["−5", "0", "+5"])
    f.txt(f.W - 219, top + 49, "Δ  B-ALL minus AML in GSE280090 (pp)", 12.8)
    factors = data.factor.unique()
    units = data[data.row == 1].sort_values("column")
    groups = units.diagnosis.value_counts(sort=False)
    assert groups.to_dict() == {"AML": 28, "ALL": 17, "Control": 7}
    assert units.diagnosis.tolist() == ["AML"] * 28 + ["ALL"] * 17 + ["Control"] * 7
    w = half - 163
    height = TILES["B"][3] - top - 130
    for x, kind in [(80, "Observed"), (half + 80, "Residual")]:
        # Each heatmap and both annotation strips share a single column index.
        mat = data.pivot(
            index="row", columns="column", values=kind.lower() + "_centered"
        )
        assert list(mat.columns) == units.column.tolist() and mat.notna().all().all()
        ax = f.axes(x, top + 112, w, height)
        ax.set_axis_off()
        ax.imshow(
            mat, cmap=DIVERGE, vmin=-5, vmax=5, aspect="auto", interpolation="none"
        )
        offset = 0
        for group, n in groups.items():
            label = "Ctrl" if group == "Control" else group
            f.txt(
                x + (offset + n / 2) * w / len(units),
                top + 73,
                f"{label} ({n})",
                12.3,
                True,
            )
            offset += n
        for tag, y, keys, palette in [
            ("Diagnosis", 83, units.diagnosis, colors),
            ("Study", 97, units.study, sources),
        ]:
            strip = f.axes(x, top + y, w, 10)
            f.label(x - 6, top + y + 5, tag, 11.9, "bold", INK, "right")
            strip.imshow(
                [[mpl.colors.to_rgb(palette[k]) for k in keys]],
                aspect="auto",
                interpolation="none",
            )
            strip.set_axis_off()
            for cut in groups.cumsum().iloc[:-1]:
                strip.axvline(cut - 0.5, c="white", lw=1.45 * f.s)
        for cut in groups.cumsum().iloc[:-1]:
            ax.axvline(cut - 0.5, c="white", lw=1.45 * f.s)
        f.txt(x + w + 25, top + 99, "Δ", 12.4, True)
        for i, factor in enumerate(factors):
            y = top + 112 + (i + 0.5) * height / len(factors)
            f.label(x - 6, y, factor, 12.5, "normal", INK, "right")
            sig = TESTS[(TESTS.panel == "B") & (TESTS.endpoint == factor + " " + kind)]
            if len(sig):
                t = sig.iloc[0]
                f.label(x + w + 39, y, signed(t.estimate), 12.2, "bold", INK, "right")
                f.label(x + w + 43, y + 1, t.symbol, 12.4, "bold")


def violins(f, shared, data):
    top = TILES["C"][1]
    f.label(
        44,
        top + 18,
        "Residuals at the eight shared factors",
        17.5,
        "bold",
    )
    extra = f.W - BASE_WIDTH
    f.label(444 + extra / 2, top + 18, PUBLIC, 14.5, "bold")
    f.swatch(554 + extra / 2, top + 18, "B-ALL (11)", BLUE, s=13.8)
    f.swatch(659 + extra / 2, top + 18, "AML (25)", RED, s=13.8)
    f.label(760 + extra, top + 18, "This Study", 14.5, "bold")
    f.swatch(865 + extra, top + 18, "ALL (3)", BLUE, "D", s=13.8)
    f.swatch(951 + extra, top + 18, "AML (3)", RED, "D", s=13.8)
    f.fig.add_artist(
        Line2D(
            [(1060 + extra) / f.W],
            [1 - (top + 18) / f.H],
            marker="D",
            ms=f.s * 7.5,
            markeredgecolor=BLUE,
            markerfacecolor="white",
            transform=f.fig.transFigure,
        )
    )
    f.label(1071 + extra, top + 18, "Mixed ALL (3)", 13.8)
    # Keep the labels at full size and leave room for the factor names.
    height = TILES["C"][3] - top - 102
    width = f.W - 84
    ax = f.plot(66, top + 63, width, height)
    ax.set(
        xlim=(-0.5, len(shared) - 0.5),
        ylim=(-10, 5),
        yticks=np.arange(-10, 5, 2),
        xticks=np.arange(len(shared)),
        xticklabels=shared,
    )
    # Convert marker spacing to residual units so moving the panel edge preserves separation.
    units_per_point = (ax.get_ylim()[1] - ax.get_ylim()[0]) / height
    ax.axhline(0, color=SLATE, lw=0.8 * f.s, ls="--")
    ax.set_ylabel("Measured minus expected (pp)", fontsize=15.1 * f.s)
    ax.tick_params(axis="y", labelsize=14.0 * f.s)
    ax.tick_params(axis="x", length=0, pad=9 * f.s, labelsize=17.0 * f.s)
    for label in ax.get_xticklabels():
        label.set_fontweight("bold")
    for j, gene in enumerate(shared):
        part = data[data.factor == gene]
        t = test("C", gene + " Residual")
        f.txt(66 + width * (j + 0.5) / len(shared), top + 45, annotation(t), 14.0, True)
        if j:
            ax.axvline(j - 0.5, c=GRID, lw=0.8 * f.s)
        for diagnosis, x, c in [("ALL", j - 0.208, BLUE), ("AML", j + 0.208, RED)]:
            vals = part[
                (part.study == PUBLIC) & (part.diagnosis == diagnosis)
            ].residual.to_numpy()
            u = np.linspace(vals.min(), vals.max(), 160)
            kde = gaussian_kde(vals)(u)
            d = 0.16 * kde / kde.max()
            ax.fill_betweenx(
                u,
                x - d,
                x + d,
                fc=blend(c, "white", 0.78),
                ec=c,
                lw=0.86 * f.s,
                zorder=2,
            )
            ax.scatter(
                x + beeswarm(vals, 5.4 * units_per_point, 0.036),
                vals,
                c=c,
                s=(4.9 * f.s) ** 2,
                lw=0.45 * f.s,
                ec="white",
                zorder=3,
            )
            ax.plot(
                [x - 0.1, x + 0.1],
                [np.median(vals)] * 2,
                color=INK,
                lw=1.48 * f.s,
                zorder=4,
            )
            local = part[(part.study == STUDIES[0]) & (part.diagnosis == diagnosis)]
            y = local.residual.to_numpy()
            mix = local.tissue.eq("Mixed").to_numpy()
            ax.scatter(
                x + 0.134 + beeswarm(y, 9 * units_per_point, 0.057),
                y,
                fc=[("white" if m else c) for m in mix],
                marker="D",
                s=(6.7 * f.s) ** 2,
                lw=0.9 * f.s,
                ec=c,
                zorder=5,
            )


# Keep the marker heatmap and sample summaries in the same order.
# The row breaks separate broad reference classes, not inferred tumor lineages.
FAMILIES = [
    ("Myeloid", ["Neutrophil", "Monocyte", "Eosinophil", "Basophil", "Megakaryocyte"]),
    (
        "Precursors",
        [
            "HSC/MPP",
            "Myeloid progenitor",
            "Erythroid progenitor",
            "Lymphoid progenitor",
        ],
    ),
    (
        "Lymphoid",
        [
            "Naive B cell",
            "Memory B cell",
            "NK cell",
            "Naive CD4 T cell",
            "Memory CD4 T cell",
            "Naive CD8 T cell",
            "Memory CD8 T cell",
            "Regulatory T cell",
        ],
    ),
]
STATE_ORDER = [name for _, group in FAMILIES for name in group]
BREAKS = np.cumsum([len(group) for _, group in FAMILIES])
GROUPS = [("AML", "AML", RED), ("ALL", "ALL", BLUE), ("Control", "Controls", GREEN)]
PALETTE = {k: c for k, _, c in GROUPS}
SIGNAL = mpl.colors.LinearSegmentedColormap.from_list(
    "modified",
    ["#243d80", "#628bc1", "#b3d4df", "#fcf7ee", "#f7bd8b", "#d96249", "#8b163b"],
    257,
)


def diameter(count):
    return 3.0 + 3.2 * np.log10(np.maximum(count, 1))


def circle(f, x, y, size, filled=True):
    f.fig.add_artist(
        Line2D(
            [x / f.W],
            [1 - y / f.H],
            marker="o",
            ms=size * f.s,
            mfc="#607380" if filled else "white",
            mec=INK,
            mew=0 if filled else f.s,
            transform=f.fig.transFigure,
        )
    )


def states(f, samples):
    top = TILES["D"][1]
    y = top + 124
    footer = TILES["D"][3] - 84
    height = footer - y - 80
    row_height = height / len(STATE_ORDER)
    signal = read("marker_signal")
    f.label(
        42,
        top + 18,
        "Mean CpG modification at EB50 markers",
        15.4,
        "bold",
    )
    f.txt(514, top + 18, "This Study", 13.2, True)
    f.rule(14, 578, top + 34, TEAL, 1.4)
    f.label(14, top + 54, "Modification (%)", 12.4, "bold")
    ramp(f, 122, top + 46, 134, SIGNAL, (0, 100), ["0", "25", "50", "75", "100"])
    f.label(280, top + 54, "CpGs measured", 12.2, "bold")
    for x, count in [(385, 10), (426, 100), (479, 1000), (538, 10000)]:
        circle(f, x, top + 54, diameter(count))
        f.label(x + 10, top + 54, f"{count:,}", 11.2)
    circle(f, 24, top + 89, 18, False)
    f.label(41, top + 89, "Top 3 EB50 shares", 11.7, "bold")
    f.label(14, y - 10, "Reference cell type", 12.3, "bold")
    for i, state in enumerate(STATE_ORDER):
        f.label(14, y + (i + 0.5) * row_height, state.replace("Naive", "Naïve"), 12.5)
    width = 25.5
    for g, (code, label, color) in enumerate(GROUPS):
        people = samples[samples.diagnosis == code]
        x = 153 + (people.column.min() - 1) * width + 8 * g
        w = width * len(people)
        f.txt(x + w / 2, y - 26, f"{label} ({len(people)})", 13, True, color)
        f.rule(x, x + w, y - 11, color, 2)
        axis = f.canvas(x, y, w, height)
        view = signal[signal.unit.isin(people.unit)]
        dx = (view.column.to_numpy() - people.column.min() + 0.5) * width
        dy = (pd.Index(STATE_ORDER).get_indexer(view.state) + 0.5) * row_height
        axis.scatter(
            dx,
            dy,
            c=view.modified_pct.to_numpy(),
            s=(diameter(view.covered.to_numpy()) * f.s) ** 2,
            cmap=SIGNAL,
            vmin=0,
            vmax=100,
            edgecolors="#818e99",
            linewidths=0.36 * f.s,
        )
        ring = view.top_three.to_numpy()
        axis.scatter(
            dx[ring],
            dy[ring],
            facecolors="none",
            edgecolors=INK,
            s=(19.5 * f.s) ** 2,
            linewidths=1.1 * f.s,
        )
        for j, person in enumerate(people.itertuples()):
            f.label(
                x + width * (j + 0.5),
                y + height + 8,
                person.sample,
                12,
                "normal",
                INK,
                "right",
                rotation=60,
                rotation_mode="anchor",
            )
    for i in range(1, len(STATE_ORDER)):
        f.fig.add_artist(
            Line2D(
                [13 / f.W, 578 / f.W],
                [1 - (y + i * row_height) / f.H] * 2,
                color=SLATE if i in BREAKS else "#91a0a5",
                lw=(1.0 if i in BREAKS else 0.68) * f.s,
                ls=(0, (8, 4)),
                transform=f.fig.transFigure,
            )
        )
    f.rule(13, 578, y + height, SLATE, 0.65)

    # Show estimates for the same two marker sets in all three analyses.
    rows = read("context_tests").query("endpoint=='EB50 markers'")
    hits = rows[(rows.study == "Combined") & (rows.q < 0.05)].sort_values(
        "all_minus_aml_pp"
    )
    assert len(hits) == 2
    f.rule(14, 578, footer, SLATE, 0.8)
    f.label(14, footer + 16, "ALL − AML (pp)", 12.8, "bold")
    for j, name in enumerate(hits.feature):
        f.label(
            14, footer + 40 + 24 * j, name.replace("Naive", "Naïve") + " markers", 12.5
        )
    for x, study in [(234, "This Study"), (377, "GSE280090"), (517, "Combined")]:
        f.txt(x, footer + 16, study, 12.8, True)
        for j, name in enumerate(hits.feature):
            r = rows[(rows.study == study) & (rows.feature == name)].iloc[0]
            stars = "  " + test("D", name, study).symbol if r.q < 0.05 else ""
            f.txt(
                x,
                footer + 40 + 24 * j,
                signed(r.all_minus_aml_pp) + stars,
                12.7,
                bool(stars),
            )


def learning_curves(f, top):
    curves = read("subtype_curves")
    width = 148 + (f.W - BASE_WIDTH) / 2
    f.txt(791 + width / 2, top + 49, "Five-fold cross-validation", 12.9, True)
    ax = f.plot(791, top + 82, width, TILES["E"][3] - top - 130)
    ax.grid(axis="y", color=GRID, lw=0.65 * f.s)
    for key, label, color, style, marker in [
        ("training", "Training", TEAL, "-", "o"),
        ("held_out", "Held out", PLUM, "--", "D"),
    ]:
        folds = curves.pivot(index="epoch", columns="fold", values=key)
        y = folds.mean(axis=1).to_numpy()
        sd = folds.std(axis=1).to_numpy()
        ax.fill_between(folds.index, y - sd, y + sd, color=color, lw=0, alpha=0.13)
        ax.plot(
            folds.index,
            y,
            color=color,
            ls=style,
            lw=1.6 * f.s,
            marker=marker,
            markevery=10,
            ms=4.4 * f.s,
            mec="white",
            mew=0.5 * f.s,
            label=label,
        )
    ax.set(
        xlim=(-0.6, 40.6),
        ylim=(0, 0.82),
        xticks=[0, 10, 20, 30, 40],
        yticks=[0, 0.2, 0.4, 0.6, 0.8],
    )
    ax.tick_params(labelsize=10.6 * f.s, pad=2 * f.s)
    ax.set_ylabel("Balanced log loss", labelpad=3 * f.s, fontsize=11.3 * f.s)
    ax.set_xlabel("Training epoch", labelpad=2 * f.s, fontsize=11.4 * f.s)
    ax.legend(
        frameon=False,
        ncol=2,
        bbox_to_anchor=(0.5, 1.13),
        loc="upper center",
        fontsize=10.7 * f.s,
        handlelength=1.55,
        columnspacing=1,
        handletextpad=0.35,
        borderaxespad=0,
    )


def prediction_scores(f, top, cases, metric):
    width = 144 + (f.W - BASE_WIDTH) / 2
    left = f.W - width - 22
    center = left + width / 2
    f.txt(center - 30, top + 49, "Study predictions", 12.9, True)
    f.txt(
        center - 30,
        top + 66,
        f"{metric.correct:.0f}/{metric.n:.0f} correct   ·   95% CI {metric.ci_low:.1%}–{metric.ci_high:.0%}",
        11,
    )
    starts = read("subtype_starts").set_index("sample")
    ax = f.plot(left, top + 77, width, TILES["E"][3] - top - 122)
    ax.spines["left"].set_visible(False)
    ax.axvline(0.5, ls=(0, (3, 3)), color=INK, lw=0.86 * f.s)
    for i, t in enumerate(cases.itertuples()):
        color = PALETTE[t.diagnosis]
        scores = starts.loc[t.sample]
        ax.hlines(i, 0, 1, color=GRID, lw=0.7 * f.s, zorder=0)
        ax.hlines(i, scores.min(), scores.max(), color=color, lw=1.55 * f.s)
        ax.scatter(
            t.score,
            i,
            s=(6.5 * f.s) ** 2,
            marker="o" if t.diagnosis == "AML" else "D",
            color=color,
            ec="white",
            lw=0.66 * f.s,
            zorder=3,
        )
    ax.set(
        yticks=np.arange(len(cases)),
        yticklabels=cases["sample"].tolist(),
        xlim=(0, 1),
        ylim=(8.65, -0.65),
        xticks=[0, 0.25, 0.5, 0.75, 1],
        xticklabels=["0", "0.25", "0.5", "0.75", "1"],
    )
    ax.tick_params(axis="y", length=0, labelsize=10.6 * f.s)
    ax.tick_params(axis="x", labelsize=10.5 * f.s, pad=1.4 * f.s)
    f.swatch(left - 16, TILES["E"][3] - 19, "AML", RED, "o", 10.9)
    f.txt(center, TILES["E"][3] - 19, "ALL score", 11.4)
    f.swatch(f.W - 47, TILES["E"][3] - 19, "ALL", BLUE, "D", 10.9)


def architecture(f, top):
    f.txt(674, top + 49, "CpG network", 12.9, True)
    ax = f.canvas(600, top + 60, 147, 83)
    previous = None
    for x, n, h, c in [
        (13, 17, 77, TEAL),
        (61, 8, 65, SLATE),
        (102, 4, 49, SLATE),
        (138, 1, 0, PLUM),
    ]:
        y = np.linspace(41 - h / 2, 41 + h / 2, n)
        if previous is not None:
            px, py = previous
            for value in py:
                ax.plot(
                    [px, x],
                    np.vstack((np.full(n, value), y)),
                    lw=0.42 * f.s,
                    c="#9aacbc",
                    alpha=0.57,
                )
        ax.scatter(
            np.full(n, x),
            y,
            s=({17: 3.8, 8: 5.7, 4: 7.3, 1: 10}[n] * f.s) ** 2,
            color=c,
            ec="white",
            lw=0.38 * f.s,
            zorder=3,
        )
        f.txt(600 + x, top + 153, str(n), 11, True)
        previous = x, y
    f.txt(674, top + 174, "GSE280090", 11.8, True)
    f.txt(674, top + 190, "25 AML  ·  11 B-ALL", 11.1)
    f.txt(674, top + 210, "This Study", 11.8, True)
    f.txt(674, top + 226, "3 AML  ·  6 ALL", 11.1)


# The heatmap shows the joint model. The two dot plots use 17 separate fits.
SHAP_COLORS = mpl.colors.LinearSegmentedColormap.from_list(
    "all_score", ["#981e30", "#e67562", "#fffdfa", "#7499ce", "#172867"], 257
)
PERFORMANCE = mpl.colors.LinearSegmentedColormap.from_list(
    "quality", ["#f3f7fa", "#c6dfec", "#589bbd", "#134771"], 256
)


def marker_evidence(f, cases):
    # The two panels share a row grid and the same ranking from the joint network.
    _, top, _, bottom = TILES["F"]
    rank = read("subtype_importance").set_index("state")
    names = rank.index
    cols = cases["sample"].tolist()
    matrix = (
        read("subtype_shap")
        .pivot(index="state", columns="sample", values="shap_all_score")
        .loc[names, cols]
    )
    y = top + 82
    h = bottom - y - 24
    step = h / len(rank)
    left, width = 721, 153
    f.label(627, top + 17, "SHAP by case", 14.4, "bold")
    f.rule(603, 719, top + 32, TEAL, 1.2)
    ramp(f, 620, top + 38, 82, SHAP_COLORS, (-0.21, 0.21), ["−0.21", "0", "+0.21"])
    f.label(609, top + 72, "AML", 10.8, "bold", RED)
    f.label(709, top + 72, "ALL", 10.8, "bold", BLUE, "right")
    ax = f.canvas(left, y, width, h)
    ax.imshow(
        matrix.to_numpy(),
        extent=(0, width, h, 0),
        vmin=-0.21,
        vmax=0.21,
        cmap=SHAP_COLORS,
        aspect="auto",
        interpolation="nearest",
        origin="upper",
    )
    ax.axvline(3 * width / 9, color="white", lw=1.7 * f.s)
    for j, case in enumerate(cases.itertuples()):
        x = left + j * width / 9
        f.rule(x, x + width / 9, y - 4, PALETTE[case.diagnosis], 4.4)
        f.label(
            x + width / 18,
            y - 10,
            case.sample,
            10.2,
            "normal",
            INK,
            "left",
            rotation=58,
            rotation_mode="anchor",
        )
    for i, name in enumerate(names):
        f.label(
            603,
            y + (i + 0.5) * step,
            name.replace("Naive", "Naïve"),
            10.95,
            "bold" if i < 3 else "normal",
            TEAL if i < 3 else INK,
        )
    f.txt(941, top + 40, "Mean |SHAP|", 12.2, True)
    f.txt(941, top + 58, "9 study cases", 10.8)
    ax = f.plot(887, y, 76, h)
    ax.spines["left"].set_visible(False)
    ax.barh(np.arange(len(names)), rank.mean_abs_shap, height=0.65, color="#20699e")
    ax.set(
        xlim=(0, 0.1),
        ylim=(len(names) - 0.5, -0.5),
        yticks=[],
        xticks=[0, 0.05, 0.10],
        xticklabels=["0", "0.05", "0.10"],
    )
    ax.tick_params(labelsize=10.2 * f.s, pad=2 * f.s)
    for i, x in enumerate(rank.mean_abs_shap):
        f.txt(980, y + (i + 0.5) * step, f"{x:.3f}", 10.2, i < 3)
    single_marker_plots(f, names, y, h)


def single_marker_plots(f, names, y, h):
    left, top, right, _ = TILES["G"]
    single = read("subtype_single_metrics").set_index(["evaluation", "state"])
    f.label(left + 36, top + 17, "Single-set models", 14.4, "bold")
    f.rule(left + 10, right - 14, top + 32, TEAL, 1.2)
    f.swatch(left + 30, top + 47, "GSE280090", TEAL, "o", 11.1)
    f.swatch(left + 150, top + 47, "This Study", OCHRE, "D", 11.1)
    # Keep the set names visible in a stand-alone export of G, too.
    width = (right - left - 146) / 2
    for i, name in enumerate(names):
        f.label(
            right - 106,
            y + (i + 0.5) * h / len(names),
            name.replace("Naive", "Naïve"),
            10.65,
        )
    for x, title, field in [
        (left + 14, "Balanced accuracy", "balanced_accuracy"),
        (left + 34 + width, "Macro F1", "macro_f1"),
    ]:
        f.txt(x + width / 2, top + 67, title, 10.65, True)
        ax = f.plot(x, y, width, h)
        ax.spines["left"].set_visible(False)
        ax.set(
            xlim=(-0.04, 1.04),
            xticks=[0, 0.5, 1],
            yticks=[],
            xticklabels=["0", "0.5", "1"],
            ylim=(len(names) - 0.5, -0.5),
        )
        ax.tick_params(labelsize=10.3 * f.s, pad=2 * f.s)
        ax.axvline(0.5, color="#849197", ls=(0, (2, 2)), lw=0.7 * f.s)
        pos = np.arange(len(names))
        for j in pos:
            ax.axhline(j, color=GRID, lw=0.54 * f.s, zorder=0)
        for cohort, marker, c, dy in [
            ("Public CV", "o", TEAL, -0.196),
            ("Study transfer", "D", OCHRE, 0.196),
        ]:
            values = single.xs(cohort).loc[names, field].values
            ax.scatter(
                values,
                pos + dy,
                s=(5.2 * f.s) ** 2,
                c=c,
                marker=marker,
                ec="white",
                lw=0.45 * f.s,
                zorder=3,
            )


def classifier_metrics(f, top):
    table = read("subtype_metrics").set_index(["evaluation", "model"])
    methods = [
        ("Network", "Network"),
        ("Network + sparsity", "Network + sparsity"),
        ("Ridge logistic", "Ridge logistic"),
        ("Myeloid only", "Myeloid progenitor"),
        ("Sparsity only", "Sparsity only"),
    ]
    scores = [
        ("Bal.\nacc.", "balanced_accuracy"),
        ("AML\nF1", "aml_f1"),
        ("ALL\nF1", "all_f1"),
        ("Macro\nF1", "macro_f1"),
        ("AUC", "roc_auc"),
    ]
    left = 726
    gap = 14
    w = (f.W - left - gap - 14) / 2
    f.label(627, top + 17, "Performance", 14.4, "bold")
    f.rule(603, f.W - 14, top + 31, TEAL, 1.2)
    f.label(603, top + 45, "Classifier", 11.8, "bold")
    first = top + 59
    pitch = (TILES["H"][3] - first - 9) / len(methods)
    for i, (_, name) in enumerate(methods):
        f.label(
            603, first + pitch * (i + 0.5), name, 11.2, "bold" if not i else "normal"
        )
    for x, scope, title in [
        (left, "Public CV", "GSE280090  ·  five folds"),
        (left + w + gap, "Study transfer", "This Study  ·  transfer"),
    ]:
        sw = (w - 44) / len(scores)
        f.txt(x + w / 2, top + 17, title, 12.2, True)
        f.txt(x + 21, top + 45, "Correct", 10.7, True)
        for j, (name, key) in enumerate(scores):
            f.txt(x + 44 + sw * (j + 0.5), top + 45, name, 10.7, True, linespacing=0.99)
        ax = f.canvas(x + 44, first, w - 44, pitch * len(methods))
        for i, (model, _) in enumerate(methods):
            r = table.loc[scope, model]
            cy = first + pitch * (i + 0.5)
            f.txt(x + 21, cy, f"{r.correct:.0f}/{r.n:.0f}", 10.8, not i)
            for j, (_, field) in enumerate(scores):
                score = r[field]
                c = PERFORMANCE(np.clip((score - 0.4) / 0.6, 0, 1))
                ax.add_patch(
                    Rectangle(
                        (j * sw, i * pitch), sw, pitch, fc=c, ec="white", lw=0.75 * f.s
                    )
                )
                f.txt(
                    x + 44 + sw * (j + 0.5),
                    cy,
                    f"{score:.3f}",
                    10.6,
                    not i,
                    "white" if score >= 0.84 else INK,
                )
    f.rule(603, f.W - 14, first + pitch * len(methods), SLATE, 0.6)


def classifier(f):
    top = TILES["E"][1]
    f.label(
        630,
        top + 18,
        "AML and ALL classification from the 17 marker sets in D",
        15.4,
        "bold",
    )
    f.rule(603, f.W - 14, top + 34, TEAL, 1.4)
    cases = read("subtype_predictions").query(
        "evaluation=='Study transfer' and model=='Network'"
    )
    result = (
        read("subtype_metrics")
        .query("evaluation=='Study transfer' and model=='Network'")
        .iloc[0]
    )
    architecture(f, top)
    learning_curves(f, top)
    prediction_scores(f, top, cases, result)
    marker_evidence(f, cases)
    classifier_metrics(f, TILES["H"][1])


def main():
    f = Sheet()
    _, shared, data = contrast_data()
    schematic(f)
    heatmaps(f, data)
    violins(f, shared, data)
    from genomic_context import display_samples

    samples = display_samples().sort_values("column")
    states(f, samples)
    classifier(f)
    if "--preview" in sys.argv:
        f.fig.savefig(sys.argv[-1], dpi=75)
        return
    f.save()
    model = Sheet(only=True)
    schematic(model)
    model.fig.savefig(FIG / "subpanels/Figure_8_A.svg", metadata={"Date": None})
    plt.close(model.fig)


if __name__ == "__main__":
    main()
