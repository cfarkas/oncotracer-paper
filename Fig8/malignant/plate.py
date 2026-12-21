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

TILES = dict(
    A=(0, 0, 1200, 268),
    B=(0, 268, 1200, 880),
    C=(0, 880, 1200, 1234),
    D=(0, 1234, 592, 1896),
    E=(592, 1234, 1200, 1896),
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
    W = 1200

    def __init__(self, only=False):
        h = TILES["A"][3] - TILES["A"][1]
        Page.__init__(
            self,
            8,
            h if only else TILES["D"][3],
            {"A": (0, 0, 1200, h)} if only else TILES,
        )
        # An isolated rebuild must write beside its own inputs, even with shared drawing code.
        self.folder = FIG
        self.s = self.SCALE
        mpl.rcParams.update(
            {
                "font.family": "Liberation Sans",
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
                [x / 1200, r / 1200],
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
                [x / 1200],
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

    ax = f.canvas(0, 0, 1200, 268)
    for x, title in [
        (128, "Blood and bone marrow"),
        (424, "Cell composition"),
        (742, "Factor binding regions"),
        (1048, "EBF1  ·  B-ALL minus AML"),
    ]:
        f.txt(x, 20, title, 16, True)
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
    f.txt(137, 192, "Native nanopore reads", 14.1, True)
    f.txt(137, 215, "5mC + 5hmC at CpGs", 13.1)
    f.txt(137, 237, "52 profiles in two cohorts", 12.6)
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
    f.txt(416, 192, "17 reference cell states", 14.1, True)
    f.txt(416, 215, "EB50 estimates their DNA fractions", 12.7)
    f.txt(416, 237, "from 9,496 marker regions", 12.7)
    arrow(ax, (553, 109), (587, 109))
    # Matched 1 kb bins, separated by 5 kb. Profiles are illustrative.
    centers = [633, 741, 849]
    for i, x in enumerate(centers):
        c = [SLATE, TEAL, SLATE][i]
        f.txt(x, 58, ["Flank", "Site", "Flank"][i], 13.5, True, c)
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
    f.txt(741, 192, "Site minus flanking DNA", 14.1, True)
    f.txt(741, 215, "Measured in reads", 12.9, True, PLUM)
    f.txt(741, 237, "Expected from cell mixture", 12.9, True, TEAL)
    arrow(ax, (892, 109), (919, 109))
    # The three spans share an origin and a scale, and are the actual EBF1 contrast.
    measured = test("B", "EBF1 Observed").estimate
    residual = test("B", "EBF1 Residual").estimate
    for y, title, value, c in [
        (63, "Measured", measured, PLUM),
        (106, "Expected", measured - residual, TEAL),
        (149, "Residual", residual, INK),
    ]:
        f.label(935, y, title, 12.8, "bold", c)
        ax.add_patch(Rectangle((1140 + value * 28, y - 7), -value * 28, 14, fc=c))
        f.label(1187, y, signed(value), 12.4, "bold", c, "right")
    ax.plot([1140, 1140], [44, 166], color=INK, lw=0.9)
    f.txt(1056, 192, "Residual = measured − expected", 14.1, True)
    f.txt(
        1056,
        215,
        f"{signed(measured)} − ({signed(measured - residual)}) = {signed(residual)}",
        13.8,
        True,
    )
    f.txt(1056, 237, "GSE280090  ·  percentage points", 12.7)


def ramp(f, x, y, width, cmap, values, labels):
    axis = f.axes(x, y, width, 9)
    axis.imshow(np.linspace(*values, 256)[None, :], cmap=cmap, aspect="auto")
    axis.set_axis_off()
    for xx, label in zip(np.linspace(x, x + width, len(labels)), labels):
        f.txt(xx, y + 19, label, 11.5)


def heatmaps(f, data):
    top = TILES["B"][1]
    f.txt(298, top + 17, "Measured  ·  site minus flanks", 16, True)
    f.txt(900, top + 17, "Residual  ·  measured minus expected", 16, True)
    colors = {"AML": RED, "ALL": BLUE, "Control": GREEN}
    sources = {PUBLIC: "#425570", STUDIES[0]: "#e4aa45"}
    f.swatch(47, top + 49, "GSE280090 (36)", sources[PUBLIC], "s", 12.6)
    f.swatch(178, top + 49, "This Study (16)", sources[STUDIES[0]], "s", 12.6)
    f.txt(471, top + 49, "Difference from study row mean (pp)", 12.6)
    ramp(f, 598, top + 40, 130, DIVERGE, (-5, 5), ["−5", "0", "+5"])
    f.txt(981, top + 49, "Δ  B-ALL minus AML in GSE280090 (pp)", 12.8)
    factors = data.factor.unique()
    units = data[data.row == 1].sort_values("column")
    groups = units.diagnosis.value_counts(sort=False)
    assert groups.to_dict() == {"AML": 28, "ALL": 17, "Control": 7}
    assert units.diagnosis.tolist() == ["AML"] * 28 + ["ALL"] * 17 + ["Control"] * 7
    w = 437
    for x, kind in [(80, "Observed"), (680, "Residual")]:
        # Each heatmap and both annotation strips share a single column index.
        mat = data.pivot(
            index="row", columns="column", values=kind.lower() + "_centered"
        )
        assert list(mat.columns) == units.column.tolist() and mat.notna().all().all()
        ax = f.axes(x, top + 112, w, 482)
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
        f.txt(x + 462, top + 99, "Δ", 12.4, True)
        for i, factor in enumerate(factors):
            y = top + 112 + (i + 0.5) * 482 / len(factors)
            f.label(x - 6, y, factor, 12.5, "normal", INK, "right")
            sig = TESTS[(TESTS.panel == "B") & (TESTS.endpoint == factor + " " + kind)]
            if len(sig):
                t = sig.iloc[0]
                f.label(x + 476, y, signed(t.estimate), 12.2, "bold", INK, "right")
                f.label(x + 480, y + 1, t.symbol, 12.4, "bold")


def violins(f, shared, data):
    top = TILES["C"][1]
    f.label(
        44,
        top + 18,
        "Residuals at the eight shared factors",
        15.8,
        "bold",
    )
    f.label(553, top + 18, PUBLIC, 12.7, "bold")
    f.swatch(649, top + 18, "B-ALL (11)", BLUE)
    f.swatch(747, top + 18, "AML (25)", RED)
    f.label(843, top + 18, "This Study", 12.7, "bold")
    f.swatch(933, top + 18, "ALL (3)", BLUE, "D")
    f.swatch(1016, top + 18, "AML (3)", RED, "D")
    f.fig.add_artist(
        Line2D(
            [1104 / 1200],
            [1 - (top + 18) / f.H],
            marker="D",
            ms=f.s * 6.5,
            markeredgecolor=BLUE,
            markerfacecolor="white",
            transform=f.fig.transFigure,
        )
    )
    f.label(1114, top + 18, "Mixed ALL (3)", 11.5)
    ax = f.plot(66, top + 72, 1116, 235)
    ax.set(
        xlim=(-0.5, len(shared) - 0.5),
        ylim=(-10, 5),
        yticks=np.arange(-10, 5, 2),
        xticks=np.arange(len(shared)),
        xticklabels=shared,
    )
    ax.axhline(0, color=SLATE, lw=0.8 * f.s, ls="--")
    ax.set_ylabel("Measured minus expected (pp)")
    ax.tick_params(axis="x", length=0, pad=9 * f.s, labelsize=13.7 * f.s)
    for j, gene in enumerate(shared):
        part = data[data.factor == gene]
        t = test("C", gene + " Residual")
        f.txt(66 + 1116 * (j + 0.5) / len(shared), top + 52, annotation(t), 11.7, True)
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
                x + beeswarm(vals, 0.35, 0.036),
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
                x + 0.134 + beeswarm(y, 0.58, 0.057),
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
ROW = 22.2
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
    height = len(STATE_ORDER) * ROW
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
        f.label(14, y + (i + 0.5) * ROW, state.replace("Naive", "Naïve"), 12.5)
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
        dy = (pd.Index(STATE_ORDER).get_indexer(view.state) + 0.5) * ROW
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
                [1 - (y + i * ROW) / f.H] * 2,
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
    f.rule(14, 578, top + 578, SLATE, 0.8)
    f.label(14, top + 594, "ALL − AML (pp)", 12.8, "bold")
    for j, name in enumerate(hits.feature):
        f.label(
            14, top + 618 + 24 * j, name.replace("Naive", "Naïve") + " markers", 12.5
        )
    for x, study in [(234, "This Study"), (377, "GSE280090"), (517, "Combined")]:
        f.txt(x, top + 594, study, 12.8, True)
        for j, name in enumerate(hits.feature):
            r = rows[(rows.study == study) & (rows.feature == name)].iloc[0]
            stars = "  " + test("D", name, study).symbol if r.q < 0.05 else ""
            f.txt(
                x,
                top + 618 + 24 * j,
                signed(r.all_minus_aml_pp) + stars,
                12.7,
                bool(stars),
            )


def distribution(f, samples):
    from genomic_context import CONTEXT

    top = TILES["E"][1]
    f.label(632, top + 18, "Autosomal CpGs by genomic feature", 15.4, "bold")
    f.txt(1054, top + 18, "Mean modification (%)", 14.2, True)
    f.rule(603, 1186, top + 34, TEAL, 1.4)
    source = pd.concat([read("genomic_context"), read("public_context")]).query(
        "scope=='Partition'"
    )
    public = source[~source.unit.isin(samples.unit)]
    cohorts = [
        public.loc[public.diagnosis.eq(k), "unit"].unique() for k in ("AML", "ALL")
    ]
    assert [len(u) for u in cohorts] == [25, 11]

    def data(field):
        matrix = source.pivot(index="unit", columns="feature", values=field)[CONTEXT]
        # The final two rows give each GSE280090 sample equal weight.
        return np.vstack(
            [
                matrix.loc[samples.unit].to_numpy(),
                *[matrix.loc[u].mean(axis=0).to_numpy() for u in cohorts],
            ]
        )

    colours = [
        "#9a4474",
        "#237d91",
        "#de9943",
        "#5f72ad",
        "#84b596",
        "#9e73af",
        "#bec9d1",
    ]
    names = ["Promoter", "Enhancer", "5′ UTR", "Coding", "Intron", "3′ UTR", "Other"]
    share, mod = data("share_measured_pct"), data("modified_pct")
    count = data("measured_cpg").sum(axis=1) / 1e6
    x0 = 921
    dx = 38
    y0 = top + 124
    row = 22.65
    grid = f.canvas(603, y0, 585, 18 * row + 46)
    f.txt(646, top + 95, "This Study", 12.5, True)
    f.txt(718, top + 81, "CpGs", 12.1, True)
    f.txt(718, top + 97, "(million)", 11.7)
    f.txt(830, top + 56, "Share of measured", 12.6, True)
    f.txt(830, top + 73, "CpGs (%)", 12.6, True)
    f.txt(1073, top + 48, "Gene body", 12, True)
    f.rule(998, 1148, top + 60, INK, 0.85)
    for j, name in enumerate(names):
        cx = x0 + dx * (j + 0.5)
        f.label(
            cx - 6,
            y0 - 17,
            name,
            11.9,
            "normal",
            INK,
            "left",
            rotation=48,
            rotation_mode="anchor",
        )
        f.rule(cx - dx / 2 + 1, cx + dx / 2 - 1, y0 - 7, colours[j], 7)
    bar = 751
    w = 156
    for t in (0, 50, 100):
        f.txt(bar + t * w / 100, top + 100, str(t), 11.6)
    f.rule(bar, bar + w, top + 110, SLATE, 0.65)
    entries = list(zip(samples["sample"], samples.diagnosis)) + [
        ("AML (25)", "AML"),
        ("B-ALL (11)", "ALL"),
    ]
    f.label(605, top + 513, "GSE280090  ·  Group means", 12.5, "bold")
    f.rule(783, 1186, top + 513, SLATE, 0.6)
    for i, (name, diagnosis) in enumerate(entries):
        y = i * row + (38 if i >= 16 else 6 * list(PALETTE).index(diagnosis))
        label_y = y0 + y + row / 2
        grid.add_patch(
            Rectangle((1, y + 1), 4, row - 2, fc=PALETTE[diagnosis], ec="none")
        )
        f.label(614, label_y, name, 12.1)
        f.label(738, label_y, f"{count[i]:.2f}", 12, "normal", INK, "right")
        start = bar - 603
        for j, col in enumerate(colours):
            d = share[i, j] / 100 * w
            grid.add_patch(Rectangle((start, y + 1.2), d, row - 2.4, fc=col, ec="none"))
            start += d
            value = mod[i, j]
            cx = x0 + dx * j
            fill = SIGNAL(value / 100)
            rgb = np.array(fill[:3])
            luminosity = np.where(
                rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92
            ) @ [0.2126, 0.7152, 0.0722]
            grid.add_patch(
                Rectangle(
                    (cx - 603 + 0.35, y + 0.5), dx - 0.7, row - 1, fc=fill, ec="none"
                )
            )
            f.txt(
                cx + dx / 2,
                label_y,
                f"{value:.1f}",
                11.6,
                False,
                "white" if luminosity < 0.18 else "black",
            )

    overall = (
        read("context_global")
        .query("endpoint=='Modification' and study=='Combined'")
        .iloc[0]
    )
    effect = (
        read("context_tests")
        .query("endpoint=='Modification' and study=='Combined'")
        .set_index("feature")
    )
    f.rule(604, 1186, top + 574, SLATE, 0.8)
    f.label(605, top + 588, "Combined ALL − AML (pp)", 12.4, "bold")
    f.label(
        906, top + 588, f"Overall q = {overall.q:.3f}", 11.9, "normal", INK, "right"
    )
    for j, value in enumerate(effect.loc[CONTEXT, "all_minus_aml_pp"]):
        f.txt(
            x0 + dx * (j + 0.5),
            top + 588,
            f"{value:+.1f}".replace("-", "−"),
            11.8,
            True,
        )

    # Show exact fractions of measured sites, including the thin UTR segments.
    f.rule(604, 1186, top + 602, SLATE, 0.72)
    f.label(606, top + 631, "CpG location (%)", 12.1, "bold")
    reference = data("reference_share_pct")[0]
    for k, (caption, values) in enumerate(
        [
            ("This Study median", np.median(share[: len(samples)], axis=0)),
            ("GRCh38", reference),
        ]
    ):
        ypos = top + 619 + 23 * k
        f.label(903, ypos, caption, 12.0, "bold" if not k else "normal", INK, "right")
        for j, v in enumerate(values):
            f.txt(x0 + dx * (j + 0.5), ypos, f"{v:.2f}", 11.7, not k)


def main():
    f = Sheet()
    _, shared, data = contrast_data()
    schematic(f)
    heatmaps(f, data)
    violins(f, shared, data)
    from genomic_context import display_samples

    samples = display_samples().sort_values("column")
    states(f, samples)
    distribution(f, samples)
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
