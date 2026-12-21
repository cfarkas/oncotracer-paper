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
    A=(0, 0, 1200, 268), B=(0, 268, 1200, 880), C=(0, 880, 1200, 1234), D=(0, 1234, 1200, 1863)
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
        for shift in np.r_[0, np.array([[k, -k] for k in range(1, 22)]).ravel()] * max_x:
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
        points = np.array([(6, 88), (16, 77), (26, 78), (24, 90), (15, 97), (11, 120), (6, 120)])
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
        ax.add_patch(Circle((x[j], y[j]), 3.7, fc=PLUM if j != 34 else "white", ec=PLUM, lw=1))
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
                    fc=(c if "1010110011110100010110101011"[7 * k + j] == "1" else "white"),
                    ec=c,
                    lw=1.15,
                )
            )
    arrow(ax, (450, 109), (478, 109))
    y = 48
    for height, c in zip([32, 49, 19, 24], ["#5871ae", "#ce705f", "#438f87", "#c69739"]):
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
        ax.add_patch(Rectangle((x - 32, 76), 64, 94, ec="none", fc=blend(c, "white", 0.88)))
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
        mat = data.pivot(index="row", columns="column", values=kind.lower() + "_centered")
        assert list(mat.columns) == units.column.tolist() and mat.notna().all().all()
        ax = f.axes(x, top + 112, w, 482)
        ax.set_axis_off()
        ax.imshow(mat, cmap=DIVERGE, vmin=-5, vmax=5, aspect="auto", interpolation="none")
        offset = 0
        for group, n in groups.items():
            label = "Ctrl" if group == "Control" else group
            f.txt(x + (offset + n / 2) * w / len(units), top + 73, f"{label} ({n})", 12.3, True)
            offset += n
        for tag, y, keys, palette in [
            ("Diagnosis", 83, units.diagnosis, colors),
            ("Study", 97, units.study, sources),
        ]:
            strip = f.axes(x, top + y, w, 10)
            f.label(x - 6, top + y + 5, tag, 11.9, "bold", INK, "right")
            strip.imshow(
                [[mpl.colors.to_rgb(palette[k]) for k in keys]], aspect="auto", interpolation="none"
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
    f.label(348, top + 18, "0 = measured matches expected", 12.2, "normal", SLATE)
    ax.tick_params(axis="x", length=0, pad=9 * f.s, labelsize=13.7 * f.s)
    for j, gene in enumerate(shared):
        part = data[data.factor == gene]
        t = test("C", gene + " Residual")
        f.txt(66 + 1116 * (j + 0.5) / len(shared), top + 52, annotation(t), 11.7, True)
        if j:
            ax.axvline(j - 0.5, c=GRID, lw=0.8 * f.s)
        for diagnosis, x, c in [("ALL", j - 0.208, BLUE), ("AML", j + 0.208, RED)]:
            vals = part[(part.study == PUBLIC) & (part.diagnosis == diagnosis)].residual.to_numpy()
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


def states(f, factors):
    """The three matrices partition a prediction. Dots use independently measured contrasts."""
    top = TILES["D"][1]
    order = [
        "Neutrophil",
        "Monocyte",
        "Eosinophil",
        "Basophil",
        "Megakaryocyte",
        "HSC/MPP",
        "Myeloid progenitor",
        "Erythroid progenitor",
        "Lymphoid progenitor",
        "Naive B cell",
        "Memory B cell",
        "NK cell",
        "Naive CD4 T cell",
        "Memory CD4 T cell",
        "Naive CD8 T cell",
        "Memory CD8 T cell",
        "Regulatory T cell",
    ]
    means = read("state_means")
    checks = read("state_associations").query("analysis == 'Primary'")
    assert set(means.state) == set(order) and set(means.factor) == set(factors)
    assert len(checks) == 8 * 17 and checks.q.notna().all()
    f.label(
        42,
        top + 18,
        "This Study  ·  Cell states contributing to the expected difference",
        15.6,
        "bold",
    )
    f.txt(1055, top + 18, "Cell share vs measured signal", 15.6, True)
    f.rule(17, 908, top + 35, TEAL, 1.45)
    f.rule(933, 1186, top + 35, SLATE, 1.45)
    f.label(18, top + 57, "Expected contribution (pp)", 12.9, "bold")
    tint = mpl.colors.LinearSegmentedColormap.from_list(
        "reference", ["#063d58", "#096a79", "#46a29b", "#adddd0", "#f5f9f7"], 256
    )
    ramp(f, 207, top + 49, 170, tint, (-11, 0), ["−11", "−5.5", "0"])
    f.label(420, top + 58, "EB50 DNA share × reference site–flank difference", 12.8)
    f.label(934, top + 57, "Rank correlation", 12.5, "bold")
    ramp(f, 1052, top + 49, 121, DIVERGE, (-0.8, 0.8), ["−0.8", "0", "+0.8"])
    x0, width, h = 177, 220, 353
    y = top + 159
    step = h / len(order)
    f.label(121, top + 145, "EB50 cell state", 12.7, "bold", INK, "right")
    for j, cell_name in enumerate(order):
        f.label(
            138,
            y + (j + 0.5) * step,
            cell_name.replace("Naive", "Naïve"),
            12.4,
            "normal",
            INK,
            "right",
        )

    def column_titles(x, width):
        for j, name in enumerate(factors):
            f.label(
                x + (j + 0.5) * width / 8,
                y - 8,
                name,
                11.9,
                "bold",
                INK,
                "left",
                rotation=60,
                rotation_mode="anchor",
            )

    for x, group, label, color in [
        (x0, "AML", "AML", RED),
        (x0 + 260, "ALL", "ALL", BLUE),
        (x0 + 520, "Control", "Controls", GREEN),
    ]:
        g = means[means.diagnosis == group]
        f.txt(x + width / 2, top + 90, f"{label} ({g.n.iloc[0]})", 14.3, True, color)
        column_titles(x, width)
        f.label(x - 19, y - 18, "DNA\n%", 11.1, "bold", SLATE, "center")
        table = g.pivot(index="state", columns="factor", values="mean_pp").loc[order, factors]
        assert table.min().min() > -11 and table.max().max() < 0
        ax = f.axes(x, y, width, h)
        ax.imshow(table, cmap=tint, vmin=-11, vmax=0, aspect="auto", interpolation="none")
        ax.set_axis_off()
        frac = g.drop_duplicates("state").set_index("state").loc[order, "mean_fraction"]
        for j, value in enumerate(frac):
            f.label(
                x - 4, y + (j + 0.5) * step, f"{100 * value:.1f}", 11.4, "normal", SLATE, "right"
            )
        for col, row in enumerate(table.to_numpy().argmin(0)):
            value = table.iloc[row, col]
            text = f"{value:.1f}".replace("-", "−")
            ax.text(
                col,
                row,
                text,
                ha="center",
                va="center",
                fontsize=10.3 * f.s,
                color="white" if value <= -6 else INK,
                fontweight="bold",
            )
        for cut in [4.5, 8.5, 10.5]:
            ax.axhline(cut, c="white", lw=1.35 * f.s)
        for cut in np.arange(0.5, 7.6):
            ax.axvline(cut, c="white", lw=0.55 * f.s)

    # This correlation uses each participant's measured difference, without subtracting
    # a prediction that already contains the fraction on the other axis.
    x, width = 941, 240
    f.txt(x + width / 2, top + 90, "Within diagnosis and specimen", 13.5, True)
    column_titles(x, width)
    ax = f.axes(x, y, width, h)
    ax.set_axis_off()
    ax.set(xlim=(-0.5, 7.5), ylim=(16.5, -0.5))
    for j in range(17):
        ax.axhline(j, c="#d6dddf", lw=0.65 * f.s, zorder=0)
    for cut in [4.5, 8.5, 10.5]:
        ax.axhline(cut, c="#a7b8c2", lw=0.8 * f.s)
    rs = checks.pivot(index="state", columns="factor", values="rank_r").loc[order, factors]
    xx, yy = np.meshgrid(range(8), range(17))
    ax.scatter(
        xx.ravel(),
        yy.ravel(),
        s=(13.5 * f.s) ** 2,
        c=rs.values.ravel(),
        cmap=DIVERGE,
        vmin=-0.8,
        vmax=0.8,
        lw=0.42 * f.s,
        edgecolor="#88919b",
    )
    f.label(138, top + 535, "Expected (pp)", 12.2, "bold", INK, "right")
    for start, group in [(x0, "AML"), (x0 + 260, "ALL"), (x0 + 520, "Control")]:
        total = means[means.diagnosis == group].groupby("factor").mean_pp.sum().loc[factors]
        f.rule(start, start + 220, top + 521, TEAL)
        for j, value in enumerate(total):
            f.txt(
                start + 220 * (j + 0.5) / 8, top + 535, f"{value:.1f}".replace("-", "−"), 10.1, True
            )
    f.rule(941, 1181, top + 521, SLATE)
    f.txt(1061, top + 535, f"{(checks.q < 0.05).sum()} of {len(checks)} at q < 0.05", 12.7, True)
    f.label(138, top + 581, "Leading state\nper person", 12.5, "bold", INK, "right")
    for start, group, color in [
        (x0, "AML", RED),
        (x0 + 260, "ALL", BLUE),
        (x0 + 520, "Control", GREEN),
    ]:
        g = means[means.diagnosis == group]
        counts = g.pivot(index="state", columns="factor", values="people_leading")
        assert counts.nunique(axis=1).eq(1).all()
        n = g.n.iloc[0]
        for row, (name, count) in enumerate(counts.iloc[:, 0].sort_values(ascending=False).items()):
            if not count:
                break
            yy = top + 559 + 16.8 * row
            f.label(start, yy, name.replace("Naive", "Naïve"), 11.8, "normal")
            strip = f.canvas(start + 115, yy - 5, 70, 10)
            for k in range(n):
                strip.add_patch(
                    Circle((5 + 10 * k, 5), 3.75, ec="none", fc=color if k < count else GRID)
                )
            f.label(start + 215, yy, f"{count}/{n}", 12, "bold", INK, "right")
    f.txt(1061, top + 559, "Lowest adjusted q", 12.1, True)
    for j, (name, label) in enumerate(
        [("Primary", "All groups"), ("Leukemia only", "Leukemia only")]
    ):
        q = read("state_associations").query("analysis == @name").q.min()
        f.label(969, top + 580 + 19 * j, label, 12, "normal")
        f.label(1152, top + 580 + 19 * j, f"{q:.3f}", 12, "bold", INK, "right")


def main():
    f = Sheet()
    _, shared, data = contrast_data()
    schematic(f)
    heatmaps(f, data)
    violins(f, shared, data)
    states(f, shared)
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
