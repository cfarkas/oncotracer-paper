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

TILES = dict(A=(0, 0, 1200, 268), B=(0, 268, 1200, 880), C=(0, 880, 1200, 1234))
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
            h if only else TILES["C"][3],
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
        (1048, "Residual methylation"),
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
    f.txt(741, 215, "Measured and expected values", 12.7)
    f.txt(741, 237, "use the same covered regions", 12.7)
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
    f.txt(1056, 192, "Measured minus expected", 14.1, True)
    f.txt(1056, 215, "EBF1  ·  B-ALL versus AML", 12.7)
    f.txt(1056, 237, "GSE280090  ·  percentage points", 12.7)


def heatmaps(f, data):
    top = TILES["B"][1]
    f.txt(298, top + 17, "Measured site–flank difference", 16, True)
    f.txt(900, top + 17, "Residual after accounting for cell composition", 16, True)
    f.swatch(66, top + 49, "Control", GREEN, "s", 12.8)
    f.swatch(167, top + 49, "ALL", BLUE, "s", 12.8)
    f.swatch(237, top + 49, "AML", RED, "s", 12.8)
    f.txt(493, top + 49, "Centered difference (pp)", 12.7)
    ramp = f.axes(580, top + 43, 159, 10)
    ramp.imshow(
        np.linspace(-5, 5, 255)[None, :], cmap=DIVERGE, vmin=-5, vmax=5, aspect="auto"
    )
    ramp.set_axis_off()
    for x, label in zip([580, 660, 739], ["−5", "0", "+5"]):
        f.txt(x, top + 64, label, 11.6)
    f.txt(1004, top + 49, "Δ  B-ALL minus AML in GSE280090 (pp)", 12.8)
    factors = data.factor.unique()
    for x, kind in [(80, "Observed"), (680, "Residual")]:
        for study, dx, w, cuts in [
            (PUBLIC, 0, 280, [11]),
            (STUDIES[0], 293, 144, [7, 13]),
        ]:
            sub = data[data.study == study]
            labels = sub[sub.row == 1].diagnosis
            assert labels.tolist() == (
                ["ALL"] * 11 + ["AML"] * 25
                if study == PUBLIC
                else ["Control"] * 7 + ["ALL"] * 6 + ["AML"] * 3
            )
            x0 = x + dx
            f.txt(
                x0 + w / 2, top + 85, study + "  (" + str(len(labels)) + ")", 13.2, True
            )
            d = sub.pivot(
                index="row", columns="column", values=kind.lower() + "_centered"
            )
            ax = f.axes(x0, top + 112, w, 482)
            ax.set_axis_off()
            ax.imshow(
                d, cmap=DIVERGE, vmin=-5, vmax=5, aspect="auto", interpolation="none"
            )
            for v in cuts:
                ax.axvline(v - 0.5, c="white", lw=1.55 * f.s)
            strip = f.axes(x0, top + 98, w, 9)
            strip.imshow(
                [
                    [
                        mpl.colors.to_rgb(
                            {"ALL": BLUE, "AML": RED, "Control": GREEN}[k]
                        )
                        for k in labels
                    ]
                ],
                aspect="auto",
            )
            strip.set_axis_off()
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
        "Residuals at eight factors with differences in both analyses",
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
    ax.set_ylabel("Residual (pp)")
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


def main():
    f = Sheet()
    _, shared, data = contrast_data()
    schematic(f)
    heatmaps(f, data)
    violins(f, shared, data)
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
