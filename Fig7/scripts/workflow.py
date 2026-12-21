"""Panel A. Link the cell-fraction estimators to their inputs and show the separate cell test."""

import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.collections import LineCollection

from output_paths import BASE

OUT = BASE / "source_data"
WIDTH, HEIGHT = 1230, 266
INK = "#161719"
BLUE = "#33689e"
RED = "#af3834"
VIOLET = "#725896"
GRAY = "#b3b7ba"


def table(name):
    return pd.read_table(OUT / (name + ".tsv"))


def draw(page, cells, diverging):
    d = table("workflow_design").iloc[0]
    grid = table("workflow_inputs").set_index(["measurement", "source"])
    pred = table("workflow_predictions")
    lib = table("library_checks")
    scale = page.SCALE
    a = page.axes(0, 0, page.W, HEIGHT)
    a.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    a.axis("off")

    def txt(x, y, s, sz=12, bold=False, c=INK, **kwargs):
        return a.text(
            x,
            y,
            s,
            ha="center",
            va="center",
            fontsize=sz * scale,
            color=c,
            weight="bold" if bold else "normal",
            **kwargs,
        )

    def line(x, y, u, v, c=INK, w=0.8):
        a.plot([x, u], [y, v], color=c, lw=w * scale, solid_capstyle="butt", zorder=1)

    def arrow(x, y, u, v, c=INK):
        a.add_patch(
            FancyArrowPatch(
                (x, y),
                (u, v),
                arrowstyle="-|>",
                mutation_scale=9 * scale,
                shrinkA=0,
                shrinkB=0,
                facecolor=c,
                edgecolor=c,
                lw=0.88 * scale,
            )
        )

    def mat(x, y, w, h, values, cmap, vmax=1):
        a.imshow(
            values,
            extent=(x, x + w, y + h, y),
            aspect="auto",
            interpolation="nearest",
            cmap=cmap,
            vmin=0,
            vmax=vmax,
        )
        a.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="#777777", lw=0.45 * scale))

    def glyph(x, y, profiles):
        for i, string in enumerate(profiles):
            yy = y + 7.5 * i
            xx = np.arange(len(string)) * 11.7 + x + (i % 2) * 5.85
            line(xx[0] - 6, yy, xx[-1] + 6, yy, "#4c5963", 0.76)
            a.scatter(
                xx,
                [yy] * len(xx),
                s=23 * scale**2,
                edgecolors=INK,
                facecolors=[INK if s == "1" else "white" for s in string],
                lw=0.68 * scale,
                zorder=2,
            )

    def bars(model, x, y, w, h):
        # Columns correspond to actual libraries. A missing fit is a grey column.
        s = pred[pred.model == model]
        ids = list(lib.loc[lib.cohort.eq("CNS") if model != "EB50" else lib.cohort.ne("CNS"), "sample"])
        vals = s.pivot(index="sample", columns="cell_type", values="fraction").loc[ids]
        if model == "EB50":
            palette = s.drop_duplicates("cell_type").set_index("cell_type").color
            vals = vals[palette.index]
            colors = list(palette)
        else:
            vals = vals[list(s.cell_type.unique())]
            colors = ["#3b6996", "#daa149", "#88548f", "#479781", "#91bddd", "#be493d", "#6f78b2"]
            if model == "Zhou":
                colors = (
                    ["#28768e"]
                    + ["#c35b49", "#cc7964", "#dc9578", "#ab3e42"] * 3
                    + ["#dba290", "#9f4341"]
                    + ["#4d5f92", "#7183b2", "#454e81", "#9297bf"] * 3
                    + ["#525087", "#919bca"]
                    + [
                        "#429684",
                        "#92c1ae",
                        "#437f69",
                        "#83ad99",
                        "#367f9b",
                        "#9ac2db",
                        "#458998",
                        "#a2bb87",
                        "#659c5c",
                    ]
                )
        assert len(colors) == len(vals.columns)
        for i, row in enumerate(vals.to_numpy()):
            left = x + i * w / len(ids)
            width = w / len(ids) - 1
            if np.isnan(row).all():
                a.add_patch(Rectangle((left, y), width, h, fc="#d4d5d6", lw=0))
                continue
            bottom = y + h
            for val, c in zip(row, colors, strict=True):
                if val <= 0:
                    continue
                bottom -= val * h
                a.add_patch(Rectangle((left, bottom), width, val * h, fc=c, ec="none"))
        line(x - 0.45, y + h + 0.5, x + w - 0.55, y + h + 0.5)

    # Use one set of coordinate axes for the editable vector paths.
    for x0, x1, name in [
        (39, 400, "Training with blood reference profiles"),
        (427, 943, "Cell fractions in this study"),
        (968, 1215, "Single-cell reference test"),
    ]:
        txt((x0 + x1) / 2, 16, name, 14.7, True)
        line(x0, 29, x1, 29, "#64696c", 0.72)
    for x in [413, 955]:
        line(x, 38, x, 250, "#aaafb2", 0.6)

    # Known mixtures supervise only the encoder. The coverage grids supply no labels.
    txt(110, 45, "Sorted blood cells", 12.7, True)
    txt(306, 45, "Nanopore coverage", 12.7, True)
    mat(46, 58, 128, 48, grid.loc["Reference beta"].values, diverging)
    mat(
        242,
        58,
        128,
        48,
        (grid.loc["Observed sites"].values > 0).astype(int),
        ListedColormap(["#f0f0f0", "#cc7b32"]),
    )
    txt(207, 82, "+", 22)
    txt(110, 119, f"{d.profiles} profiles from {d.studies} studies")
    txt(306, 119, f"{d.coverage_masks} clinical coverage maps")
    line(110, 128, 110, 136)
    line(306, 128, 306, 136)
    line(110, 136, 306, 136)
    arrow(110, 136, 110, 150)
    # A schematic mixture of reference molecules, not a simulated patient outcome.
    palette = ["#3b78ae", "#d77249", "#468e7e"]
    for i, k in enumerate([0, 1, 0, 2, 1, 0]):
        xx = 56 + (i % 3) * 8
        yy = 155 + i * 6.2
        line(xx, yy, xx + 90, yy, palette[k], 1.36)
        a.scatter(xx + np.arange(1, 8) * 11, [yy] * 7, s=12 * scale**2, c=palette[k], lw=0)
    txt(109, 202, f"{d.training_mixtures:,} mixtures", 12.5, True)
    txt(109, 218, "Known cell fractions")
    arrow(176, 171, 232, 171)
    txt(204, 159, "Train", 11.7)
    layers = []
    for j, n in enumerate([6, 5, 3, 5, 6]):
        layers.append(
            np.c_[np.full(n, 249 + j * 26), 171 + np.linspace(-3.6 * (n - 1), 3.6 * (n - 1), n)]
        )
    for i, (a1, a2) in enumerate(zip(layers, layers[1:])):
        a.add_collection(
            LineCollection(
                [[p, q] for p in a1 for q in a2], colors="#8794a9", lw=0.41 * scale, alpha=0.76
            )
        )
    for pts, c in zip(layers, [BLUE, BLUE, VIOLET, RED, RED]):
        a.scatter(*pts.T, s=34 * scale**2, c=c, ec="white", lw=0.5 * scale, zorder=4)
    txt(300, 202, "Encoder–decoder", 12.5, True, c=BLUE)
    txt(300, 218, f"{d.regions:,} genomic regions")
    line(39, 230, 400, 230, GRAY, 0.5)
    txt(220, 245, f"Test mixtures from {d.test_donors} held-out donors  (GSE184269)", 12.4)

    # The two blood predictions have equal weight. CNS fractions use constrained fits.
    txt(494, 48, f"{d.blood} blood or marrow", 12.6, True)
    glyph(445, 66, ["00110111", "10001100", "01011001", "00010001"])
    txt(494, 107, "CpG calls per read", 11.6)
    line(552, 77, 563, 77)
    line(563, 57, 563, 97)
    for y, method, cc in [(57, "Encoder–decoder", BLUE), (97, "Bayesian read mixture", RED)]:
        arrow(563, y, 582, y)
        txt(655, y, method, 12.3, True, c=cc)
        line(729, y, 749, y, cc)
        line(749, y, 749, 77, cc)
    arrow(749, 77, 812, 77)
    txt(782, 61, "EB50", 12.3, True, c=VIOLET)
    txt(782, 93, "50:50", 11.7)
    bars("EB50", 823, 45, 110, 48)
    txt(878, 107, f"{d.blood_types} blood cell types")
    line(428, 119, 942, 119, GRAY, 0.52)
    txt(494, 138, f"{d.cns} CNS libraries", 12.6, True)
    glyph(445, 155, ["10100110", "00111110", "11100101", "10101100"])
    txt(494, 196, "CpG calls per read", 11.6)
    arrow(552, 166, 583, 166)
    txt(649, 153, "Depth-weighted", 12.3, True)
    txt(649, 169, "constrained fit", 12.3, True)
    txt(649, 192, "Brain reference atlases", 11.5)
    arrow(712, 166, 737, 166)
    for method, xx, name in [("Tian", 747, "types"), ("Zhou", 850, "states")]:
        key = method.lower()
        count = d[key + "_types"]
        txt(xx + 42, 137, f"{method} · {count} {name}", 11.9)
        bars(method, xx, 148, 84, 35)
        txt(xx + 42, 197, f"{d[key+'_eligible']}/{d.cns} libraries", 11.4)
    line(428, 210, 942, 210, GRAY, 0.52)
    txt(481, 231, f"All {d.patients} libraries", 12.1, True)
    arrow(534, 231, 557, 231)
    glyph(572, 224, ["11100", "01100", "00011"])
    txt(689, 226, "Five adjacent CpGs", 11.6)
    txt(689, 241, "on one read", 11.6)
    arrow(751, 232, 777, 232)
    txt(857, 226, "Haplotypes and switches", 12.1, True)
    txt(857, 242, "Panels B–G", 11.6)

    # Label-free grouping and validation are internal to a single public donor.
    tr = table("reference_cells")
    meta = table("supercells")
    scores = table("supercell_metrics").set_index("method")
    held = int(scores.loc["SuperCell", "cells"])
    txt(1092, 46, f"GSE303678  ·  {len(tr)+held:,} cells from one donor", 12)
    for z, key, left in [(tr, "cell", 975), (meta, "majority", 1113)]:
        loc = z[["x", "y"]].to_numpy()
        xy = (loc - loc.min(0)) / np.ptp(loc, axis=0) * np.array([94, 60])
        a.scatter(
            left + xy[:, 0],
            120 - xy[:, 1],
            s=(1.6 if key == "cell" else 12) * scale**2,
            c=[cells[k][1] for k in z[key]],
            edgecolors="white" if key == "majority" else "none",
            alpha=0.78 if key == "cell" else 1,
            lw=0.3 * scale,
        )
    arrow(1075, 89, 1106, 89)
    txt(1020, 135, f"{len(tr):,} training cells", 11.9)
    txt(1161, 135, f"{len(meta)} groups", 11.9)
    arrow(1160, 145, 1160, 159)
    txt(1037, 168, f"{held} held-out cells", 12.4, True)
    arrow(1097, 168, 1115, 168)
    txt(1161, 168, "Nearest group", 11.5)
    txt(1092, 189, "Six blood cell classes", 12.1)
    line(969, 200, 1214, 200, GRAY, 0.52)
    txt(1091, 214, "Macro F1 on held-out cells", 12.1, True)
    for k, (method, name, c) in enumerate(
        [("Individual", "Single cell", BLUE), ("SuperCell", "Cell group", RED)]
    ):
        v = scores.loc[method, "macro_f1"]
        y = 230 + 15 * k
        txt(1007, y, name, 11.5)
        a.add_patch(Rectangle((1051, y - 4.4), 123 * v, 8.8, fc=c, lw=0))
        txt(1188, y, f"{v:.3f}", 11.7)
