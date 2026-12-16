"""Draw the graphical abstract from the manuscript tables and the reference grids in Figure 7A."""

from pathlib import Path
import json

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.path import Path as Curve
from matplotlib.patches import PathPatch, Rectangle
import numpy as np
import pandas as pd

HOME = Path(__file__).resolve().parents[1]
STUDY = HOME.parent
ART = HOME / "analysis/art"
DATA = STUDY / "Fig5/source_data"
W, H = 1080, 432
INK, RULE, GRID = "#161719", "#aaafb2", "#dee2e4"
BLUE, RED, VIOLET = "#33689e", "#af3834", "#725896"
COHORT = {"ALL": "#49629d", "AML": "#bd4a37", "Control": "#4d9c65", "CNS": "#855494"}
DIVERGE = LinearSegmentedColormap.from_list(
    "methylation", ["#302a72", "#6684bf", "#fcfcfa", "#ec8976", "#a31720"], 257
)
EXAMPLES = [("MA0139.1", "CTCF", BLUE), ("MA0729.1", "RARA", RED)]
COLUMNS = [(12, 250), (275, 727), (752, 1068)]

mpl.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "font.size": 11.5,
        "text.color": INK,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.75,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.pad": 2.3,
        "ytick.major.pad": 2.3,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "OncoTracerGraphicalAbstract",
        "lines.solid_capstyle": "butt",
    }
)
fig = plt.figure(figsize=(W / 72, H / 72))
page = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
page.set_axis_off()


def axes(x, y, w, h):
    return fig.add_axes([x / W, (H - y - h) / H, w / W, h / H])


def text(x, y, s, size=12, bold=False, color=INK, align="center", **opts):
    return page.text(
        x,
        y,
        s,
        size=size,
        color=color,
        weight="bold" if bold else "normal",
        ha=align,
        va="center",
        zorder=12,
        **opts,
    )


def line(x, y, u, v, c=INK, width=0.8):
    page.plot([x, u], [y, v], color=c, lw=width, zorder=1)


def arrow(x, y, u, v, color=INK):
    page.annotate(
        "",
        xy=(u, v),
        xytext=(x, y),
        arrowprops=dict(arrowstyle="-|>", color=color, shrinkA=0, shrinkB=0, lw=0.9, mutation_scale=9),
    )


def matrix(x, y, w, h, data, cmap):
    """Each measured bin stays an editable vector tile in both the PDF and SVG."""
    values = np.asarray(data)
    assert np.isfinite(values).all() and values.min() >= 0 and values.max() <= 1
    dy, dx = h / len(values), w / values.shape[1]
    for (i, j), rgba in zip(np.ndindex(values.shape), cmap(values.astype(float)).reshape(-1, 4)):
        page.add_patch(Rectangle((x + j * dx, y + i * dy), dx + 0.035, dy + 0.035, color=rgba, lw=0))
    page.add_patch(Rectangle((x, y), w, h, fill=False, ec="#777777", lw=0.47))


def headings():
    for y, titles in [
        (
            15.5,
            [
                "Low-pass nanopore sequencing",
                "Estimating blood cell fractions",
                "Leukemia classification at 0.03×",
            ],
        ),
        (
            242,
            [
                "Copy number and variants",
                "CpG methylation at transcription factor motifs",
                "Replication in 38 leukemia samples",
            ],
        ),
    ]:
        for (left, right), title in zip(COLUMNS, titles):
            text((left + right) / 2, y, title, 15, True)
            line(left, y + 13, right, y + 13, "#64696c", 0.74)
    for x in [262.5, 739.5]:
        line(x, 37, x, 218, RULE, 0.62)
        line(x, 264, x, 418, RULE, 0.62)


def specimens(coverage):
    left, right = COLUMNS[0]
    text(
        131,
        46,
        f"{len(coverage)} libraries   ·   median depth {coverage.mean_depth_x.median():.2f}×",
        12.7,
        True,
    )
    for y, label, cohorts in [
        (71, "Blood or marrow", ["ALL", "AML", "Control"]),
        (94, "CNS tissue", ["CNS"]),
    ]:
        colors = [COHORT[c] for c in cohorts for _ in range((coverage.group == c).sum())]
        text(15, y, f"{label} ({len(colors)})", 12.0, align="left")
        page.scatter(
            135 + np.arange(len(colors)) * 7.36,
            [y] * len(colors),
            c=colors,
            s=31,
            marker="s" if cohorts == ["CNS"] else "o",
            lw=0,
        )
    line(left, 111, right, 111, RULE, 0.55)


def pore():
    """Native strand and aligned reads are schematic. Counts elsewhere are measured."""
    text(55, 127, "Native DNA", 12.5, True)
    text(182, 127, "CpGs on single reads", 12.5, True)
    # The two strands separate above the pore. Only one continues through it.
    y = np.linspace(139, 163, 160)
    x = 10.5 * np.cos((y - 139) * np.pi / 12)
    for i in range(4, 159, 15):
        line(55 - x[i], y[i], 55 + x[i], y[i], "#8da5b9", 0.75)
    for k, cc in enumerate([BLUE, "#79aec9"]):
        for i in range(2):
            part = slice(79 * i, 79 * i + 81)
            page.plot(
                55 + (-1) ** k * x[part],
                y[part],
                lw=2.45,
                c=cc,
                zorder=4 + (i + k) % 2,
                solid_capstyle="round",
            )

    def curve(p, controls, col, width, fill="none"):
        path = Curve([p] + controls, [Curve.MOVETO] + [Curve.CURVE4] * len(controls))
        page.add_patch(
            PathPatch(path, edgecolor=col, facecolor=fill, lw=width, capstyle="round", zorder=3)
        )

    curve((44.5, 163), [(40, 167), (30, 164), (24, 158)], "#79aec9", 2.45)
    curve((65.5, 163), [(66, 170), (55, 167), (55, 176), (55, 191), (53, 194), (66, 197)], BLUE, 2.45)
    for sign in [-1, 1]:
        # Cross-section of the membrane with a central channel.
        inner = 55 + sign * np.arange(22, 44, 4.8)
        for x0 in inner:
            line(x0, 178, x0, 186, "#8091a3", 0.78)
        for yy in [177, 187]:
            page.scatter(inner, [yy] * len(inner), s=13, fc="#d8e0e8", ec="#8091a3", lw=0.5, zorder=3)
        shape = [
            (5, 174),
            (13, 172),
            (20, 170),
            (22, 173),
            (25, 181),
            (12, 178),
            (11, 187),
            (10, 193),
            (7, 194),
            (5, 192),
            (4, 187),
            (5, 179),
            (5, 174),
        ]
        points = [(55 + sign * xx, yy) for xx, yy in shape]
        curve(points[0], points[1:], BLUE, 0.95, "#bad5e6")
    arrow(95, 162, 115, 162)
    calls = ["010011201", "11012001", "020011010", "01110120", "012001011"]
    for i, row in enumerate(calls):
        cx = 129 + (i % 2) * 7 + np.arange(len(row)) * 13.2
        yy = 144 + 10 * i
        line(cx[0] - 6, yy, cx[-1] + 6, yy, "#4c5963")
        for j, val in enumerate(row):
            base(cx[j], yy, int(val))
    for x0, k in [(18, 0), (115, 1), (180, 2)]:
        base(x0, 210, k, 6)
        text(x0 + 9, 210, ["Unmodified", "5mC", "5hmC"][k], 11.8, align="left")


def base(x, y, k, size=5.6):
    page.scatter(
        [x],
        [y],
        s=size**2,
        marker=["o", "s", "D"][k],
        fc=["white", RED, VIOLET][k],
        ec=[INK, RED, VIOLET][k],
        lw=0.8,
        zorder=4,
    )


def copy_number():
    tab = pd.read_table(STUDY / "Fig6/source_data/case_genomes.tsv")
    cases = pd.read_table(STUDY / "Fig6/source_data/case_summary.tsv").set_index("sample")
    for j, (sample, tissue) in enumerate([("LocalStudy6f449086d666035d", "AML"), ("LocalStudya2d6a6a8276176f8", "CNS")]):
        d = tab[tab["sample"] == sample]
        y = 273 + j * 80
        text(12, y, f"{sample}  ·  {tissue}", 12.4, True, COHORT[tissue], "left")
        text(250, y, f"{cases.loc[sample,'snvs']:,} SNVs", 12.3, True, align="right")
        a = axes(12, y + 9, 238, 54)
        a.set(xlim=(-12, d.window.max() + 12), ylim=(-1.05, 1.05))
        a.set_axis_off()
        a.axhline(0, c="#b3b7ba", lw=0.7)
        a.vlines(d.groupby("chrom").window.min().values[1:], -1, 1, color=GRID, lw=0.53)
        a.scatter(d.window, d.raw_log2, c="#47525d", s=0.75, alpha=0.67, lw=0)
        # The highlighted windows are descriptive, not additional segment calls.
        regions = [(3, 100, 180), (21, 0, 300)] if j == 0 else [(9, 0, 300), (10, 0, 38), (18, 0, 300)]
        for chrom, start, end in regions:
            z = d[(d.chrom == chrom) & (d.start_0based >= start * 1e6) & (d.end_0based <= end * 1e6)]
            if chrom == 21:
                z = z[z.segment > 0]
            val = z.raw_log2.median()
            a.hlines(
                val, z.window.min(), z.window.max(), color=BLUE if val < 0 else RED, lw=2.45, zorder=5
            )


def blood_inputs():
    # Composition is displayed for all 16 local blood or marrow donors.
    x = pd.read_table(DATA / "layer_inputs.tsv").query("depth==0.03")
    assert x.groupby(["sample", "replicate"]).size().eq(1).all()
    assert x.groupby("sample").size().eq(12).all()
    cols = x.filter(regex="^EB50_").columns
    assert len(cols) == 17
    np.testing.assert_allclose(x[cols].sum(axis=1), 1, atol=1e-6)
    freq = x.groupby(["group", "sample"])[cols].mean()
    freq.columns = freq.columns.str.removeprefix("EB50_")
    info = pd.read_table(STUDY / "Fig4/source_data/figure4_displayed_compositions.tsv")
    key = info.query("domain=='blood' and level=='fine'")[["cell_type", "parent"]].drop_duplicates()
    assert key.cell_type.is_unique and set(key.cell_type) == set(freq.columns)
    # Parent lineages simplify the display only. The fitted model uses all 17 fractions.
    wide = freq.T.groupby(key.set_index("cell_type").parent.to_dict()).sum() * 100
    np.testing.assert_allclose(wide.sum(axis=0), 100, atol=1e-5)
    return wide


def training():
    """The two matrices show the same 20 regions as the input example in Figure 7A."""
    grid = pd.read_table(STUDY / "Fig7/source_data/workflow_inputs.tsv", index_col=[0, 1])
    ref = grid.loc["Reference beta"].to_numpy()
    maps = (grid.loc["Observed sites"].to_numpy() > 0).astype(float)
    d = json.loads((STUDY / "Supp3/provenance/rendering.json").read_text())["training_design"]
    assert ref.shape == (d["blood_types"], 20) and maps.shape == (d["coverage_masks"], 20)
    assert d["training_mixtures"] == 36000 and d["studies"] == 9
    assert d["profiles"] == 247 and d["regions"] == 9496
    assert sorted(d["weights"].values()) == [0.5, 0.5] and set(d["weights"]) == {
        "encoder_decoder",
        "BRM",
    }
    for x, title, caption, col in [
        (327, "Sorted blood cells", f"{d['profiles']} profiles", INK),
        (438, "CpG coverage", f"{d['coverage_masks']} clinical maps", INK),
        (551, "Simulated DNA", f"{d['training_mixtures']:,} mixtures", INK),
        (674, "Encoder–decoder", f"{d['regions']:,} regions", BLUE),
    ]:
        text(x, 46, title, 11.95, True, col)
        text(x, 105, caption, 11.75)
    matrix(285, 59, 84, 34, ref, DIVERGE)
    text(382.5, 76, "+", 20)
    matrix(396, 59, 84, 34, maps, ListedColormap(["#f0f0f0", "#cc7b32"]))
    arrow(484, 76, 504, 76)
    # Schematic colored molecules show a mixture of known composition.
    for i, k in enumerate([0, 1, 0, 2, 1, 0]):
        x = 511 + i % 3 * 5
        yy = 61 + 6 * i
        c = ["#3b78ae", "#d77249", "#468e7e"][k]
        line(x, yy, x + 70, yy, c, 1.2)
        page.scatter(x + np.arange(1, 8) * 8.75, [yy] * 7, s=10.8, c=c, lw=0)
    arrow(597, 76, 625, 76)
    text(611, 64, "Train", 10.65)
    # Node counts in the drawing are illustrative. Model dimensions are in S3.
    layers = [
        np.c_[np.full(n, 632 + 21 * i), 76 + np.linspace(-3.2 * (n - 1), 3.2 * (n - 1), n)]
        for i, n in enumerate([6, 5, 3, 5, 6])
    ]
    for p, q in zip(layers, layers[1:]):
        page.add_collection(
            LineCollection([[a, b] for a in p for b in q], colors="#8794a9", lw=0.43, alpha=0.78)
        )
    for pts, c in zip(layers, [BLUE, BLUE, VIOLET, RED, RED]):
        page.scatter(*pts.T, s=33, c=c, ec="white", lw=0.48, zorder=4)
    line(275, 120, 727, 120, RULE, 0.55)


def composition(wide):
    # The Figure 4 palette denotes display lineages. The classifier sees all 17 types.
    table = pd.read_table(STUDY / "Fig4/source_data/figure4_displayed_compositions.tsv")
    colors = (
        table.query("domain=='blood' and level=='broad'")
        .drop_duplicates("cell_type")
        .set_index("cell_type")
        .color
    )
    groups = wide.columns.get_level_values("group")
    assert list(groups) == ["ALL"] * 6 + ["AML"] * 3 + ["Control"] * 7
    text(323, 136, f"{len(groups)} donors · 0.03×", 11.9, True)
    for i, row in enumerate(["00110111", "10001100", "01011001", "00010001"]):
        xx = 284 + np.arange(len(row)) * 9.5 + i % 2 * 4.75
        yy = 151 + i * 9
        line(xx[0] - 5, yy, xx[-1] + 5, yy, "#4c5963")
        page.scatter(
            xx,
            [yy] * len(row),
            s=23,
            ec=INK,
            fc=[INK if k == "1" else "white" for k in row],
            lw=0.7,
            zorder=2,
        )
    text(320, 193, "CpGs per read", 11.75)
    line(363, 165, 371, 165)
    line(371, 145, 371, 185)
    for yy, label, col in [(145, "Encoder–decoder", BLUE), (185, "Bayesian read mixture", RED)]:
        arrow(371, yy, 384, yy)
        text(451, yy, label, 11.85, True, col)
        line(517, yy, 523, yy, col)
        line(523, yy, 523, 165, col)
    arrow(523, 165, 573, 165)
    text(548, 150, "EB50", 12.5, True, VIOLET)
    text(548, 180, "50:50", 11.7)

    labels = ["B", "T", "NK", "Myeloid", "Progenitor", "Erythroid", "Megakaryocyte"]
    assert set(labels) == set(wide.index) == set(colors.index)
    for group, x, w, name in [
        ("ALL", 581, 52, "ALL"),
        ("AML", 638, 26, "AML"),
        ("Control", 669, 56, "Controls"),
    ]:
        donors = wide.loc[labels, groups == group].T.to_numpy() / 100
        text(x + w / 2, 136, name, 11.7, True, COHORT[group])
        for i, donor in enumerate(donors):
            y = 185
            for subtype, val in zip(labels, donor, strict=True):
                page.add_patch(
                    Rectangle(
                        (x + i * w / len(donors), y - 40 * val),
                        w / len(donors) - 1,
                        40 * val,
                        fc=colors[subtype],
                        ec="none",
                    )
                )
                y -= 40 * val
            assert np.isclose(y, 145)
        line(x - 0.25, 185.4, x + w - 0.6, 185.4)
    text(653, 196, "17 types · 7 lineages", 11.6)
    for x, key, label in zip(
        [276, 326, 375, 410, 470, 550, 620],
        labels,
        ["B cells", "T cells", "NK", "Myeloid", "Progenitors", "Erythroid", "Megakaryocytes"],
    ):
        page.add_patch(Rectangle((x, 210), 8, 8, fc=colors[key], ec="none"))
        text(x + 11, 214, label, 11.1, align="left")


def classification(coverage):
    root = STUDY / "analyses/depth_benchmark/paired"
    scores = pd.read_table(root / "augmentation.tsv").query("metric=='macro_f1'").set_index("task")
    public = pd.read_table(STUDY / "analyses/external_methylomes/results/transfer_summary.tsv")
    external = public.query("task=='Three classes'").set_index("truth").cases
    for y, label, values in [(44, "This Study", coverage.groupby("group").donor.nunique()),
                              (63, "GSE280090", external)]:
        text(752, y, label, 12, True, align="left")
        for x, group, name in [(873, "ALL", "ALL"), (939, "AML", "AML"), (1028, "Control", "controls")]:
            text(x, y, f"{int(values.get(group, 0))} {name}", 12, True, COHORT[group])
    line(752, 77, 1068, 77, RULE, .55)
    series = [("local", "Local", 752, "#a11932"), ("augmented", "Local + GSE280090", 811, "#12396f")]
    for _, name, x, color in series:
        page.add_patch(Rectangle((x, 87), 10, 8, fc=color, ec="none"))
        text(x+14, 91, name, 11.6, True, align="left")
    text(1068, 91, "Mean macro F1", 11.6, True, align="right")
    shown = [("ALL vs controls", "ALL vs controls"), ("AML vs controls", "AML vs controls"),
             ("Three classes", "ALL, AML, controls")]
    for j, (task, label) in enumerate(shown):
        y = 120 + j * 39
        text(752, y, label, 12.2, True, align="left")
        for offset, (field, _, _, color) in zip([-7,7], series):
            pct = scores.loc[task,field]
            page.add_patch(Rectangle((873, y+offset-5), 1.55*pct, 10, fc=color, ec="none"))
            text(1068, y+offset, f"{pct:.1f}%", 12, True, color, "right")
    return scores.loc[[name for name,_ in shown], ["local","augmented"]].round(1).to_dict()


def profiles(donors):
    tab = pd.read_table(DATA / "tf_profiles.tsv")
    text(278, 271, "Native depth", 11.6, True, align="left")
    text(563, 271, "100%", 10.4, align="left")
    text(483, 271, "0%", 10.4, align="right")
    matrix(488, 267.5, 70, 7, np.linspace(0, 1, 65)[None, :], DIVERGE)
    for j, (matrix_id, name, col) in enumerate(EXAMPLES):
        v = tab[tab["sample"].isin(donors) & tab.matrix.eq(matrix_id)]
        # Within a donor, aggregate individual CpG calls before taking the cohort median.
        z = v.groupby(["sample", v.offset_bp // 100 * 100 + 50])[["m", "h", "n"]].sum()
        assert z.n.gt(0).all()
        pct = (100 * (z.m + z.h) / z.n).unstack().loc[donors]
        assert pct.shape == (16, 30) and not pct.isna().any().any()
        q = pct.quantile([0.25, 0.5, 0.75])
        x = q.columns.to_numpy() / 1000
        left, width = 324 + 216 * j, 181
        text(left + width / 2, 271, name, 13.3, True, col)
        matrix(left, 283, width, 33, pct.to_numpy() / 100, DIVERGE)
        a = axes(left, 321, width, 70)
        a.set(xlim=(-1.5, 1.5), ylim=(45, 100), xticks=[-1.5, 0, 1.5], yticks=[50, 65, 80, 95])
        a.set_xticklabels(["−1.5", "0", "+1.5"])
        a.tick_params(labelsize=10.8, labelleft=(j == 0), left=(j == 0))
        a.spines["left"].set_visible(j == 0)
        a.set_axisbelow(True)
        a.grid(axis="y", color=GRID, lw=0.58)
        a.axvspan(-0.1, 0.1, color="#e7e9eb", lw=0)
        a.fill_between(x, q.loc[0.25], q.loc[0.75], color=col, lw=0, alpha=0.25)
        a.plot(x, q.loc[0.5], lw=1.8, color=col, marker="o", ms=2.45, mew=0)
    text(293, 299.5, f"{len(donors)} donors", 10.75, True)
    text(282, 361, "Modified CpGs (%)", 11.6, True, rotation=90)
    text(522, 418, "Distance from motif center (kb)", 12.2, True)


def replication():
    z = pd.read_table(STUDY / "analyses/external_methylomes/results/motifs.tsv").query(
        "mark=='pooled'"
    )
    signature = (z.q_local < 0.05) & (z.q < 0.05) & (z.effect_pp_local * z.effect_pp > 0)
    assert signature.equals(z.both_supported) and set(z.study) == {"GSE280090"}
    total, found, repeated = len(z), (z.q_local < 0.05).sum(), signature.sum()
    assert (total, found, repeated) == (754, 648, 630) and z.donors.eq(38).all()
    a = axes(789, 267, 125, 125)
    a.set(xlim=(-35, 18), ylim=(-35, 18), xticks=[-30, -15, 0, 15], yticks=[-30, -15, 0, 15])
    a.tick_params(labelsize=10.75)
    a.axhline(0, lw=0.7, c=GRID)
    a.axvline(0, lw=0.7, c=GRID)
    a.plot([-35, 18], [-35, 18], c="#9fa4a7", lw=0.85, ls=(0, (3, 2)))
    palette = [
        ("#92999e", ~signature, "Other motifs"),
        (BLUE, signature & (z.effect_pp < 0), "Lower at center"),
        (RED, signature & (z.effect_pp > 0), "Higher at center"),
    ]
    for color, mask, _ in palette:
        a.scatter(
            z.effect_pp_local[mask],
            z.effect_pp[mask],
            fc=color,
            ec="white",
            lw=0.22,
            s=9.3,
            alpha=0.85,
            zorder=4,
        )
    for (matrix_id, name, color), pos in zip(EXAMPLES, [(-23, -7), (8, -8.5)]):
        t = z.loc[z.matrix == matrix_id].iloc[0]
        coords = t.effect_pp_local, t.effect_pp
        assert t.both_supported
        a.scatter(*coords, s=40, c=color, ec="white", lw=0.95, zorder=7)
        a.annotate(
            name,
            coords,
            xytext=pos,
            color=color,
            size=10.8,
            weight="bold",
            ha="center",
            va="center",
            arrowprops=dict(arrowstyle="-", color=color, lw=0.95, shrinkB=3.5),
            zorder=6,
        )
    text(757, 329, "GSE280090 (pp)", 11.9, True, rotation=90)
    text(850, 418, "This Study (pp)", 12, True)
    text(998, 281, f"{repeated} of {found}", 22, True)
    text(998, 303, "motif differences", 12.6, True)
    text(998, 319, "replicated", 12.8, True)
    line(930, 334, 1067, 334, RULE, 0.53)
    text(998, 349, f"All {total} motifs", 12.3, True)
    for i, (col, mask, desc) in enumerate(palette[1:] + palette[:1]):
        y = 370 + 20 * i
        page.scatter(937, y, s=38, color=col, lw=0)
        text(947, y, desc, 11.5, align="left")
        text(1065, y, f"{mask.sum()}", 11.7, True, col if i < 2 else INK, "right")


LEGEND = """Cell composition and motif methylation from low-pass nanopore sequencing. Each cohort symbol represents one of 27 libraries from 26 donors. On the schematic reads, open circles mark unmodified cytosines, red squares mark 5-methylcytosine (5mC) and purple diamonds mark 5-hydroxymethylcytosine (5hmC). In the model diagram, filled black circles indicate either modification. Genome profiles show median log₂ copy ratios in 1-Mb windows. Blue and red segments indicate selected relative losses and gains. Single-nucleotide variants (SNVs) include germline variation. CNS denotes central nervous system.

We combined 247 methylation profiles from nine studies with 12 clinical coverage maps to simulate 36,000 blood DNA mixtures of known composition for encoder–decoder training. The matrices show methylation from sorted cells and clinical coverage (orange) in 20 regions. EB50 averages the encoder–decoder and Bayesian read mixture estimates. Each bar groups 17 cell types into seven lineages for one donor, averaged across 12 subsamples at 0.03×. NK denotes natural killer cells.

We used the 17 EB50 fractions to classify acute lymphoblastic leukemia (ALL) and acute myeloid leukemia (AML) separately against controls and in a three-class analysis. Each fit held out one local donor. Red bars show training on the remaining local donors and blue bars add the corresponding GSE280090 cases. Public CpG counts were thinned to match the local call budget at 0.03×. Bars show mean macro F1 across 12 subsamples of the same donors. The public series has no controls. All comparisons are exploratory (Supplementary Fig. 5G).

Heatmaps show the percentage of CpG calls carrying either modification in 100-bp bins at native depth, with one row per blood or marrow donor. Lines show medians, bands the middle 50% and shading the central 200 bp of predicted CTCF and RARA motifs. Each point compares mean center minus flank methylation in percentage points (pp) for one motif. Flanks lie 1.4–1.5 kb from the center. Of 648 locally significant motifs, 630 differed in the same direction at a false discovery rate below 5% in both cohorts. Gray marks the other 124 motifs. The dashed line marks equality. These regional differences do not establish factor binding or disease specificity.
"""


def main(output=ART, stem="Graphical_Abstract", *, include_png=False):
    output.mkdir(parents=True, exist_ok=True)
    coverage = pd.read_table(DATA / "tf_coverage.tsv")
    wide = blood_inputs()
    donors = wide.columns.get_level_values("sample")
    assert (len(coverage), coverage.donor.nunique(), len(donors)) == (27, 26, 16)
    assert coverage.group.value_counts().to_dict() == {"ALL": 6, "AML": 3, "Control": 7, "CNS": 11}
    assert set(donors) == set(coverage.loc[coverage.group.ne("CNS"), "sample"])
    headings()
    specimens(coverage)
    pore()
    training()
    composition(wide)
    scores = classification(coverage)
    profiles(donors)
    copy_number()
    replication()
    for ext in (["pdf", "svg", "png"] if include_png else ["pdf", "svg"]):
        fig.savefig(
            output / f"{stem}.{ext}",
            dpi=300,
            metadata={
                "Title": "Cell composition and motif methylation from low-pass nanopore sequencing"
            },
        )
    (output / f"{stem}_legend.txt").write_text(LEGEND)
    print(
        f"{len(coverage)} libraries, {len(donors)} blood donors, 12 draws per donor. Mean macro F1",
        scores,
    )


if __name__ == "__main__":
    main()
