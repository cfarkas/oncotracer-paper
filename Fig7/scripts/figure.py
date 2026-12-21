"""Methylation haplotypes, factor-associated regions and single-cell references.

Coordinates used for drawing are in page units, measured from the upper left.
Each panel has a fixed crop so that the full plate and its separate panels agree.
"""

import sys
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.stats import spearmanr

from output_paths import BASE, FIGURE, EXPANDED

sys.path.insert(0, str(FIGURE.parent / "Fig5/scripts"))
from paper_panels import Page
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from matplotlib.patches import Polygon, Rectangle
import matplotlib as mpl

OUT = BASE / "source_data"
from workflow import draw as workflow, HEIGHT

WIDTH = 1280


# Allow space for the workflow without changing the result rows or their order.
class Plate(Page):
    W = WIDTH


X = WIDTH / 1120
body = {
    "B": (0, 0, 374, 418),
    "C": (374, 0, 748, 418),
    "D": (748, 0, 1120, 418),
    "E": (0, 418, 395, 692),
    "F": (395, 418, 832, 692),
    "G": (832, 418, 1120, 692),
    "H": (0, 692, 335, 1089),
    "I": (335, 692, 1120, 1089),
    "J": (0, 1089, 802, 1774),
    "K": (802, 1089, 1120, 1774),
}

bounds = {"A": (0, 0, WIDTH, HEIGHT)}
bounds.update(
    {key: (X * x1, HEIGHT + y1, X * x2, HEIGHT + y2) for key, (x1, y1, x2, y2) in body.items()}
)
f = Plate(7, HEIGHT + 1774, bounds)
f.folder = BASE


def axes(x, y, w, h):
    return f.axes(X * x, HEIGHT + y, X * w, h)


def text_at(x, y, *args, **kwargs):
    return f.label(X * x, HEIGHT + y, *args, **kwargs)


S = f.SCALE
mpl.rcParams.update({"font.family": "Liberation Sans", "axes.unicode_minus": True})
RED = "#b42d28"
BLUE = "#397aaa"
MISSING = "#d9d9d9"
DIVERGE = LinearSegmentedColormap.from_list(
    "methylation", ["#302a72", "#6684bf", "#fcfcfa", "#ec8976", "#a31720"], 257
)
LINK = LinearSegmentedColormap.from_list(
    "linkage", ["#14006c", "#5065cf", "#ffffff", "#ff3830", "#850000"], 257
)
CALLS = ListedColormap([MISSING, "#ffffff", "#121212"])
COHORT = {
    "Control": "#4d9c65",
    "ALL": "#49629d",
    "AML": "#bd4a37",
    "CNS": "#855494",
    "External": "#d69936",
}
CELLS = {
    "B": ("B cells", "#cb4641"),
    "Mono_1": ("Monocytes 1", "#4177ac"),
    "Mono_2": ("Monocytes 2", "#7db6cb"),
    "NK": ("NK cells", "#e79931"),
    "T_CD4+": ("CD4+ T cells", "#53a365"),
    "T_CD8+": ("CD8+ T cells", "#8963a0"),
}


def data(name, **kw):
    return pd.read_table(OUT / (name + ".tsv"), **kw)


def label(x, y, s, size=12, **kw):
    return text_at(x, y, s, size, color="black", align="center", **kw)


def bare(x, y, w, h):
    ax = axes(x, y, w, h)
    ax.set_axis_off()
    return ax


def rect(x, y, w, h, c, ec="none", lw=0.4, z=3):
    f.fig.add_artist(
        Rectangle(
            (x * X / f.W, 1 - (HEIGHT + y + h) / f.H),
            w * X / f.W,
            h / f.H,
            facecolor=c,
            edgecolor=ec,
            lw=lw * S,
            zorder=z,
            transform=f.fig.transFigure,
        )
    )


def gradient(x, y, w, title, lo, hi, cmap=DIVERGE):
    label(x + w / 2, y - 10, title, 11.5)
    bare(x, y, w, 7).imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=cmap)
    for dx, val in [(0, lo), (w / 2, (lo + hi) / 2), (w, hi)]:
        label(x + dx, y + 15, f"{val:g}".replace("-", "−"), 10.5)


def section(x0, x1, y, title):
    rect(x0, y, x1 - x0, 0.75, "black")
    label((x0 + x1) / 2, y - 9, title, 11.9)


def same_read(x, block):
    """Plot the read underlying each tested donor pattern, including missing flanks."""
    r = data("annotated_blocks").set_index("block").loc[block]
    table = data("block_reads").query("block==@block")
    pairs = data("read_linkage").query("block==@block")
    mat = table.pivot(index="donor", columns="col", values="state")
    i = (mat.iloc[:, 6:11] > 0).sum(axis=1) * 100 + (mat > 0).sum(axis=1)
    a = mat.loc[i.sort_values(kind="stable").index].to_numpy()
    m = np.where(a < 0, np.nan, (a > 0).astype(float))
    pos = table.groupby("col").pos.first()
    k = pos.searchsorted(r.start)
    end = pos.searchsorted(r.end)
    left = x + 60
    w = 17 * 17
    step = w / 17
    label(x + 200, 15, f"chr{r.chrom}:{pos.min()+1:,}–{pos.max()+2:,}  (17 CpGs)", 14.0)
    # A bracket marks the full merged interval. Red guide lines denote the five-site core.
    z0 = left + k * step
    z1 = left + end * step
    label(x + 197, 36, r.nearest_TSS, 13, style="italic")
    label(x + 198, 52, f"chr{r.chrom}:{r.start+1:,}–{r.end:,}  ({int(r.cpgs)} CpGs)", 11.5)
    rect(x + 79, 26, 237, 36, "none", "#ba88c6", 0.8)
    for src, dst in [(x + 79, z0), (x + 316, z1)]:
        f.fig.add_artist(
            mpl.lines.Line2D(
                [src * X / f.W, dst * X / f.W],
                [1 - (HEIGHT + 62) / f.H, 1 - (HEIGHT + 73) / f.H],
                color=RED,
                ls=":",
                lw=0.75 * S,
                transform=f.fig.transFigure,
            )
        )
    ax = bare(left, 73, w, 108)
    ax.imshow(np.minimum(a, 1), aspect="auto", interpolation="nearest", vmin=-1, vmax=1, cmap=CALLS)
    for j in range(1, len(a)):
        rect(left, 73 + j * 108 / len(a) - 0.15, w, 0.30, "#bfbfbf")
    rect(left, 73, w, 108, "none", "#959595", 0.45)
    controls = int(mat.index.str.startswith("CTRL").sum())
    label(x + 13, 127, "Read haplotypes", 12.1, rotation=90)
    label(x + 28, 127, f"Patients ({len(a) - controls})", 11.3, rotation=90)
    noun = "control" if controls == 1 else "controls"
    label(x + 42, 127, f"+ {noun} ({controls})", 11.3, rotation=90)
    bars = axes(left, 185, w, 42)
    bars.bar(np.arange(17), np.nanmean(m, 0), color="#17639a", width=0.90)
    bars.set(
        xlim=(-0.5, 16.5), ylim=(0, 1.02), xticks=[], yticks=[0, 0.5, 1], yticklabels=["0", "0.5", "1"]
    )
    bars.tick_params(labelsize=9.5 * S, length=2 * S, pad=2 * S)
    bars.spines[["right", "top"]].set_visible(False)
    label(x + 17, 205, "Mean β", 10.7, rotation=90)
    rect(z0, 232, z1 - z0, 5, "#078855")
    for col in (6, 11):
        rect(left + col * step - 0.45, 73, 0.9, 165, "#d7443e")
    ax = bare(left, 240, w, w / 2)
    ax.set(xlim=(-0.5, 16.5), ylim=(-8.5, 0))
    for row in pairs.itertuples():
        u = (row.i + row.j) / 2
        v = (row.i - row.j) / 2
        color = LINK((1 + row.signed_r2) / 2) if np.isfinite(row.signed_r2) else MISSING
        ax.add_patch(
            Polygon(
                [[u - 0.5, v], [u, v + 0.5], [u + 0.5, v], [u, v - 0.5]], fc=color, ec=color, lw=0.3
            )
        )
    ax.add_patch(Polygon([[6, 0], [8, -2], [10, 0]], fill=False, ec="black", lw=0.9 * S, clip_on=False))
    label(x + 28, 249, "Linkage", 11.2)
    for j, (s, c) in enumerate(
        [("Modified", "#121212"), ("Unmodified", "white"), ("No call", MISSING)]
    ):
        rect(x + 25, 341 + j * 15, 10, 10, c, "#888888")
        text_at(x + 40, 346 + j * 15, s, 11.0)
    gradient(x + 247, 361, 103, "Signed r²", -1, 1, LINK)
    rect(x + 116, 397, 20, 4, "#078855")
    text_at(x + 142, 398, "Candidate block", 11.4)


def candidates():
    b = data("annotated_blocks").query("~segmental_duplication").set_index("block")
    prof = data("block_read_patterns", dtype={"haplotype": str}).query('study=="This Study"')
    mat = prof.pivot(index="unit", columns="block", values="haplotype")[b.index]

    def short(s):
        return "LocalStudy2b1655ada856ede9" if s in ["LocalStudy64b2f616913a1491", "LocalStudyedcb7f25ddedac4a"] else s.split(".")[0]

    keys = lib[lib.study == "This Study"].copy()
    keys["unit"] = keys["sample"].map(short)
    keys = keys.drop_duplicates("unit").set_index("unit")
    mat = mat.loc[keys.index]
    controls = int(keys.cohort.eq("Control").sum())
    label(950, 14, f"Candidate blocks   ·   Patients ({len(keys)-controls}) + controls ({controls})", 13.3)
    y = 73
    h = 290
    left = 854
    w = 249
    ax = bare(left, y, w, h)
    # Keep five separate calls per interval. Absent libraries are grey, including controls.
    calls = np.array(
        [[int(v) if v != "-" else -1 for v in "".join(row)] for row in mat.fillna("-----").values]
    )
    ax.imshow(calls, aspect="auto", cmap=CALLS, vmin=-1, vmax=1, interpolation="nearest")
    for j, k in enumerate(b.index):
        label(left + (j + 0.5) * w / 6, 47, b.loc[k, "nearest_TSS"], 10.9, style="italic", rotation=48)
        if j:
            rect(left + j * w / 6 - 1.6, y, 3.2, h, "white")
    for j, s in enumerate(mat.index):
        dy = y + h * (j + 0.5) / len(mat)
        name = keys.loc[s, "sample"] if s != "LocalStudy2b1655ada856ede9" else s
        text_at(left - 16, dy, name, 10.5, align="right")
        rect(left - 12, dy - h / 52, 8, h / 26, COHORT[keys.loc[s, "cohort"]])
        if j:
            rect(left, dy - h / 52 - 0.28, w, 0.56, "white")
    rect(left, y, w, h, "none", "#999999", 0.4)
    for j, (key, c) in enumerate(list(COHORT.items())[:4]):
        dx = 787 + 81 * j
        rect(dx, 375, 9, 9, c)
        text_at(dx + 14, 379, key, 11.6)
    for j, (key, c) in enumerate(
        [("Modified", "black"), ("Unmodified", "white"), ("No call", MISSING)]
    ):
        dx = 792 + 102 * j
        rect(dx, 394, 9, 9, c, "#888888")
        text_at(dx + 14, 398, key, 11.5)


lib = data("same_read_summary")
lib = lib.sort_values(
    "cohort", key=lambda x: x.map({k: i for i, k in enumerate(COHORT)}), kind="stable"
)


# Oxford Nanopore's Barcoded_WGS_barcodes.csv assigns these codes in run 1.
# Later runs have different barcode numbers and are pooled upstream by specimen.
PUBLIC_IDS = dict(zip([f"REP1_barcode0{i}" for i in range(1, 5)], ["VQL", "6RC", "FLU", "CAF"]))


def patterns():
    from cpg_order import analyze, leukemia_comparison, switches

    counts = data("pattern_counts", dtype={"haplotype": str})
    people, tests = analyze(counts, data("library_checks"), PUBLIC_IDS)
    clinical = pd.read_table(
        FIGURE.parent / "Fig5/source_data/clinical.tsv",
        usecols=["sample", "donor", "clinical_group", "specimen"],
    )
    comparison = leukemia_comparison(people, counts, clinical)
    specimen = clinical[["donor", "specimen"]].drop_duplicates().set_index("donor").specimen
    people["specimen"] = people.unit.map(specimen).fillna("Public tumor")
    for table, name in [(people, "switch_order"), (tests, "switch_order_tests"),
                        (comparison, "leukemia_vs_controls")]:
        table.to_csv(OUT / (name + ".tsv"), sep="\t", index=False, float_format="%.11g")

    label(206, 435, "Five-CpG patterns in acute leukemia", 14)
    ink = "#19242d"
    key = bare(0, 448, 395, 20)
    key.set(xlim=(0, 395), ylim=(0, 20))
    for x, color, mark, title in [
        (14, ink, "o", "Modified"), (88, "white", "o", "Unmodified"),
        (220, COHORT["Control"], "o", "Control"), (281, COHORT["ALL"], "D", "ALL"),
        (335, COHORT["AML"], "^", "AML"),
    ]:
        key.scatter(x, 10, marker=mark, s=52*S*S, facecolor=color,
                    edgecolor=ink if color == "white" else color, linewidth=0.8*S)
        text_at(x + 8, 458, title, 11.4)

    # Each example has two modified sites, but the test includes every mixed window.
    label(93, 484, "Blood · leukemia vs. controls", 12.3, weight="bold")
    label(42, 510, "Switches", 11.3)
    label(105, 510, "Δ (pp)", 11.3)
    label(153, 510, "Adj. P", 11.3)
    top, height = 522, 136
    dots = bare(0, top, 80, height)
    dots.set(xlim=(0, 80), ylim=(4.5, 0.5))
    for k, bits in enumerate(["11000", "01100", "10100", "01010"], 1):
        assert switches(bits) == k
        y = top + (k - .5)*height/4
        rect(9, y - height/8, 167, .7, "#b5bfc3")
        emphasis = "bold" if k == 2 else "normal"
        label(14, y, str(k), 12.6, weight=emphasis)
        x = np.arange(5)*11.8+28
        dots.plot([x[0],x[-1]], [k,k], color=ink, lw=1.1*S)
        dots.scatter(x, np.full(5, k), s=72*S*S, edgecolors=ink, linewidths=S,
                     facecolors=[ink if bit=="1" else "white" for bit in bits], zorder=3)
        row = comparison.iloc[k-1]
        delta = f"{row.leukemia_minus_control_pp:+.2f}".replace("-", "−")
        label(105, y, delta, 12.5, weight=emphasis)
        label(153, y, f"{row.p_holm:.3f}", 12.5, weight=emphasis)
    rect(9, top+height, 167, .7, "#b5bfc3")

    # Only blood has a matching control group. Marrow is shown for context.
    label(299, 484, "Two switches", 12.3, weight="bold")
    ax = axes(235, 502, 148, 132)
    subset = people.query("switches == 2 and cohort in ['Control','ALL','AML']")
    groups = [
        subset[subset.cohort == "Control"],
        subset[(subset.cohort != "Control") & (subset.specimen == "Peripheral blood")],
        subset[subset.specimen == "Bone marrow"],
    ]
    for i, group in enumerate(groups):
        group = group.sort_values("difference_pp")
        offsets = np.array([0, -.17, .17, -.28, .28, -.07, .08])[:len(group)]
        ax.plot([i-.33,i+.33], [group.difference_pp.mean()]*2, lw=1.55*S,
                color="black", zorder=1, solid_capstyle="butt")
        for offset, row in zip(offsets, group.itertuples()):
            marker = {"Control":"o", "ALL":"D", "AML":"^"}[row.cohort]
            ax.scatter(i+offset, row.difference_pp, marker=marker, s=59*S*S,
                       color=COHORT[row.cohort], edgecolors="#20252a", linewidth=.55*S, zorder=3)
    ax.set(xlim=(-.53,2.53), ylim=(-6.6,-3.65), yticks=[-6.5,-6,-5.5,-5,-4.5,-4],
           ylabel="Observed − expected (pp)")
    ax.set_xticks([0,1,2], [f"{name}\n({len(g)})" for name,g in zip(["Control","Blood","Marrow"],groups)])
    ax.tick_params(axis="x", length=0, pad=4*S)
    ax.spines[["right", "top"]].set_visible(False)
    section(287, 381, 686, "Leukemia")


def donors(frame):
    d = frame.merge(lib[["sample", "cohort"]])
    d["unit"] = d["sample"].replace({"LocalStudyedcb7f25ddedac4a": "LocalStudy2b1655ada856ede9", "LocalStudy64b2f616913a1491": "LocalStudy2b1655ada856ede9"})
    return d.groupby(["factor", "cohort", "unit"], as_index=False)[
        ["difference", "flank_switches", "site_switches"]
    ].mean()


switch = data("switch_tests").set_index("factor")
matched = donors(data("matched_switches").query("eligible"))
pool = data("supercell_factors")
pool = pool[pool.factor.isin(pool.groupby("factor").regions.min().loc[lambda x: x >= 25].index)]
variance = (
    pool.groupby(["cell", "factor"])
    .regional_shift_pp.mean()
    .unstack()
    .std()
    .sort_values(ascending=False)
)
order = variance.index[variance.index.isin(switch.index)]


def paired():
    # Select factors in a separate single-cell reference, never by the local test statistic.
    label(617, 435, "Changes in modification between neighboring CpGs", 14)
    for j, (name, c) in enumerate([("Factor sites", RED), ("Matched flanks", BLUE)]):
        rect(514 + j * 107, 452, 11, 11, "white", c, 1)
        rect(514 + j * 107, 457, 11, 1, c)
        text_at(532 + j * 107, 458, name, 11.6)
    ax = axes(450, 479, 370, 147)
    rng = np.random.default_rng(561)
    chosen = order[:8]
    d = matched.query("cohort != 'External'")
    for j, k in enumerate(chosen):
        a = d[d.factor == k]
        for delta, col, c in [(-0.20, "site_switches", RED), (0.20, "flank_switches", BLUE)]:
            vals = a[col].to_numpy()
            ax.boxplot(
                vals,
                positions=[j + delta],
                widths=0.31,
                patch_artist=True,
                boxprops=dict(edgecolor=c, facecolor="white", lw=S * 0.9),
                showfliers=False,
                medianprops=dict(color=c, lw=S * 1.1),
                whiskerprops=dict(color=c, lw=0.85 * S),
                capprops=dict(color=c, lw=0.85 * S),
            )
            ax.scatter(
                j + delta + rng.uniform(-0.128, 0.128, len(vals)),
                vals,
                s=6 * S * S,
                color=c,
                alpha=0.64,
                edgecolors="none",
                zorder=3,
            )
    ax.set(ylabel="Switches per mixed read", xlim=(-0.6, len(chosen) - 0.4))
    ax.set_xticks(range(len(chosen)), chosen, rotation=52, ha="right", rotation_mode="anchor")
    ax.spines[:].set_linewidth(0.65 * S)
    return chosen


def compare():
    label(990, 435, "Switches at sites vs. flanks", 13.9)
    ax = axes(887, 471, 216, 168)
    significant = switch.q < 0.05
    lim = (-0.16, 0.045)
    ax.plot(lim, lim, c="#888888", lw=0.8 * S, ls="--", zorder=1)
    for fun in [ax.axvline, ax.axhline]:
        fun(0, color="#aaa", lw=0.6 * S, ls=":", zorder=1)
    for j, (which, c, title) in enumerate(
        [(significant, RED, "q < 0.05"), (~significant, BLUE, "q ≥ 0.05")]
    ):
        n = int(which.sum())
        ax.scatter(
            switch.loc[which, "median"],
            switch.loc[which, "external_median"],
            s=24 * S * S,
            color=c,
            edgecolors="white",
            alpha=0.88,
            linewidths=0.45 * S,
        )
        rect(886 + 109 * j, 450, 9, 9, c)
        text_at(899 + 109 * j, 454, f"{title} ({n})", 10.9)
    ax.set(
        xlim=lim,
        ylim=lim,
        xticks=[-0.15, -0.1, -0.05, 0],
        yticks=[-0.15, -0.1, -0.05, 0],
        xlabel="This Study",
        ylabel="Public EPI2ME",
    )
    rho = spearmanr(switch["median"], switch.external_median).statistic
    ax.text(0.055, 0.91, f"ρ = {rho:.2f}", transform=ax.transAxes, fontsize=S * 11.8)
    for name, dx, dy in [("STAT2", 0, 6), ("EOMES", -3, -16)]:
        q = switch.loc[name]
        ax.annotate(
            name,
            (q["median"], q.external_median),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="left" if name == "STAT2" else "center",
            fontsize=9.7 * S,
        )


def single_cells():
    d = data("reference_cells")
    g = data("supercells")
    label(179, 709, "Blood cells  (GSE303678)", 14)
    ax = axes(40, 729, 280, 291)
    for j, (cell, (name, c)) in enumerate(CELLS.items()):
        z = d[d.cell == cell]
        ax.scatter(z.x, z.y, s=4 * S * S, color=c, alpha=0.30, edgecolors="none")
        z = g[g.majority == cell]
        ax.scatter(z.x, z.y, s=z["size"] * 1.7 * S * S, color=c, edgecolors="white", lw=0.5 * S)
        x = 28 + 101 * (j % 3)
        y = 1046 + 19 * (j // 3)
        rect(x, y - 4, 9, 9, c)
        text_at(x + 14, y, name, 11.5)
    for j, (kind, area, alpha) in enumerate([("Single cell", 6, 0.5), ("Cell group", 47, 1)]):
        y = 0.17 - j * 0.08
        ax.scatter(
            [0.67],
            [y],
            s=area * S * S,
            c="#454545",
            edgecolors="none",
            alpha=alpha,
            transform=ax.transAxes,
        )
        ax.text(0.704, y, kind, fontsize=10.9 * S, va="center", transform=ax.transAxes)
    ax.set(xticks=[], yticks=[], xlabel="t-SNE 1", ylabel="t-SNE 2")
    ax.spines[["right", "top"]].set_visible(False)
    ax.xaxis.labelpad = 3 * S
    ax.yaxis.labelpad = 3 * S


# External RNA measurements choose a common set of rows for I–K. The
# methylation and switch colors still come from their own measurements.
rna = data("monocyte_rna").set_index("factor")
myeloid = rna.index[rna.selected]


def highlight_monocytes(ax):
    ax.axhline(len(myeloid) - .5, color="white", lw=1.35*S, zorder=4)
    for tick in ax.get_yticklabels()[:len(myeloid)]:
        tick.set_fontweight("bold")
        tick.set_color("#00665d")


def pooled():
    g = data("supercells").set_index("group")
    show = myeloid.append(variance.drop(myeloid).index[:24-len(myeloid)])
    a = pool.pivot(index="factor", columns="group", values="regional_shift_pp").loc[show]
    ids = []
    for key in CELLS:
        i = g.index[g.majority == key]
        ids.extend(i[leaves_list(linkage(a[i].T, method="average", optimal_ordering=True))])
    g = g.loc[ids]
    a = a[ids]
    label(653, 710, f"Methylation at factor sites in {len(ids)} blood cell groups", 14)
    gradient(921, 717, 100, "Low    Δ (pp)    High", -14, 14)
    for x, (name, c) in zip([415, 473, 562, 651, 715, 798], CELLS.values(), strict=True):
        rect(x, 727, 9, 9, c)
        text_at(x + 13, 731, name, 11.1)
    left = 418
    w = 611
    top = 758
    h = 310
    ax = axes(left, top, w, h)
    ax.imshow(a, aspect="auto", interpolation="nearest", cmap=DIVERGE, vmin=-14, vmax=14)
    ax.set_yticks(np.arange(len(a)), a.index)
    ax.set_xticks([])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=11.5 * S)
    highlight_monocytes(ax)
    label(1068, 711, "Monocyte RNA", 11.0, weight="bold")
    label(1068, 727, "vs lymphocytes", 10.6)
    label(1068, 745, "Min. ratio", 10.2)
    for i, ratio in enumerate(rna.loc[show,"min_ratio"]):
        ink = "#00665d" if i<len(myeloid) else "#383c40"
        text_at(1068, top+(i+.5)*h/len(a), f"{ratio:.1f}×" if ratio>=.1 else "<0.1×",
                10.7, "bold" if i<len(myeloid) else "normal", ink, "center")
    for key, (name, c) in CELLS.items():
        cols = np.flatnonzero(g.majority == key)
        l = left + cols[0] * w / len(ids)
        ww = len(cols) * w / len(ids)
        rect(l, 745, ww, 10, c)
        if cols[0] > 0:
            rect(l - 0.55, 745, 1.1, top + h - 745, "white")
    a.to_csv(OUT / "plotted_supercells.tsv", sep="\t", float_format="%.7g")


def references():
    # Select rows using single-nucleus variation only. Use identical rows for bulk reads.
    d = data("reference_cell_factors")
    m = (
        d.where(d.eligible)
        .dropna(subset="factor")
        .pivot(index="factor", columns="subtype", values="deviation_pp")
        .dropna()
    )
    groups = [
        (
            "Blood",
            "#a83140",
            "c7-b1 c7-b4 c0-b10 c27-b3 c27-b5 c15-b0 c15-b1 c1-b8 c15-b2 c15-b3 c1-b12 c1-b13".split(),
            "Naïve B|Memory B|Monocyte|NK CD16|NK CD56|Naïve CD4 1|Naïve CD4 2|Memory CD4|Naïve CD8 1|Naïve CD8 2|Effector CD8|MAIT",
        ),
        (
            "CNS non-neuronal",
            "#6c993e",
            "c0-b16 c31-b0 c14-b2 c14-b0 c14-b1 c14-b3 c14-b4 c3-b13 c12-b7 c19-b3".split(),
            "Microglia|Astrocyte|OPC|Oligo 1|Oligo 2|Oligo 3|Oligo 4|Endothelium|Pericyte|Leptomeningeal",
        ),
        (
            "Excitatory neurons",
            "#428db2",
            [f"c10-b{k}" for k in [0, 1, 5, 3, 12, 6, 4, 8, 13, 2, 7, 9, 10, 11]],
            "IT L2/3 1|IT L2/3 2|IT L2/3 3|IT L2/3 4|IT L2/3 5|IT L4|IT L5 1|IT L5 2|ET L5|IT L6|CT L6|L6b|Claustrum|Near-projecting",
        ),
        (
            "Inhibitory neurons",
            "#88508c",
            [f"c16-b{k}" for k in [0, 13, 1, 8, 10, 7, 9, 11, 5, 3, 6, 4, 2, 12]],
            "SNCG 1|SNCG 2|VIP 1|VIP 2|VIP 3|LAMP5 1|LAMP5 2|LAMP5 LHX6|SST 1|SST 2|SST 3|PVALB BC 1|PVALB BC 2|PVALB ChC",
        ),
    ]
    cols = sum([ids for _, _, ids, _ in groups], [])
    names = sum([v.split("|") for *_, v in groups], [])
    assert set(m.columns) == set(cols) and len(cols) == len(names) == 50
    var = (m[cols[:12]].var(axis=1) + m[cols[12:]].var(axis=1)) / 2
    # Keep the original cluster order outside the common RNA-enriched block.
    ranked = var[var.index.isin(switch.index)].nlargest(36).index
    atlas = m.loc[ranked, cols]
    atlas = atlas.iloc[leaves_list(linkage(atlas, method="average", optimal_ordering=True))]
    atlas = pd.concat([m.loc[myeloid,cols],atlas.drop(index=myeloid,errors="ignore")])
    other = ranked[~ranked.isin(myeloid)][:33-len(myeloid)]
    shown = atlas.index.isin(myeloid.append(other))
    value = atlas.loc[shown]
    factors = value.index
    label(326, 1107, "Single-nucleus methylation at factor sites  (GSE326618)", 14)
    gradient(621, 1111, 129, "Centered site–flank β (pp)", -10, 10)
    left = 82
    w = 709
    top = 1164
    h = 514
    ax = axes(left, top, w, h)
    ax.imshow(value, aspect="auto", cmap=DIVERGE, interpolation="nearest", vmin=-10, vmax=10)
    ax.set_yticks(range(len(value)), factors)
    highlight_monocytes(ax)
    ax.set_xticks(range(len(cols)), names, rotation=65, ha="right", rotation_mode="anchor")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=11.2 * S)
    ax.tick_params(axis="y", labelsize=11.7 * S)
    l = left
    for name, c, ids, _ in groups:
        width = w * len(ids) / len(cols)
        label(l + width / 2, 1141, name, 12.1)
        rect(l, 1152, width, 9, c)
        if l != left:
            rect(l - 0.9, 1152, 1.8, h + 12, "white")
        l += width
    pd.DataFrame(dict(subtype=cols, display=names)).to_csv(
        OUT / "state_labels.tsv", sep="\t", index=False
    )
    atlas.assign(displayed=shown).to_csv(
        OUT / "plotted_reference.tsv", sep="\t", float_format="%.7g"
    )
    # The area is the fraction of units that met the coverage criterion in that cohort.
    rows = []
    ax = axes(874, top, 218, h)
    ax.set(xlim=(-0.5, 4.5), ylim=(len(factors) - 0.5, -0.5))
    ax.set_yticks(range(len(factors)), factors)
    highlight_monocytes(ax)
    ax.set_xticks(
        range(5),
        ["Controls", "ALL", "AML", "CNS", "Public EPI2ME"],
        rotation=48,
        ha="right",
        rotation_mode="anchor",
    )
    ax.tick_params(length=0, labelsize=11.7 * S)
    ax.grid(color="#d7d7d7", lw=0.48 * S)
    ax.spines[:].set_linewidth(0.6 * S)
    ax.axvline(3.5, color="#666666", ls="--", lw=0.75 * S)
    label(980, 1104, "Switches in mixed reads", 14)
    for j, (cohort, c) in enumerate(COHORT.items()):
        q = (
            matched.loc[matched.cohort == cohort]
            .groupby("factor")
            .difference.agg(["median", "count"])
            .reindex(atlas.index)
        )
        total = int((lib.cohort == cohort).sum()) - int(cohort == "CNS")
        assert q["count"].max() <= total
        q["total"] = total
        q["cohort"] = cohort
        rows.append(q.assign(displayed=shown))
        q = q.loc[factors]
        ax.scatter(
            np.full(len(factors), j),
            np.arange(len(factors)),
            c=q["median"],
            s=152 * S * S * q["count"] / total,
            cmap=DIVERGE,
            vmin=-0.15,
            vmax=0.15,
            linewidths=0.4 * S,
            edgecolors="#666666",
            zorder=3,
        )
        rect(874 + 218 / 5 * j + 0.7, 1152, 218 / 5 - 1.4, 9, c)
    gradient(841, 1130, 105, "Sites − flanks", -0.15, 0.15)
    label(1041, 1121, "Units with data", 11.3)
    dots = bare(976, 1128, 125, 18)
    for i, frac in enumerate([0.25, 0.5, 1.0]):
        dots.scatter([i * 43 + 7], [9], s=152 * S * S * frac, color="#606060", lw=0)
        text_at(993 + 43 * i, 1137, f"{frac:.0%}", 10.3)
    dots.set(xlim=(0, 125), ylim=(0, 18))
    section(878, 1045, 1756, "This Study")
    pd.concat(rows).to_csv(OUT / "plotted_switches.tsv", sep="\t", float_format="%.7g")


if __name__ == "__main__":
    for letter in bounds:
        f.panel(letter)
    workflow(f, CELLS, DIVERGE)
    same_read(0, 6)
    same_read(374, 5)
    candidates()
    patterns()
    paired()
    compare()
    single_cells()
    pooled()
    references()
    f.save()
