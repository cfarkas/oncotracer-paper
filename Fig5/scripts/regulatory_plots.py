"""Coverage, methylation and ZEB reference peaks across the nanopore cohort."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

from matplotlib.ticker import NullLocator
from matplotlib.colors import LinearSegmentedColormap
from paper_panels import Page, INK, GRAY
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"run_settings/paper_figures"))
from human_genes import FACTOR_NAMES

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "analyses/regulatory_context/results"
BLOOD, CNS = "#a43d20", "#5e418b"
LOW, HIGH = "#2260a0", "#c53d1b"
LOCAL = "#06786f"
STATES = ["#6593ac", HIGH, CNS]
COHORTS = {"Leukemia": BLOOD, "CNS tissue": CNS}
CENTER = LinearSegmentedColormap.from_list(
    "motif", ["#fafafa", "#c3dce1", "#549aa9", "#204f7e", "#29285c"]
)


def overview(f):
    x = f.read("tf_coverage")
    f.panel("A", "CpG coverage at motifs")
    f.panel("B", "Variants within motifs")
    coverage = f.axes(62, 82, 242, 114)
    coverage.set(
        xscale="log",
        yscale="log",
        xlabel="Autosomal depth (×)",
        ylabel="Motif CpGs covered (%)",
        xlim=(0.0002, 5),
        ylim=(0.015, 160),
    )
    coverage.set_xticks([0.001, 0.01, 0.1, 1], ["0.001", "0.01", "0.1", "1"])
    coverage.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    for axis in [coverage.xaxis, coverage.yaxis]:
        axis.set_minor_locator(NullLocator())
    variants = f.axes(411, 82, 245, 114)
    ticks = [0, 10, 100, 1000, 10000, 100000]
    for axis in [variants.xaxis, variants.yaxis]:
        axis.set_ticks(np.log10(1 + np.array(ticks)), ["0", "10", "100", "1k", "10k", "100k"])
    variants.set(
        xlim=(-0.23, 5.68),
        ylim=(-0.25, 5.22),
        xlabel="All single-nucleotide variants",
        ylabel="Variants within motifs",
    )
    by_material = {
        "Peripheral blood": ("Blood", LOW, "o"),
        "Bone marrow": ("Marrow", BLOOD, "s"),
        "Peripheral blood / bone marrow": ("Blood/marrow", LOCAL, "D"),
        "CNS tissue": ("CNS_tissue", f.GROUPS["CNS"], "^"),
    }
    legend = []
    for material, (name, color, marker) in by_material.items():
        v = x[x.material == material]
        legend.append((f"{name}={len(v)}", color, marker, 0))
        coverage.scatter(
            v.mean_depth_x,
            v.core_breadth_pct,
            s=52 * f.SCALE**2,
            c=color,
            marker=marker,
            ec="white",
            lw=0.6 * f.SCALE,
            zorder=4,
        )
    assert sum(x.material.isin(by_material)) == len(x)
    f.legend(166, 56, legend, columns=2, size=10.9)
    legend = []
    for name, color in f.GROUPS.items():
        v = x[x.group == name]
        legend.append((f"{name}={len(v)}", color, "o", 0))
        variants.scatter(
            np.log10(1 + v.snvs),
            np.log10(1 + v.core),
            s=52 * f.SCALE**2,
            c=color,
            ec="white",
            lw=0.6 * f.SCALE,
            zorder=4,
        )
    f.legend(520, 56, legend, columns=2, size=10.9)
    for sid, dx, dy in [("LocalLocal2a9e7f04d339fba9", -29, -1), ("LocalStudy82fd026e552a04d5", 8, 6), ("LocalStudy20879c1ee3b8323a", -52, 6)]:
        r = x[x["sample"] == sid].iloc[0]
        coverage.annotate(
            sid,
            (r.mean_depth_x, r.core_breadth_pct),
            xytext=(dx * f.SCALE, dy * f.SCALE),
            textcoords="offset points",
            fontsize=10 * f.SCALE,
            weight="bold",
            color=by_material[r.material][1],
        )
    case = x[x["sample"] == "LocalStudy6f449086d666035d"].iloc[0]
    variants.annotate(
        case["sample"],
        (np.log10(1 + case.snvs), np.log10(1 + case.core)),
        xytext=(-85 * f.SCALE, 9 * f.SCALE),
        textcoords="offset points",
        fontsize=10.5 * f.SCALE,
        weight="bold",
        color=f.GROUPS["AML"],
        arrowprops=dict(arrowstyle="-", lw=0.9 * f.SCALE, color=f.GROUPS["AML"]),
    )
    e = x[x["sample"] == "LocalLocal2a9e7f04d339fba9"].iloc[0]
    variants.annotate(
        "LocalLocal2a9e7f04d339fba9",
        (np.log10(1 + e.snvs), np.log10(1 + e.core)),
        xytext=(-26 * f.SCALE, 0),
        textcoords="offset points",
        fontsize=10.3 * f.SCALE,
        weight="bold",
        color=f.GROUPS["AML"],
    )


def screen(f):
    f.panel("E", "5mC across 754 motifs")
    f.label(432, 511, "All q ≥ 0.716", 11.6, "bold", GRAY, "right")
    tab = pd.read_table(Path(__file__).resolve().parents[1] / "source_data/cancer_contrasts.tsv")
    tab = tab[tab.mark == "5mC"]
    colors = f.GROUPS
    for j, (one, two) in enumerate(
        [("ALL", "Control"), ("AML", "Control"), ("CNS", "Control"), ("ALL", "CNS")]
    ):
        x = 14 + 218 * (j % 2)
        y = 542 + 101 * (j // 2)
        rows = tab[(tab["first"] == one) & (tab.second == two)].sort_values(["p", "matrix"]).head(3)
        f.label(x, y, f"{one} vs {'Ctrl' if two=='Control' else two}", 12.5, "bold")
        for xx, caption in [(101, one), (145, "Ctrl" if two == "Control" else two), (191, "P")]:
            f.label(
                x + xx,
                y,
                caption,
                11,
                "bold",
                colors.get(caption, colors["Control"] if caption == "Ctrl" else "#131820"),
                "center",
            )
        for i, r in enumerate(rows.itertuples()):
            yy = y + 24 + 22 * i
            f.label(x, yy, r.tf.upper(), 11.8, "bold" if i == 0 else "normal")
            for xx, v in [(101, r.avg1), (145, r.avg2)]:
                a = f.axes(x + xx - 21, yy - 10.9, 42, 21.8)

                a.imshow([[v]], vmin=45, vmax=85, aspect="auto", cmap=CENTER)
                a.set_axis_off()
                f.label(
                    x + xx,
                    yy,
                    f"{v:.1f}",
                    11.2,
                    "bold" if i == 0 else "normal",
                    "white" if v > 65 else "#0b2336",
                    "center",
                )
            f.label(x + 191, yy, f"{r.p:.3f}", 11.5, "normal", align="center")
    f.label(223, 741, "Mean 5mC at motif centers (%)", 11.5, align="center")


def profiles(f):
    f.panel("F", "Reads at predicted binding sites")
    palette = STATES
    f.legend(
        956,
        511,
        [(k, c, "s", 0) for k, c in zip(["Unmodified", "5mC", "5hmC"], palette)],
        columns=3,
        size=10.7,
    )
    folder = Path(__file__).resolve().parents[1] / "source_data"
    tracks = pd.read_table(folder / "cancer_calls.tsv")
    segments = pd.read_table(folder / "cancer_alignments.tsv")
    for j, tf in enumerate(["NR3C1", "NFIX"]):
        d = tracks[tracks.tf == tf]
        ref = d.iloc[0]
        x = 548 + 331 * j
        f.label(
            x + 66,
            541,
            f"{tf}     chr{ref.chrom}:{ref.center+1:,}",
            13.2,
            "bold",
            [LOW, CNS][j],
            align="center",
        )
        a = f.axes(x, 557, 218, 156)
        a.axvspan(-ref.width // 2 + 1, ref.width // 2 + 1, color="#ebba4c", alpha=0.5, lw=0)
        donors = [
            (g, s)
            for g in ["Control", "ALL", "AML", "CNS"]
            for s in sorted(d.loc[d.group == g, "sample"].unique())
        ]
        a.set(
            xlim=(-101, 101),
            ylim=(len(donors) - 0.5, -0.5),
            yticks=np.arange(len(donors)),
            yticklabels=[s for g, s in donors],
            xticks=[-100, -50, 0, 50, 100],
            xlabel="Distance from motif center (bp)",
        )
        a.spines[["top", "left", "right"]].set_visible(False)
        a.tick_params(axis="y", length=0, labelsize=10.6 * f.SCALE)
        for i, ((g, s), label) in enumerate(zip(donors, a.get_yticklabels())):
            label.set_color(f.GROUPS[g])
            label.set_weight("bold")
            if i and g != donors[i - 1][0]:
                a.axhline(i - 0.5, color="#cad6dc", lw=0.95)
            for b in segments[(segments["sample"] == s) & (segments.tf == tf)].itertuples():
                a.plot([b.lo, b.hi], [i, i], lw=2, color="#b5c1c7", solid_capstyle="butt")
            c = d[(d["sample"] == s) & d.offset_bp.between(-100, 98)]
            a.scatter(
                c.offset_bp,
                np.full(len(c), i),
                s=(5.7 * f.SCALE) ** 2,
                marker="s",
                lw=0.45,
                edgecolor="white",
                c=np.array(palette)[c.state - 1],
                zorder=4,
            )


def key(f, x, y):
    f.legend(
        x,
        y,
        [(g, c, m, 1) for (g, c), m in zip(COHORTS.items(), "o^")],
        columns=2,
        size=11.6,
    )


def factors(f):
    f.panel("D", "Methylation around predicted binding sites")
    key(f, 944, 261)
    data = pd.read_table(RESULTS / "profiles.tsv")
    for j, (name, c) in enumerate([("Lower 5mC at the center", LOW), ("Higher 5mC at the center", HIGH)]):
        f.label(315 + 524 * j, 296, name, 13.2, "bold", c, align="center")
    for j, gene in enumerate("NRF1 KLF15 ETV6 SPI1 MAFK MEF2A NR2F6 ZNF135".split()):
        x = 66 + 131 * j
        y = 335
        f.label(x + 53, y - 17, gene, 13.4, "bold", LOW if j < 4 else HIGH, align="center")
        for i, (mark, top, h, limits, ticks) in enumerate(
            [("5mC", y, 62, (24, 96), [30, 50, 70, 90]), ("5hmC", y + 80, 47, (1, 5.1), [1, 3, 5])]
        ):
            a = f.axes(x, top, 106, h, None)
            a.axvspan(-100, 100, color="#ecebea", lw=0)
            a.set(xlim=(-1000, 1000), ylim=limits, yticks=ticks)
            a.set_xticks([-1000, 0, 1000], ["−1", "0", "1"] if i else ["", "", ""])
            if j:
                a.set_yticks([])
                a.spines["left"].set_visible(False)
            else:
                a.set_ylabel(mark + " (%)")
            for (cohort, color), m in zip(COHORTS.items(), "o^"):
                sub = data[(data.cohort == cohort) & (data.factor == gene) & (data.bp.abs() < 1000)]
                assert sub[mark].between(*limits).all()
                a.plot(sub.bp, sub[mark], c=color, lw=1.42 * f.SCALE, marker=m, ms=2.6 * f.SCALE)
    f.label(570, 485, "Distance from predicted binding site (kb)", 12, align="center")


def autosomes(f):
    f.panel("C", "Methylation by chromosome")
    key(f, 914, 50)
    x = f.read("tf_cohort_values").query("scope=='Chromosome'")
    med = x.groupby(["cohort", "chrom"])[["5mC", "5hmC"]].median()
    total = f.read("tf_cohort_tests").query("scope=='All cores'").set_index("mark")
    for i, (mark, limits, ticks) in enumerate(
        [("5mC", (64, 81), [65, 70, 75, 80]), ("5hmC", (2.4, 4.04), [2.5, 3, 3.5, 4])]
    ):
        y = 83 + 74 * i
        t = total.loc[mark]
        f.label(762, y - 13, "Median", 11.5, "bold")
        for j, (v, color) in enumerate(zip([t.leukemia, t.cns], COHORTS.values())):
            f.label(825 + 79 * j, y - 13, f"{v:.2f}%", 11.7, "bold", color)
        f.label(1103, y - 13, f"P = {t.p:.3f}   q = {t.q:.3f}", 10.8, align="right")
        a = f.axes(761, y, 343, 47, None)
        a.set(xlim=(0.5, 22.5), ylim=limits, yticks=ticks, ylabel=mark + " (%)")
        a.set_xticks([1, 4, 7, 10, 13, 16, 19, 22])
        if not i:
            a.set_xticklabels([])
        for (cohort, color), m in zip(COHORTS.items(), "o^"):
            v = med.loc[cohort, mark]
            assert v.between(*limits).all()
            a.plot(v.index, v, c=color, lw=1.4 * f.SCALE, ms=4.9 * f.SCALE, marker=m)
    f.label(930, 232, "Chromosome", 11.8, align="center")


def panel_comparison(f):
    f.panel("G", "Methylation at motif centers")
    key(f, 536, 773)
    x = f.read("tf_cohort_tests").query("scope=='Center'")
    panel = f.read("tf_panel")
    for j, domain in enumerate(["Leukemia", "CNS"]):
        x0 = 79 + 349 * j
        names = panel[panel.panel == domain].factor.to_list()
        f.label(
            x0 + 97,
            810,
            ["Leukemia-associated factors", "Neural and glial factors"][j],
            13.0,
            "bold",
            [BLOOD, CNS][j],
            align="center",
        )
        for i, (mark, lim, ticks, color) in enumerate(
            [("5mC", (50, 85), [50, 60, 70, 80], "#b93738"), ("5hmC", (2, 4.25), [2, 3, 4], "#5c49a2")]
        ):
            pos = x0 + 138 * i
            f.label(pos + 55, 830, mark, 12.2, "bold", color, align="center")
            a = f.axes(pos, 843, 110, 166, None)
            a.set(xlim=lim, xticks=ticks, ylim=(9.5, -0.5))
            a.set_yticks(range(10), names if not i else [""] * 10, weight="bold")
            a.tick_params(axis="y", length=0)

            for row, r in enumerate(x[x.mark == mark].set_index("factor").loc[names].itertuples()):
                if r.q < 0.05:
                    a.text(
                        1.075,
                        row + 0.12,
                        "*",
                        ha="center",
                        va="center",
                        clip_on=False,
                        transform=a.get_yaxis_transform(),
                        size=15 * f.SCALE,
                        weight="bold",
                    )
                if row == 0:
                    a.spines["left"].set_visible(False)
                    a.grid(axis="x", color="#e1e7e8", lw=0.65)
                a.plot([r.leukemia, r.cns], [row, row], c="#7d888d", lw=1.45 * f.SCALE)
                for v, col, m in zip([r.leukemia, r.cns], COHORTS.values(), "o^"):
                    assert lim[0] < v < lim[1]
                    a.scatter(
                        v,
                        row,
                        fc=col,
                        ec="white",
                        zorder=4,
                        lw=0.55 * f.SCALE,
                        s=57 * f.SCALE**2,
                        marker=m,
                    )
    f.label(356, 1040, "Modified CpGs (%)", 11.8, align="center")


def transfer(f):
    f.panel("H", "Leukemia subtype contrasts")
    t = pd.read_table(RESULTS / "motif_transfer.tsv")
    u = pd.read_table(RESULTS / "motif_permutations.tsv").query("observed").iloc[0]
    series = [
        ("GSE280090", "", "#12396f", "o", -0.20),
        ("This Study", "local_", "#a11932", "D", 0.20),
    ]
    f.legend(911, 810, [(name, color, marker, 1) for name, _, color, marker, _ in series], columns=2)
    a = f.axes(788, 841, 310, 168, None)
    a.set(xlim=(-7.4, 2.6), xticks=[-6, -4, -2, 0, 2], ylim=(len(t) - 0.4, -0.6))
    a.set_yticks(np.arange(len(t)), t.factor.replace(FACTOR_NAMES), weight="bold", fontsize=10.3 * f.SCALE)
    a.tick_params(axis="y", length=0)
    a.axvline(0, color="#65717A", ls="--", lw=f.SCALE)
    a.spines["left"].set_visible(False)
    a.grid(axis="x", color="#e1e7e8", lw=0.7)
    for _, k, col, marker, dy in series:
        y = np.arange(len(t)) + dy
        a.hlines(y, t[k + "ci_low"], t[k + "ci_high"], lw=1.05 * f.SCALE, color=col)
        a.scatter(
            t[k + "difference"],
            y,
            s=27 * f.SCALE**2,
            c=col,
            marker=marker,
            ec="white",
            lw=0.42 * f.SCALE,
            zorder=5,
        )
    f.label(
        913,
        829,
        f"{int(u.concordant)}/{len(t)} concordant      Mean contrast P = {u.p:.3f}",
        11.5,
        "bold",
        align="center",
    )
    f.label(924, 1040, "ALL − AML, center–flank contrast (pp)", 11.5, align="center")


def aligned_reads(f):
    f.panel("I", "ZEB peaks and individual reads")
    f.legend(663, 1069, [(g, c, "o", 0) for g, c in f.GROUPS.items()], columns=4, size=11.1)
    colors = STATES
    f.legend(
        945,
        1069,
        [(k, c, "s", 0) for k, c in zip(["Unmodified", "5mC", "5hmC"], colors)],
        columns=3,
        size=11.1,
    )
    data = f.read("tf_zeb_tracks")
    blocks = f.read("tf_zeb_alignments")
    for j, locus in enumerate(f.read("tf_zeb_loci").itertuples()):
        k = locus.factor
        name = locus.gene
        sid = locus.summit
        x = 93 + 558 * j
        width = 449
        f.gene_label(x + width / 2, 1098, f"{k}     ", name,
                     f" promoter     chr{locus.chrom}:{sid+1:,}", 13.4)
        study = f.read("tf_zeb_tests").query("mark=='pooled'").set_index("factor").loc[k]
        calls = data[data.factor == k]
        pct = 100 * calls.state.gt(1).mean()
        f.label(
            x + width / 2,
            1118,
            f"{int(study.peaks):,} peaks     Center {study.center:.1f}%     Flanks {study.flank:.1f}%     q = {study.q:.5f}",
            11.6,
            "bold",
            align="center",
        )
        f.label(
            x + width / 2,
            1135,
            f"Locus shown     {int(calls.state.gt(1).sum())}/{len(calls)} CpG calls modified ({pct:.1f}%)",
            11.6,
            align="center",
        )
        a = f.axes(x, 1144, width, 143, None)
        a.set(xlim=(-400, 400), ylim=(8.7, -3.7), xticks=np.arange(-400, 401, 200))
        a.spines[["top", "right", "left"]].set_visible(False)
        a.axvline(0, ymax=0.86, color="#5b5b62", lw=0.8 * f.SCALE, ls=":", zorder=0)
        a.hlines(-1.04, -400, 400, color="#67717a", lw=0.85 * f.SCALE)
        d = locus.tss - sid
        a.annotate(
            "",
            xy=(d - 58 if locus.strand == "-" else d + 58, -1.58),
            xytext=(d, -1.58),
            arrowprops=dict(arrowstyle="-|>", lw=1.24 * f.SCALE, color=f.INK, shrinkA=0, shrinkB=0),
        )
        a.vlines(d, -1.58, -1.04, color=f.INK, lw=1.25 * f.SCALE)
        start_x = d + (-32 if locus.strand == "-" else 32)
        # The label names a genomic locus. Keep the adjacent annotation upright.
        a.text(start_x, -2.03, name, fontsize=10.5 * f.SCALE, fontstyle="italic", ha="right")
        a.text(start_x, -2.03, " start", fontsize=10.5 * f.SCALE, ha="left")
        a.hlines(-1.04, locus.start - sid, locus.end - sid, lw=5 * f.SCALE, color="#a6c8ae")
        m = locus.motif - sid
        a.axvspan(m, m + locus.width, lw=0, color="#f6d17d", alpha=0.48, zorder=0)
        a.hlines(-1.04, m, m + locus.width, color="#e5891a", lw=6.3 * f.SCALE)
        a.annotate(
            ("ZEB1 motif" if not j else "E-box") + "   " + locus.sequence,
            xy=(m + locus.width / 2, -1.15),
            xytext=(m + 90 if not j else m - 35, -2.74),
            ha="center",
            weight="bold",
            color="#89481c",
            fontsize=10.5 * f.SCALE,
            arrowprops=dict(arrowstyle="-", lw=0.9 * f.SCALE, color="#b7681b"),
        )
        a.text(
            -415,
            -1.04,
            locus.cell,
            ha="right",
            va="center",
            weight="bold",
            fontsize=10.6 * f.SCALE,
            color="#31654b",
        )
        t = data[data.factor == k]
        order = (
            t.groupby("sample")
            .group.first()
            .sort_values(key=lambda z: z.map({g: i for i, g in enumerate(f.GROUPS)}))
        )
        a.set_yticks(range(len(order)), order.index, weight="bold")
        a.tick_params(axis="y", length=0, pad=7 * f.SCALE, labelsize=10.2 * f.SCALE)
        for i, (sample, group) in enumerate(order.items()):
            a.get_yticklabels()[i].set_color(f.GROUPS[group])
            if i and group != order.iloc[i - 1]:
                a.axhline(i - 0.5, c="#d4dadd", lw=0.66 * f.SCALE)
            b = blocks[(blocks.factor == k) & (blocks["sample"] == sample)]
            a.hlines(np.full(len(b), i), b.lo, b.hi, color="#9cabb4", lw=1.95 * f.SCALE)
            for state, clr in enumerate(colors, 1):
                v = t[(t["sample"] == sample) & (t.state == state)]
                a.scatter(
                    v.offset_bp,
                    np.full(len(v), i),
                    marker="|",
                    c=clr,
                    s=(46 if state == 1 else 78) * f.SCALE**2,
                    linewidths=(1.35 if state == 1 else 2.1) * f.SCALE,
                    zorder=3 + state,
                )
        f.label(x + width / 2, 1320, "Position relative to peak summit (bp)", 11.5, align="center")


def draw():
    sys.path.insert(0, str(ROOT / "analyses/clinical_associations/scripts"))
    from clinical_panels import clinical_row

    # Panel coordinates are also the crop boundaries for the individual files.
    tiles = {
        "A": [0, 0, 340, 244],
        "B": [340, 0, 686, 244],
        "C": [686, 0, 1120, 244],
        "D": [0, 244, 1120, 494],
        "E": [0, 494, 445, 756],
        "F": [445, 494, 1120, 756],
        "G": [0, 756, 703, 1052],
        "H": [703, 756, 1120, 1052],
        "I": [0, 1052, 1120, 1334],
        "J": [0, 1334, 1120, 1784],
    }
    f = Page(5, 1784, tiles)
    f.GROUPS = {"Control": LOCAL, "ALL": LOW, "AML": BLOOD, "CNS": CNS}
    f.section_rules({"A": INK, "B": INK, "C": INK, "D": GRAY, "G": GRAY, "H": BLOOD, "J": INK})
    overview(f)
    autosomes(f)
    factors(f)
    screen(f)
    profiles(f)
    panel_comparison(f)
    transfer(f)
    aligned_reads(f)
    clinical_row(f)
    for ax in f.fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
    f.save()


if __name__ == "__main__":
    draw()
