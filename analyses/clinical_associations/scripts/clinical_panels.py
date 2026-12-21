"""Clinical plots for Figures 5 and 6. Every dot in a box plot is a separate donor."""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results"
BLUE, CORAL, TEAL, INK = "#285e95", "#a43d20", "#06786f", "#14191d"
plots = pd.read_table(ROOT / "plots.tsv")
tests = pd.read_table(ROOT / "sensitivity.tsv").set_index("panel")


def plain(ax):
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e0e5e7", lw=0.7)


def boxes(ax, groups, s, colors=(BLUE, CORAL), focus=None):
    plain(ax)
    for i, (a, color) in enumerate(zip(groups, colors)):
        values = np.asarray(a)
        ax.boxplot(
            values,
            positions=[i],
            widths=0.52,
            patch_artist=True,
            showfliers=False,
            boxprops=dict(fc=color + "22", ec=color, lw=1.3 * s),
            whiskerprops=dict(color=color, lw=s),
            capprops=dict(color=color, lw=s),
            medianprops=dict(color=INK, lw=1.8 * s),
            manage_ticks=False,
        )
        # Interleave the ranks so ties remain visible without creating a diagonal trend.
        rank = np.argsort(np.argsort(values, kind="stable"))
        slots = np.arange(len(values))
        step = min(
            (v for v in slots[1:] if np.gcd(v, len(values)) == 1),
            key=lambda v: abs(v - 0.38 * len(values)),
        )
        offsets = np.linspace(-0.2, 0.2, len(values))[(rank * step + len(values) // 2) % len(values)]
        ax.scatter(i + offsets, values, s=38 * s * s, fc=color, ec="white", lw=0.55 * s, zorder=4)
        if focus is not None and focus in a.index:
            j = list(a.index).index(focus)
            ax.scatter(
                i + offsets[j],
                values[j],
                s=68 * s * s,
                marker="D",
                fc=INK,
                ec="white",
                lw=0.6 * s,
                zorder=5,
            )
    ax.set_xlim(-0.55, 1.55)


def blasts(ax, key, s, source, ylabel=True):
    g = plots[plots.panel == key]
    u = tests.loc[key]
    groups = [g[g.upper == k].measurement for k in [0, 1]]
    boxes(ax, groups, s)
    fmt = f"{u.split:g}"
    sep = "\n" if key.startswith("7_") else "  "
    ax.set_xticks([0, 1], [f"≤{fmt}{sep}({len(groups[0])})", f">{fmt}{sep}({len(groups[1])})"])
    ax.set_xlabel(source + " blasts (%)")
    if key == "6_znf":
        ax.set(ylim=(-2.6, 0), yticks=[-2.5, -2, -1.5, -1, -0.5, 0], ylabel="Center − flank (pp)")
    else:
        ax.set(ylim=(-4, 104), yticks=[0, 25, 50, 75, 100])
        if ylabel:
            ax.set_ylabel("Modified CpGs (%)")


CONTEXT = ROOT.parents[1] / "regulatory_context/results"


def probability(value, label):
    return f"{label} < 0.001" if value < 0.001 else f"{label} = {value:.3f}"


def clinical_row(f):
    y = f.TILES["J"][1]
    s = f.SCALE
    f.panel("J", "B-cell DNA estimates and measured blasts")
    f.legend(
        848,
        y + 17,
        [
            ("This Study", TEAL, "o", 0),
            ("GSE280090", BLUE, "o", 0),
            ("Lower blasts", BLUE, "s", 0),
            ("Higher blasts", CORAL, "s", 0),
        ],
        columns=4,
        size=11.4,
    )
    extra = pd.read_table(CONTEXT / "examples.tsv")
    for j in range(4):
        study = ["This Study", "GSE280090"][j % 2]
        marker = ["Ebf2", "NFIB"][j // 2]
        if j < 2:
            k = ["6_local", "6_external"][j]
            g = plots[plots.panel == k]
            u = tests.loc[k]
        else:
            g = extra[(extra.display == marker) & (extra.study == study)]
            u = g.iloc[0]
        x = 64 + j * 278
        ax = f.axes(x, y + 94, 194, 97)
        plain(ax)
        a, b = g.exposure_value, g.measurement
        ax.scatter(a, b, c=[TEAL, BLUE][j % 2], s=36 * s * s, ec="white", lw=0.52 * s, zorder=4)
        v = np.array([a.min(), a.max()])
        ax.plot(v, np.polyval(np.polyfit(a, b, 1), v), lw=1.45 * s, c=INK)
        ax.set(xlabel="EB50 B-cell DNA (%)", ylim=(-16, -4) if j < 2 else (-0.5, 2.1))
        if j % 2 == 0:
            ax.set_ylabel("Center − flank (pp)")
        f.label(
            x + 97, y + 50, marker.upper() + "     " + study, 13.1, "bold", "black", align="center"
        )
        q = "< 0.001" if u.q_r < 0.001 else f"= {u.q_r:.3f}"
        controls = int(g["sample"].str.startswith("CTRL").sum())
        count = (f"Patients ({len(g) - controls}) + controls ({controls})"
                 if study == "This Study" else f"Leukemia samples ({len(g)})")
        f.label(x + 97, y + 65, count, 11.4, align="center")
        f.label(x + 97, y + 79, f"r = {u.r:.2f}   q {q}".replace("-", "−"), 11.6, align="center")
    for j, (label, source, k) in enumerate(
        [
            ("ZNF143 motif", "Aspirate", "6_znf"),
            ("ZEB2 · NADK", "Flow", "6_nadk"),
            ("CTCF · KCNN3", "Aspirate", "KCNN3"),
            ("ZEB2 · CRLF3", "Aspirate", "CRLF3"),
        ]
    ):
        x = 64 + j * 278
        ax = f.axes(x, y + 290, 194, 112)
        if j < 2:
            u = tests.loc[k]
            blasts(ax, k, s, source)
        else:
            a = extra[extra.display == k]
            u = a.iloc[0]
            groups = [a[a.upper == i].measurement for i in [0, 1]]
            boxes(ax, groups, s)
            ax.set_xticks(
                [0, 1], [f"≤{u.split:g} ({len(groups[0])})", f">{u.split:g} ({len(groups[1])})"]
            )
            ax.set(ylim=(-4, 104), yticks=[0, 25, 50, 75, 100], xlabel=source + " blasts (%)")
        if " · " in label:
            tf, gene = label.split(" · ")
            f.gene_label(x+97, y+253, tf+" · ", gene, "    GSE280090", 12.5, "black")
        else:
            f.label(x+97, y+253, label+"    GSE280090", 12.5, "bold", "black", align="center")
        f.label(
            x + 97, y + 273, f"{probability(u.p, 'P')}     {probability(u.q, 'q')}", 11.7, align="center"
        )


def regional_row(axes, title, text, s):
    title("H", "Blasts and promoter regions · GSE280090")
    for x, key, name in [
        (58, "7_ctcf", "DPP6 · CTCF"),
        (190, "7_tss", "DPP6 · TSS"),
        (322, "7_sphkap", "SPHKAP · TSS"),
    ]:
        u = tests.loc[key]
        text(x + 54, 1422, name, 12.6, "bold", align="center")
        text(x + 54, 1442, f"q = {u.q:.3f}", 11.7, align="center")
        blasts(
            axes(x, 1461, 107, 192), key, s, "Aspirate" if key == "7_sphkap" else "Flow", key == "7_ctcf"
        )
    title("I", "B-ALL vs AML · GSE280090", 15)
    t = pd.read_csv(ROOT / "lineage.csv.gz")
    ax = axes(503, 1461, 241, 192)
    plain(ax)
    for direction, col, x, label in [(-1, BLUE, 554, "Lower"), (1, CORAL, 693, "Higher")]:
        g = t[(t.q < 0.05) & (np.sign(t.difference) == direction)]
        text(x, 1422, f"{label} in B-ALL", 12.5, "bold", col, align="center")
        text(x, 1442, f"{len(g)} windows", 11.6, "normal", INK, align="center")
        ax.scatter(g.difference, -np.log10(g.q), s=9 * s * s, c=col, lw=0, alpha=0.88, zorder=3)
    u = t[t.q >= 0.05]
    ax.scatter(u.difference, -np.log10(u.q), s=5 * s * s, c="#aebac3", lw=0, rasterized=True, zorder=2)
    ax.axhline(-np.log10(0.05), color=INK, lw=0.8 * s, ls=(0, (4, 3)))
    ax.axvline(0, c="#98a2ab", lw=0.7 * s)
    ax.set(
        xlim=(-85, 85),
        ylim=(-0.1, 11),
        xticks=[-80, -40, 0, 40, 80],
        yticks=[0, 2, 4, 6, 8, 10],
        ylabel="−log₁₀(q)",
        xlabel="B-ALL − AML modification (pp)",
    )
    for gene, x, y in [
        ("TJP2", -34, 10),
        ("EPAS1", -52, 8),
        ("EEF2K", -15, 6.8),
        ("PPP2R2C", 26, 7.3),
        ("ACTR3B", 64, 5.8),
    ]:
        row = t[t.feature.str.endswith("|" + gene)].nsmallest(1, "q").iloc[0]
        ax.annotate(
            gene,
            (row.difference, -np.log10(row.q)),
            xytext=(x, y),
            ha="center",
            va="center",
            weight="bold",
            fontsize=10.6 * s,
            arrowprops=dict(arrowstyle="-", shrinkB=2 * s, lw=0.75 * s),
        )
    # Rank within each direction while showing the multiplicity-adjusted result.
    go = pd.read_table(CONTEXT / "go.tsv")
    text(930, 1380, "GO biological processes", 15, "bold", align="center")
    text(930, 1407, "Nearest genes   ·   no q < 0.05", 12.2, "bold", align="center")
    terms = {
        "GO:0045124": "Regulation of bone resorption",
        "GO:0034138": "Toll-like receptor 3 signaling",
        "GO:0006817": "Phosphate ion transport",
        "GO:1903305": "Control of regulated secretion",
        "GO:0030258": "Lipid modification",
        "GO:0048562": "Embryonic organ morphogenesis",
    }
    for i, (label, col) in enumerate([("Lower", BLUE), ("Higher", CORAL)]):
        top = 1440 + 142 * i
        rows = go[go.arm == label].nsmallest(3, "p")
        text(766, top, f"{label} in B-ALL  ·  {rows.selected.iloc[0]} genes", 11.7, "bold", col)
        text(1047, top, "Hits", 11.3, "bold", align="right")
        text(1104, top, "q", 11.3, "bold", align="right")
        for k, r in enumerate(rows.itertuples()):
            y = top + 28 + 36 * k
            text(766, y, terms[r.go_id], 11.4)
            text(1047, y, str(r.overlap), 11.4, "bold", align="right")
            text(1104, y, f"{r.q:.3f}", 11.4, align="right")
            tick = axes(766, y + 8, 228, 5)
            tick.barh([0], [r.enrichment], color=col, height=1)
            assert r.enrichment < 30
            tick.set_xlim(0, 30)
            tick.axis("off")
    a = axes(766, 1700, 228, 2)
    a.set(xlim=(0, 30), yticks=[], xticks=[0, 10, 20, 30])
    a.spines[["left", "right", "top"]].set_visible(False)
    a.tick_params(labelsize=9 * s, pad=s, length=2 * s)
    a.set_xlabel("Observed / expected genes", fontsize=10.4 * s, labelpad=s)
