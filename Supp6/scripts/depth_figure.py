"""Depth response, independent groups of reads and recovery of known cell fractions."""

from pathlib import Path
import pandas as pd
import numpy as np
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from run_settings.paper_figures.bar_style import style_bars
from run_settings.paper_figures.supplement_style import (
    INK, TEAL, RUST, PURPLE, SupplementPage, brace,
)

BLUE, GREEN = "#2260a0", "#167970"
GROUPS = {"Control": GREEN, "ALL": BLUE, "AML": RUST, "CNS": PURPLE}
from matplotlib.ticker import NullLocator

page = SupplementPage(
    6,
    1490,
    {
        "A": [0, 0, 264, 264],
        "B": [264, 0, 1120, 264],
        "C": [0, 264, 397, 566],
        "D": [397, 264, 1120, 566],
        "E": [0, 566, 638, 916],
        "F": [638, 566, 1120, 916],
        "G": [0, 916, 1120, 1220],
        "H": [0, 1220, 1120, 1490],
    },
)
SCALE = page.SCALE
axes, label, panel, legend, read = page.axes, page.label, page.panel, page.legend, page.read
DEPTHS = (0.01, 0.02, 0.03, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
LEVELS = np.arange(len(DEPTHS))


def depth_axis(x, w):
    ax = axes(x, 76, w, 121)
    ax.set(xlim=(-0.51, 8.51), xticks=LEVELS)
    ax.set_xticklabels([f"{v:g}" for v in DEPTHS], rotation=53, ha="right", rotation_mode="anchor")
    ax.set_xlabel("Target depth (×)", labelpad=3 * SCALE)
    return ax


def line(ax, values, color, marker, spread=None):
    if spread is not None:
        ax.fill_between(LEVELS, *spread, color=color, alpha=0.15, lw=0)
    for seg, ls in [(slice(None, 3), "-"), (slice(2, None), (0, (3, 1.6)))]:
        ax.plot(LEVELS[seg], np.asarray(values)[seg], lw=2 * SCALE, ls=ls, color=color)
    for seg, face in [(slice(None, 3), color), (slice(3, None), "white")]:
        ax.scatter(
            LEVELS[seg],
            np.asarray(values)[seg],
            s=28 * SCALE**2,
            fc=face,
            marker=marker,
            ec=color,
            lw=1.2 * SCALE,
            zorder=4,
        )


def titration():
    data = read("mixture_scores")
    clinical = read("clinical_depth")
    group = data.groupby("depth")
    panel("A", "Blood and marrow depth")
    samples = clinical["sample"].drop_duplicates()
    controls = int(samples.str.startswith("CTRL").sum())
    label(147, 49, f"Patients ({len(samples)-controls}) + controls ({controls})", 12, "bold", align="center")
    n = group["sample"].nunique()
    ax = depth_axis(49, 203)
    ax.set(ylim=(0, 19), yticks=[0, 4, 8, 12, 16], ylabel="Libraries")
    ax.bar(LEVELS, n, width=0.76, color=[TEAL]*3 + ["#9bbfc9"]*6)
    for i, v in enumerate(n):
        ax.text(i, v + 0.35, int(v), fontsize=11 * SCALE, weight="bold", ha="center", va="bottom")
    panel("B", "EB50 at reduced depth")
    legend(
        420,
        49,
        [("Macro F1", TEAL, "o", 1), ("Precision", RUST, "s", 1), ("Recall", PURPLE, "^", 1)],
        size=11.05,
    )
    ax = depth_axis(311, 232)
    ax.set(ylim=(35, 100), yticks=[40, 60, 80, 100], ylabel="Detection (%)")
    for name, c, m in [("macro_f1", TEAL, "o"), ("precision", RUST, "s"), ("recall", PURPLE, "^")]:
        line(ax, 100 * group[name].mean(), c, m)
    for x, title, f, yl, ylim, yticks, c in [
        (
            598,
            "Known mixtures · GSE184269",
            data.assign(tv=data.mean_TV_pp / 100).groupby("depth").tv,
            "Total variation distance",
            (0, 0.5),
            [0, 0.1, 0.2, 0.3, 0.4, 0.5],
            BLUE,
        ),
        (
            878,
            "Clinical subsamples · This Study",
            clinical.groupby("depth").correlation,
            "Full-depth correlation",
            (0.35, 1.03),
            [0.4, 0.6, 0.8, 1],
            TEAL,
        ),
    ]:
        label(x + 113, 49, title, 12, "bold", align="center")
        ax = depth_axis(x, 224)
        ax.set(ylim=ylim, yticks=yticks, ylabel=yl)
        center = f.mean() if x == 598 else f.median()
        line(ax, center, c, "o", (f.quantile(0.25), f.quantile(0.75)))


def consistency():
    panel("C", "Split-sample agreement · This Study")
    data = read("chromosome_marks").query("covered")
    colors = [(RUST, "o"), (PURPLE, "^")]
    legend(217, 314, [(n, c, m, 0) for n, (c, m) in zip(["5mC", "5hmC"], colors)], columns=2)
    ax = axes(64, 338, 307, 169)
    ax.set(
        xscale="log",
        xlim=(0.00025, 3.5),
        ylim=(-0.22, 1.08),
        yticks=[0, 0.25, 0.5, 0.75, 1],
        xlabel="Autosomal depth (×)",
        ylabel="Chromosome correlation (r)",
    )
    ax.set_xticks([0.001, 0.01, 0.1, 1], ["0.001", "0.01", "0.1", "1"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.axhline(0, c="#80888c", ls=":", lw=SCALE)
    for _, d in data.groupby("sample"):
        v = [d["first_" + k + "_pct"].corr(d["second_" + k + "_pct"]) for k in ("m", "h")]
        x = d.depth.iloc[0]
        ax.plot([x, x], v, c="#bec7cd", lw=1.05 * SCALE)
        for y, (color, mark) in zip(v, colors):
            ax.scatter(x, y, s=47 * SCALE**2, c=color, marker=mark, ec="white", lw=0.56 * SCALE, zorder=4)


def neurons():
    panel("D", "Sorted neuron mixtures · GSE339321")
    t = read("sorted_two_marks")
    names = ["5mC", "Pooled", "Separate"]
    hues = [RUST, TEAL, PURPLE]
    donors = t.groupby(["donor", "feature_set"]).error_pp.mean().unstack()[names] / 100
    ax = axes(454, 338, 272, 169)
    ax.set(
        xlim=(-0.36, 2.36),
        ylim=(0, 0.55),
        yticks=[0, 0.1, 0.2, 0.3, 0.4, 0.5],
        ylabel="Mean absolute error",
    )
    ax.set_xticks([0, 1, 2], ["5mC only", "Pooled", "Separate"])
    for row in donors.to_numpy():
        ax.plot(range(3), row, c="#b4bec4", lw=1.3 * SCALE, zorder=1)
    for i, (name, c) in enumerate(zip(names, hues)):
        y = donors[name]
        ax.scatter([i] * len(y), y, c=c, marker="os^"[i], s=46 * SCALE**2, ec="white", lw=0.5 * SCALE, zorder=3)
        ax.plot([i - 0.17, i + 0.17], [y.mean()] * 2, c=INK, lw=2.25 * SCALE, zorder=4)
    label(587, 314, f"Error by reference donor ({len(donors)})", 13, "bold", align="center")
    legend(950, 314, [(k, c, m, 1) for k, c, m in zip(["5mC only", "Pooled", "Separate"], hues, "os^")])
    ax = axes(798, 338, 295, 169)
    ticks = [0, 25, 50, 75, 100]
    ax.set(
        xlim=(-4, 104),
        ylim=(-5, 105),
        xticks=ticks,
        yticks=ticks,
        ylabel="Estimated fraction (%)",
        xlabel="Known glutamatergic fraction (%)",
    )
    ax.plot([0, 100], [0, 100], c="#5e6569", lw=1.1 * SCALE, ls="--")
    for name, c, m in zip(names, hues, "os^"):
        v = t[t.feature_set == name].groupby("true_glu").estimated_glu.mean()
        ax.plot(
            v.index * 100,
            100 * v,
            c=c,
            marker=m,
            lw=2 * SCALE,
            ms=6.6 * SCALE,
            mec="white",
            mew=0.55 * SCALE,
        )


def signature():
    panel("E", "ALL markers · This Study")
    data = read("all_signature")
    # Some measured sites lack a published normal value. The paired contrast
    # and reference share exactly the same sites. The lower bars count all sites.
    data["observed_paired"] = 100 * data.normal_beta + data.difference_pp
    shapes = {"Peripheral blood": "o", "Peripheral blood / bone marrow": "D", "Bone marrow": "^"}
    legend(
        440,
        584,
        [(s, INK, m, 0) for s, m in zip(["Blood", "Blood / bone marrow", "Bone marrow"], shapes.values())]
        + [("Normal ref.", "#8e979d", "s", 0)],
        columns=4,
        size=10.6,
    )
    ax = axes(69, 643, 548, 122)
    lower = axes(69, 781, 548, 58)
    ax.set(ylim=(0, 100), yticks=[0, 25, 50, 75, 100], ylabel="Modified CpGs (%)", xticks=[])
    lower.set(ylim=(0, 8600), yticks=[0, 4000, 8000], ylabel="Sites")
    lower.set_yticklabels(["0", "4,000", "8,000"])
    ids, xs = [], []
    for i, (group, c) in enumerate(list(GROUPS.items())[:3]):
        sub = data[data.group == group].copy()
        sub["order"] = sub.specimen.map({name: j for j, name in enumerate(shapes)})
        sub = sub.sort_values(["order", "sample"])
        start = len(ids) + i * 0.62
        end = start + len(sub) - 1
        brace(ax, ax.get_xaxis_transform(), start-.43, end+.43, 1.061, .031, .8*SCALE)
        ax.text(
            (start + end) / 2,
            1.12,
            ("Controls" if i == 0 else group) + f" ({len(sub)})",
            color=INK,
            ha="center",
            va="bottom",
            weight="bold",
            transform=ax.get_xaxis_transform(),
        )
        for j, r in enumerate(sub.itertuples()):
            x = start + j
            xs.append(x)
            ids.append(r.sample)
            normal = 100 * r.normal_beta
            ax.plot([x, x], [normal, r.observed_paired], c="#afb8be", lw=1.6 * SCALE)
            ax.scatter(x, normal, c="#8e979d", marker="s", s=44 * SCALE**2, lw=0, zorder=3)
            ax.scatter(
                x,
                r.observed_paired,
                c=c,
                marker=shapes[r.specimen],
                s=94 * SCALE**2,
                ec="white",
                lw=0.8 * SCALE,
                zorder=4,
                gid="marker-" + r.sample,
            )
            lower.bar(x, r.sites, color=c, width=0.51)
    for a in [ax, lower]:
        a.set_xlim(-0.65, xs[-1] + 0.65)
    lower.set_xticks(xs, ids, rotation=43, ha="right", rotation_mode="anchor", fontsize=11.2 * SCALE)


def public(name):
    folder = Path(__file__).resolve().parents[2] / "analyses/external_methylomes/results"
    return pd.read_table(folder / f"{name}.tsv")


def external_markers():
    panel("F", "ALL markers · GSE280090")
    x = public("markers").query("study=='GSE280090'")
    ax = axes(710, 643, 389, 196)
    ax.set(xlim=(-0.5, 3.85), ylim=(0, 100), yticks=[0, 25, 50, 75, 100], ylabel="Modified CpGs (%)")
    ax.set_xticks([0, 0.95, 2.35, 3.3], ["Full", "Sparse", "Full", "Sparse"])
    for off, group, color in [(0, "B-ALL", BLUE), (2.35, "AML", RUST)]:
        g = x[x.lineage == group]
        y = g.pivot(index="sample", columns="depth", values="observed_pct").sort_values("full")
        mid = off + 0.475
        ax.text(
            mid,
            1.078,
            f"{group}  n={len(y)}",
            color=INK,
            ha="center",
            va="bottom",
            weight="bold",
            transform=ax.get_xaxis_transform(),
        )
        brace(ax, ax.get_xaxis_transform(), off-.40, off+1.35, 1.042, .020, .8*SCALE)
        dx = np.random.default_rng(709).permutation(np.linspace(-0.21, 0.21, len(y)))
        for i, (name, r) in enumerate(y.iterrows()):
            values = r[["full", "0.03"]].to_numpy()
            xx = np.array([0, 0.95]) + off + dx[i]
            ax.plot(xx, values, c="#ACB8BF", lw=0.82 * SCALE, zorder=1)
            marker = "^" if g[g["sample"] == name].material.iloc[0] == "BM" else "o"
            ax.scatter(
                xx,
                values,
                marker=marker,
                s=46 * SCALE**2,
                fc=[color, "white"],
                ec=color,
                lw=1.12 * SCALE,
                zorder=3,
            )
        for j, key in enumerate(["full", "0.03"]):
            x0 = off + 0.95 * j
            ax.plot([x0 - 0.31, x0 + 0.31], [y[key].median()] * 2, color=INK, lw=1.8 * SCALE, zorder=4)
    ax.set_xlabel("CpG calls per sample", labelpad=6 * SCALE)


def comparable_coverage():
    panel("G", "Reproducibility at matched CpG counts")
    legend(975, 933, [("5mC", RUST, "o", 1), ("5hmC", PURPLE, "^", 1)], columns=2)
    stats = public("split")
    # Keep the same libraries at every count, avoiding changes in case mix.
    stats = stats[stats.groupby(["study", "sample", "mark"]).budget.transform("size") == 6]
    for j, (study, x) in enumerate([("This Study", 69), ("GSE237874", 438), ("ONT 2026.11", 807)]):
        sub = stats[stats.study == study]
        name = "Public EPI2ME" if study == "ONT 2026.11" else study
        label(x + 145, 968, f"{name}   ·   {sub['sample'].nunique()} libraries", 14, "bold", align="center")
        ax = axes(x, 990, 291, 168)
        ax.set(
            xlim=(-0.24, 5.24),
            ylim=(-0.26, 1.02),
            yticks=[-0.25, 0, 0.25, 0.5, 0.75, 1],
            xticks=np.arange(6),
            xlabel="CpG calls (thousands)",
        )
        ax.set_xticklabels(["50", "100", "200", "400", "600", "1,000"])
        if not j:
            ax.set_ylabel("Chromosome correlation (r)")
        ax.axhline(0, c="#8b969b", ls=":", lw=SCALE)
        for mark, col, symbol in [("5mC", RUST, "o"), ("5hmC", PURPLE, "^")]:
            a = sub[sub.mark == mark]
            if a.empty:
                continue
            ys = a.groupby("budget").r
            xs = np.arange(6)
            ax.fill_between(
                xs, ys.quantile(0.25).values, ys.quantile(0.75).values, color=col, alpha=0.15, lw=0
            )
            ax.plot(
                xs,
                ys.median(),
                c=col,
                lw=2 * SCALE,
                marker=symbol,
                ms=6.5 * SCALE,
                mec="white",
                mew=0.65 * SCALE,
            )



def culture_gates():
    """Show the primary flow gate and its sensitivity in the same five cultures."""
    source=Path(__file__).resolve().parents[2]/"Fig6/source_data"
    data=pd.read_table(source/"flow_sensitivity.tsv")
    styles=[("LocalStudy6f449086d666035d","AML",RUST,"o"), ("LocalLocal2a9e7f04d339fba9","AML","#d88b12","s"),
            ("LocalStudy581b0c2270ee518b","ALL","#106f83","^"), ("LocalStudy3298ea3d4d3e2f97","ALL","#23569c","D"),
            ("LocalStudya5b177f093cfd0fa","ALL",PURPLE,"v")]
    marks=["CD13","CD11b","CD34"]
    gates=[.05,.1,1.,5.]
    value=data.set_index(["sample","marker","max_negative_positive_percent"]).positive_percent_parent
    panel("H","Flow cytometry of primary leukemia cultures")
    label(180,1275,"Positive singlets (%)",13.0,"bold",align="center")
    for j,m in enumerate(marks):
        label(188+j*66,1298,m,11.8,"bold",align="center")
    for i,(code,diagnosis,color,symbol) in enumerate(styles):
        y=1310+i*28
        # The symbol and color identify the same culture in all three plots.
        ax=axes(12,y+6,16,16)
        ax.scatter([0],[0],s=48*SCALE**2,c=color,marker=symbol,linewidths=0)
        ax.set_axis_off()
        label(33,y+14,code,11.7,"bold",color)
        label(135,y+14,diagnosis,11.0,"normal",align="center")
        for j,m in enumerate(marks):
            v=value.loc[(code,m,gates[0])]
            page.tile(155+66*j,y,66,28,v/100,f"{v:.2f}",size=12,bold=i==0)
    page.frame(155,1310,198,140)
    for j,m in enumerate(marks):
        x=422+j*238
        label(x+99,1275,m,13.0,"bold",align="center")
        ax=axes(x,1296,197,137)
        ax.set(xticks=range(4),xticklabels=["0.05","0.1","1","5"], xlim=(-.16,3.16),
               ylim=(-5,105),yticks=[0,25,50,75,100])
        if j==0:
            ax.set_ylabel("Positive singlets (%)",labelpad=4*SCALE)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#d6e1e5",lw=.55*SCALE)
        for i,(code,_,color,symbol) in reversed(list(enumerate(styles))):
            a=[value.loc[(code,m,g)] for g in gates]
            line,=ax.plot(range(4),a,marker=symbol,ms=6.3*SCALE,color=color,
                          mec="white",mew=.6*SCALE,lw=(2.15 if i==0 else 1.45)*SCALE)
            line.set_gid(f"flow-{code}-{m}")
    label(752,1472,"Unstained events allowed above the gate (%)",12,"bold",align="center")


if __name__ == "__main__":
    titration()
    consistency()
    neurons()
    signature()
    external_markers()
    comparable_coverage()
    culture_gates()
    for a in page.fig.axes:
        a.spines[["right", "top"]].set_visible(False)
    style_bars(page.fig)
    page.save()
