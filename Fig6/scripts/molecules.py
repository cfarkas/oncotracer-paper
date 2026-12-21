"""Two aligned case profiles from the same inputs as Figures 1, 2, 4 and 6."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Rectangle
from matplotlib import patheffects
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "Fig5/scripts"))
from paper_panels import Page, INK, GRAY

sys.path.insert(0, str(ROOT / "run_settings/paper_figures"))
from bar_style import style_bars
from slides import data
from quantify_stains import eligible_stains
from case_models import CODES

CASES = list(CODES.values())
COLORS = ["#a43d20", "#5e418b"]
LOW = "#2260a0"
HIGH = "#c53d1b"
GOLD = "#dd8308"
NEUTRAL = "#83828e"
SEPARATOR = "#bec8cc"
TILE_HEIGHT = 905
MOD = LinearSegmentedColormap.from_list(
    "modified", ["#2e4a91", "#74a3d2", "#f9fbfb", "#f08770", "#b51d32"]
)
MOD.set_bad("#e2e4e4")
FLOW = LinearSegmentedColormap.from_list(
    "events", ["#3c3abb", "#164dda", "#00abdc", "#22d3be", "#e5ec34", "#ff7c10", "#c32009"]
)
TILES = {
    "A": [0, 0, 1120, 289],
    "B": [0, 289, 578, 594],
    "C": [578, 289, 805, 594],
    "D": [805, 289, 1120, 594],
    "E": [0, 594, 322, 905],
    "F": [322, 594, 1120, 905],
    "G": [0, 905, 1120, 1194],
    "H": [0, 1194, 578, 1499],
    "I": [578, 1194, 805, 1499],
    "J": [805, 1194, 1120, 1499],
    "K": [0, 1499, 1120, 1780],
}


def read(key, sid=None):
    d = pd.read_table(HERE / "source_data" / (key + ".tsv"))
    return d if sid is None else d[d["sample"] == sid].copy()


def label(f, x, y, t, size=12, bold=False, color=INK, **kw):
    return f.label(x, y, t, size, "bold" if bold else "normal", color, "center", **kw)


def rule(f, x, y, w, color=SEPARATOR, height=1):
    f.fig.add_artist(
        Rectangle(
            (x / f.W, 1 - y / f.H),
            w / f.W,
            height / f.H,
            facecolor=color,
            lw=0,
            transform=f.fig.transFigure,
        )
    )


def clean(a):
    a.spines[["top", "right"]].set_visible(False)


def case_header(f, j):
    sid = CASES[j]
    t = j * TILE_HEIGHT
    r = read("case_summary", sid).iloc[0]
    if j:
        rule(f, 10, t + 2, 1100, INK, 1.55)
    f.panel("AG"[j])
    f.label(36, t + 18, sid, 18, "bold", COLORS[j])
    title = (f"CNS tumor tissue   ·   {r.depth:.2f}× coverage   ·   Sturgeon predicts myxopapillary ependymoma"
             if j else f"Acute Myeloid Leukemia – Bone Marrow – {r.depth:.2f}×")
    f.label(177, t + 18, title, 15.5, "bold")
    rule(f, 15, t + 36, 1090, COLORS[j], 1.55)
    # Use the exact broad fractions in Figure 4. These describe DNA sources.
    d = pd.read_table(ROOT / "Fig4/source_data/figure4_displayed_compositions.tsv")
    d = d[(d["sample"] == sid) & (d.level == "broad")].sort_values("fraction", ascending=False)
    assert np.isclose(d.fraction.sum(), 1)
    f.label(18, t + 57, "Tian DNA fractions" if j else "DNA fractions", 14.5, "bold")
    f.label(264, t + 57, ["EB50", "90% intervals"][j], 11.6, "normal", GRAY, "right")
    a = f.axes(100 if j else 123, t + 76, 126 if j else 103, 144)
    a.barh(np.arange(len(d)), d.fraction * 100, color=d.color, height=0.65)
    if j:
        ci = read("case_lineage_intervals", sid).set_index("lineage").loc[d.cell_type]
        np.testing.assert_allclose(d.fraction, ci.fraction, atol=1e-9)
        bounds = np.stack([ci.fraction-ci.lower90, ci.upper90-ci.fraction]) * 100
        a.errorbar(ci.fraction*100, np.arange(len(d)), xerr=bounds, fmt="o", color="black",
                   mfc="white", ms=4.2*f.SCALE, capsize=3*f.SCALE, capthick=1.4*f.SCALE,
                   elinewidth=1.4*f.SCALE, zorder=4)
    a.set(xlim=(0, 50), ylim=(len(d) - 0.5, -0.5), yticks=[], xticks=[])
    a.axvline(0, c="black", lw=1.25 * f.SCALE, clip_on=False)
    a.spines[:].set_visible(False)
    for i, u in enumerate(d.itertuples()):
        yy = t + 76 + 144 * (i + 0.5) / len(d)
        f.label(18, yy, u.cell_type, 11.4, "normal")
        f.label(267, yy, f"{u.displayed_percent:.1f}%", 11.6, "bold", align="right")
    rule(f, 18, t + 229, 249)
    f.label(18, t + 248, "CpG calls", 11.8, "bold")
    f.label(267, t + 248, f"{int(r.calls):,}", 12.2, "bold", align="right")
    f.label(18, t + 270, f"5mC   {r.pct_m:.1f}%", 12, "normal")
    f.label(267, t + 270, f"5hmC   {r.pct_h:.1f}%", 12, "normal", align="right")
    confidence(f, j, t)
    genomic(f, j, t, r)


def confidence(f, j, t):
    z = read("case_curves", CASES[j])
    top = ["HOX Grp 4", "EPN–MPE"][j]
    title = ["MARLIN", "Sturgeon"][j]
    full = z[z.retained_pct == 100]
    f.label(294, t + 57, title, 14.5, "bold")
    f.label(565, t + 57, f"{top}   {full.score.mean():.3f}", 13.3, "bold", COLORS[j], "right")
    f.legend(
        430,
        t + 82,
        [(top, COLORS[j], "o", 1), ("Best alternative", "#718390", "s", 1)],
        columns=2,
        size=10.9,
    )
    a = f.axes(338, t + 102, 222, 129)
    clean(a)
    for v, m, c in [("alternative_score", "s", "#718390"), ("score", "o", COLORS[j])]:
        y = z.groupby("retained_pct")[v].quantile([0.25, 0.50, 0.75]).unstack()
        a.fill_between(y.index, y[0.25].values, y[0.75].values, color=c, alpha=0.18, lw=0)
        a.plot(y.index, y[0.5], m + "-", color=c, lw=1.9, ms=5.8, mew=0.75, mec="white")
    a.set(
        xscale="log",
        ylim=(0, 1.04),
        xlim=(0.92, 109),
        ylabel="Class score",
        yticks=[0, 0.25, 0.5, 0.75, 1],
        yticklabels=["0", "0.25", "0.5", "0.75", "1"],
    )
    a.set_xticks([1, 2, 5, 10, 20, 50, 100], labels=["1", "2", "5", "10", "20", "50", "100"])
    a.minorticks_off()
    label(f, 442, t + 271, f"Probes retained (%)   ·   n = {int(full.total_probes.iat[0]):,}", 11.4)


def genomic(f, j, t, r):
    sid = CASES[j]
    d = read("case_genomes", sid)
    f.label(599, t + 57, "Copy number", 14.5, "bold")
    events = pd.read_table(ROOT / "Fig1/source_data/accepted_cna_events.tsv")
    ev = events[events["sample"] == sid]
    caption = (
        f"Relative 3q loss   ·   Chr {ev.chrom.item()} gain   ·   {ev.size_mb.item():.2f} Mb"
        if j == 0
        else "Relative changes   ·   leave-one-control-out support"
    )
    f.label(1100, t + 57, caption, 12.2, "bold", "#a65c02" if j == 0 else COLORS[1], "right")
    a = f.axes(649, t + 78, 451, 86)
    b = f.axes(649, t + 185, 451, 47)
    spans = d.groupby("chrom").window.agg(["min", "max"])
    mid = (spans["min"] + spans["max"]) / 2
    for ax in [a, b]:
        clean(ax)
        ax.set_xlim(-2, d.window.max() + 2)
        ax.vlines(
            spans["min"].values[1:] - 0.5,
            0,
            1,
            transform=ax.get_xaxis_transform(),
            lw=0.7,
            color="#b7bfc1",
            zorder=0,
        )
    a.scatter(d.window, d.raw_log2, s=3.9, color="black", edgecolors="none", rasterized=True, alpha=0.79)
    for c, z in d.groupby("chrom"):
        a.plot(z.window, z.segment, color=GOLD, lw=2.05, solid_capstyle="butt")
    a.set(ylim=(-2.35, 1.45), yticks=[-2, -1, 0, 1], xticks=[], ylabel="log₂ ratio")
    for v in ev.itertuples():
        region = d[
            (d.chrom == v.chrom) & (d.start_0based < v.end_1based) & (d.end_0based >= v.start_1based)
        ]
        a.plot(region.window, region.segment, color="#c0321b", lw=3.4)
        a.annotate(
            "21",
            xy=(region.window.mean(), 0.64),
            xytext=(region.window.mean() - 128, 1.07),
            color="#983218",
            ha="right",
            va="center",
            fontsize=10.6 * f.SCALE,
            weight="bold",
            arrowprops=dict(arrowstyle="-", color="#983218", lw=1.15),
        )
    relative_depth(a, f, d, j)
    # A common count scale allows comparison across these very different depths.
    b.fill_between(
        d.window.to_numpy(), np.log10(d.direct_snvs.to_numpy() + 1), step="mid", color="#176d86", lw=0.4
    )
    b.set_ylim(0, 2.58)
    b.set_yticks([0, np.log10(11), np.log10(101)], ["0", "10", "100"])
    b.tick_params(axis="y", labelsize=9.3 * f.SCALE, length=2)
    b.set_ylabel("SNVs/Mb", fontsize=10.5 * f.SCALE)
    use = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21]
    b.set_xticks(mid.loc[use], labels=use)
    b.tick_params(axis="x", length=2, labelsize=10 * f.SCALE)
    f.label(651, t + 174, f"{int(r.snvs):,} SNVs", 11.4, "bold")
    motif_count = f"{int(r.core_snvs):,} in motifs"
    if j:
        motif_count += f" ({r.core_snvs/r.snvs:.1%})"
    f.label(1101, t + 174, motif_count, 11.4, "normal", align="right")
    label(f, 872, t + 271, "Chromosome", 11.6)


def relative_depth(ax, f, d, j):
    """Overlay v7 contrasts. Keep primary segments and their amplitudes intact."""
    sid = CASES[j]
    z = pd.read_table(ROOT / "Fig1/source_data/relative_cna_decisions.tsv")
    z = z[(z["sample"] == sid) & z.decision.isin(["gain", "loss"])]
    counts = pd.read_table(ROOT / "Fig1/source_data/relative_cna_sensitivity.tsv")
    z = z.merge(counts, on=["sample", "region", "decision", "role", "scale"], validate="one_to_one")
    if j:
        # Recurrent changes in the published MPE series (Neuro-Oncology, 2022).
        sets = [
            ("9", {"9p", "9q"}, "gain", -121, 1.16),
            ("10p", {"10p"}, "loss", 118, -1.70),
            ("18", {"18p", "18q"}, "gain", -122, 1.19),
            ("22q", {"22q"}, "loss", -150, -1.70),
        ]
    else:
        sets = [("3q", set(z[(z.scale == "window") & (z.chrom == 3)].region), "loss", 83, -1.70)]
    for text, regions, state, offset, y in sets:
        block = z[z.region.isin(regions) & (z.decision == state)]
        if block.empty or len(block) != len(regions):
            continue
        color = HIGH if state == "gain" else LOW
        # Label a control-sensitive region with the count of supporting reruns.
        support = block["panels_" + state].min()
        total = block.panels_tested.max()
        if j or support < total:
            text += f" ({support}/{total})"
        mids = []
        for r in block.itertuples():
            site = d[(d.chrom == r.chrom) & (d.start_0based < r.end) & (d.end_0based >= r.start)]
            keep = site[site.raw_log2.notna()]
            x0, x1 = keep.window.min(), keep.window.max()
            ax.axvspan(x0 - 0.5, x1 + 0.5, color=color, lw=0, alpha=0.09, zorder=0)
            ax.plot(
                [x0 - 0.5, x1 + 0.5],
                [r.log2_relative] * 2,
                c=color,
                lw=3.4,
                solid_capstyle="butt",
                zorder=5,
            )
            mids.append((x0 + x1) / 2)
        x = mids[0] if j else np.mean(mids)
        mark = ax.annotate(
            text,
            xy=(x, block.log2_relative.iloc[0]),
            xytext=(x + offset, y),
            color=color,
            fontsize=10.7 * f.SCALE,
            weight="bold",
            ha="center",
            va="center",
            arrowprops=dict(arrowstyle="-", color=color, lw=1.35, shrinkA=0, shrinkB=1),
            zorder=7,
        )
        mark.set_bbox(dict(fc="white", ec="none", alpha=0.78, pad=0.18))


def cns_reads(f, t, rows, detail):
    """Show paired, oriented windows and the motif percentage on each molecule."""
    f.panel("H", f"Promoter and CTCF on {len(rows):,} reads")
    f.label(360, t+16, "Modified CpGs", 10.9, "bold")
    legend = f.axes(457, t+11, 92, 9)
    legend.imshow(np.linspace(0,1,101)[None,:], cmap=MOD, aspect="auto")
    legend.set(yticks=[], xticks=[0,50,100], xticklabels=["0","50","100%"])
    legend.spines[:].set_visible(False)
    legend.tick_params(length=0, labelsize=9.7*f.SCALE, pad=1.7*f.SCALE)

    # Position the anchors over their corresponding windows. The two sites
    # can be in either order on the genome. No contact or loop is inferred.
    anchors = [("TSS", 70, "Promoter"), ("CTCF", 229, "CTCF motif")]
    w = 135
    link = f.axes(70, t+60, 294, 22)
    link.set(xlim=(0,294), ylim=(0,22))
    link.set_axis_off()
    link.hlines(8, 2,292, color=INK, lw=1.45*f.SCALE)
    link.add_patch(Rectangle((46.5,4),42,8,facecolor="#805e9e",edgecolor="none"))
    link.plot([67.5,67.5,93.5],[12,19,19],c=INK,lw=1.15*f.SCALE)
    link.plot(93.5,19,">",ms=4.6*f.SCALE,c=INK)
    link.add_patch(Rectangle((218.5,2),16,12,facecolor="#0a7b76",edgecolor="none"))
    for left in [141,147]:
        link.plot([left,left+4],[3,13],color="white",lw=4*f.SCALE)
        link.plot([left,left+4],[3,13],color=INK,lw=f.SCALE)
    label(f,217,t+53,f"{rows.distance.median()/1000:.2f} kb",10.7)
    label(f,35,t+65,"Group",11.1,True)
    label(f,471,t+50,"CpGs near CTCF",12.5,True)
    label(f,457,t+68,"Individual reads",10.8)
    label(f,548,t+68,"◆ Mean",10.5,True)

    n = len(rows)
    y0, height = t+86, 164
    order = rows.sort_values("molecule").molecule
    groups = [("Low",LOW),("Middle",NEUTRAL),("High",HIGH)]
    for anchor, x, title in anchors:
        label(f,x+w/2,t+44,title,12.25,True)
        a = f.axes(x, y0, w, height)
        v = detail[detail.anchor.eq(anchor)].copy()
        v["pct"] = 100*(v.m+v.h)/v.calls
        matrix = v.pivot(index="molecule",columns="bp",values="pct").reindex(
            index=order, columns=range(-975,1000,50))
        a.imshow(matrix.to_numpy(), cmap=MOD, vmin=0, vmax=100, extent=(-1,1,n,0),
                 interpolation="none", aspect="auto", rasterized=True)
        a.axvline(0, color=INK, lw=.7*f.SCALE, ls=(0,(2,2)))
        a.set(yticks=[],xticks=[-1,0,1],xticklabels=["−1","0","1"])
        a.spines[:].set_visible(False)
        a.tick_params(labelsize=10.4*f.SCALE, length=2.7*f.SCALE)
        for name in ["Low","Middle"]:
            a.axhline(rows.loc[rows.stratum==name,"molecule"].max(),c="white",lw=1.4*f.SCALE)
        label(f,x+w/2,t+289,"From "+("TSS" if anchor=="TSS" else "motif")+" (kb)",11.5)

    a = f.axes(389,y0,134,height)
    a.set(xlim=(-3,103), ylim=(n,0), xticks=[0,50,100], yticks=[])
    a.spines[["left","right","top"]].set_visible(False)
    a.tick_params(labelsize=10.4*f.SCALE, length=2.7*f.SCALE)
    a.grid(axis="x", color="#dee3e7", lw=.6*f.SCALE)
    for name,color in groups:
        d=rows[rows.stratum.eq(name)].sort_values("molecule")
        lo,hi=d.molecule.min()-1,d.molecule.max()
        assert len(d)==hi-lo
        mid=(lo+hi)/2
        y=y0+height*mid/n
        label(f,32,y-7,name,11.6,True,color)
        label(f,32,y+8,f"n = {len(d)}",10.6)
        rule(f,60,y0+height*hi/n,5,color,height*(hi-lo)/n)
        # Align dots horizontally with the same rows in the two heatmaps.
        a.scatter(d.CTCF_pct,d.molecule-.5,s=(3.5*f.SCALE)**2,c=color,lw=0,alpha=.63)
        avg=d.CTCF_pct.mean()
        a.plot(avg,mid,marker="D",mec="white",mew=.9*f.SCALE,ms=7*f.SCALE,c=INK)
        label(f,550,y,f"{avg:.1f}%",11.4,True)
        if hi<n:
            a.axhline(hi,c=SEPARATOR,lw=.85*f.SCALE)
    label(f,456,t+289,"Modified CpGs (%)",11.5)


def methylation(f, j):
    sid = CASES[j]
    t = 289 + j * TILE_HEIGHT
    rows = read("centered_pairs", sid)
    detail = read("centered_calls", sid)
    if j:
        cns_reads(f, t, rows, detail)
        cohort(f, j, t)
        marker_map(f, j, t)
        return
    profiles = read("centered_profiles", sid)
    nrows = rows.row.max() + 1
    colors = {"Low": LOW, "Middle": NEUTRAL, "High": HIGH}
    f.panel("BH"[j], f"{len(rows):,} spanning reads")
    f.label(261, t + 17, "Promoter", 11.7, "bold")
    f.legend(441, t + 17, [(name, c, "s", 0) for name, c in colors.items()], columns=3, size=11.3)
    for k, (anchor, title) in enumerate([("TSS", "Promoter"), ("CTCF", "CTCF motif")]):
        x = 65 + k * 239
        w = 214
        label(f, x + w / 2, t + 46, title, 13.2, True)
        a = f.axes(x, t + 62, w, 59)
        a.set(xlim=(-1000, 1000), ylim=(0, 101), xticks=[], yticks=[0, 50, 100])
        a.tick_params(axis="both", labelsize=10.2 * f.SCALE)
        if k == 0:
            a.set_ylabel("Modified (%)", fontsize=10.7 * f.SCALE)
        else:
            a.set_yticklabels([])
        a.axvline(0, color=INK, lw=1.1, ls=(0, (3, 3)), alpha=0.7)
        for group, c in colors.items():
            d = profiles[(profiles.anchor == anchor) & (profiles.stratum == group)]
            a.plot(d.bp, d.modified_pct, c=c, lw=1.8, alpha=0.92)
        b = f.axes(x, t + 128, w, 130)
        v = detail[detail.anchor == anchor].groupby(["row", "bp"])[["calls", "m", "h"]].sum()
        mat = (
            (100 * (v.m + v.h) / v.calls)
            .unstack()
            .reindex(index=range(nrows), columns=range(-975, 1000, 50))
        )
        h = b.imshow(
            mat.values,
            extent=(-1000, 1000, nrows, 0),
            aspect="auto",
            cmap=MOD,
            vmin=0,
            vmax=100,
            interpolation="none",
            rasterized=True,
        )
        b.axvline(0, color=INK, ls=(0, (3, 3)), lw=1.1, alpha=0.9)
        b.set(yticks=[], xticks=[-1000, -500, 0, 500, 1000], xticklabels=["−1", "−0.5", "0", "0.5", "1"])
        b.tick_params(axis="x", labelsize=10.4 * f.SCALE, length=2.7 * f.SCALE)
        b.spines[:].set_visible(False)
        for g, c in colors.items():
            group = rows[rows.stratum == g]
            lb = group.row.min()
            ub = group.row.max() + 1
            b.add_patch(Rectangle((-1100, lb), 70, ub - lb, fc=c, ec="none", clip_on=False))
            if lb:
                b.axhline(lb, lw=1.8, color="white")
            if not k:
                label(f, x - 33, t + 128 + 130 * (lb + ub) / 2 / nrows, f"{len(group)}", 11.4, True, c)
        label(f, x + w / 2, t + 292, ["Distance from TSS (kb)", "Distance from motif (kb)"][k], 11.4)
    cb = f.fig.colorbar(h, cax=f.axes(537, t + 128, 9, 130), ticks=[0, 50, 100])
    cb.ax.tick_params(length=2, pad=1.4, labelsize=9.8 * f.SCALE)
    cb.outline.set_visible(False)
    label(f, 548, t + 103, "%", 11, True)
    cohort(f, j, t)
    marker_map(f, j, t)


def cohort(f, j, t):
    f.panel("CI"[j], "CTCF motif regions")
    cohort = ["Blood and marrow", "CNS tissue"][j]
    d = read("paired_donors")
    z = d[(d.cohort == cohort) & (d.Low >= 5) & (d.High >= 5)]
    test = read("paired_tests").query("cohort==@cohort").iloc[0]
    controls = int(z.group.eq("Control").sum())
    counts = f"Patients ({len(z)-controls})"
    if controls:
        counts += f" + controls ({controls})"
    label(f, 693, t + 42, cohort, 12.4, True)
    label(f, 693, t + 58, counts, 11.8, True)
    a = f.axes(632, t + 76, 150, 170)
    clean(a)
    a.set(
        xlim=(-0.22, 1.22),
        ylim=(20, 102),
        yticks=[20, 40, 60, 80, 100],
        xticks=[0, 1],
        xticklabels=["Low (≤20%)", "High (≥80%)"],
        ylabel="Modified CpGs (%)",
    )
    a.grid(axis="y", color="#dde4e8", lw=0.6)
    for r in z.itertuples():
        focus = r.sample == CASES[j]
        a.plot(
            [0, 1],
            [r.Low_pct, r.High_pct],
            "o-",
            c=COLORS[j] if focus else "#9ba8b1",
            lw=2.7 if focus else 1.45,
            ms=9 if focus else 5.8,
            mew=0.6,
            mec="white",
            zorder=6 if focus else 3,
            alpha=1 if focus else 0.83,
        )
    # Identify the case within the donor cohort even when a panel is read alone.
    f.legend(706, t + 211, [(CASES[j], COLORS[j], "o", 1)], columns=1, size=11.2)
    a.text(
        0.50,
        0.085,
        f"q = {test.q:.3g}",
        ha="center",
        va="center",
        transform=a.transAxes,
        fontsize=11.1 * f.SCALE,
    )
    label(f, 706, t + 286, "Promoter methylation", 11.7)


def marker_map(f, j, t):
    """Links record published gene sets. Dot counts come from the actual classifier inputs."""
    sid = CASES[j]
    f.panel("DJ"[j], "Tumor-associated genes")
    studies = read("marker_studies", sid)
    effects = read("marker_effects", sid).set_index("gene")
    genes = [
        ["HOXA6", "PBX3", "MEIS1", "HOXA9", "HOXB5", "NUP98", "NPM1", "FLT3", "WT1"],
        ["ARL15", "HOXC10", "NEFL", "PRAC1", "HOXB13", "KMO", "HOXA13", "HNF1B", "HOXB9", "HOXC13"],
    ][j]
    assert set(genes) == set(effects.index) == set(studies.gene)
    axis = f.axes(819, t + 57, 290, 232)
    axis.set(xlim=(0, 290), ylim=(232, 0))
    axis.axis("off")
    label(f, 865, t + 43, "Study", 11.35, True)
    label(f, 1027, t + 43, "Gene", 11.35, True)
    label(f, 1084, t + 43, "Probes", 11.35, True)
    ys = dict(zip(genes, np.linspace(10, 222, len(genes))))
    from matplotlib.path import Path as Curve
    from matplotlib.patches import PathPatch

    for k, ((author, year), group) in enumerate(studies.groupby(["first_author", "year"], sort=False)):
        color = [COLORS[j], "#176d86", "#966520"][k]
        start = (36, 113, 193)[k]
        for gene in group.gene:
            path = Curve(
                [(95, start), (135, start), (132, ys[gene]), (168, ys[gene])],
                [Curve.MOVETO, Curve.CURVE4, Curve.CURVE4, Curve.CURVE4],
            )
            axis.add_patch(PathPatch(path, ec=color, fill=False, lw=1.55, alpha=0.78))
        axis.scatter(95, start, s=105, c=color, ec="white", lw=0.8, zorder=3)
        label(f, 863, t + 57 + start - 7, author, 11.7, True, color)
        label(f, 863, t + 57 + start + 8, str(year), 11.2, color=color)
    for gene, y in ys.items():
        count = int(effects.loc[gene, "probes"])
        axis.scatter(
            168,
            y,
            s=(57 + 5 * count),
            fc=COLORS[j] if count else "white",
            ec=COLORS[j] if count else "#919a9f",
            lw=1.5,
            zorder=4,
        )
        color = INK if count else GRAY
        f.label(998, t + 57 + y, gene, 11.25, "bold" if count else "normal", color, style="italic")
        label(f, 1084, t + 57 + y, str(count), 11.7, bool(count), COLORS[j] if count else GRAY)


def cytometry(f):
    f.panel("E", "Flow cytometry in culture")

    d = read("case_cytometry")
    m = read("flow_markers")
    q = read("flow_quadrants", CASES[0])
    focal = m[m["sample"] == CASES[0]].set_index("marker")
    n = d.singlets.unique().item()
    label(f, 174, 641, f"{CASES[0]}   ·   {n:,} singlets", 12.6, True, COLORS[0])
    for j, other in enumerate(["CD34", "CD11b"]):
        z = d[d.y_marker == other]
        # Same compensated values and gate thresholds as the archived plots.
        x = z.y_asinh.to_numpy()
        y = z.x_asinh.to_numpy()
        xl = [(-5, 7.5), (-0.3, 8)][j]
        yl = (-0.4, 9.1)
        hist, xe, ye = np.histogram2d(x, y, bins=67, range=[xl, yl])
        density = gaussian_filter(hist, sigma=1.1)[np.searchsorted(xe, x) - 1, np.searchsorted(ye, y) - 1]
        rank = np.argsort(density)
        a = f.axes(45 + 142 * j, 671, 121, 161)
        a.set(
            xlim=xl,
            ylim=yl,
            xlabel=other,
            ylabel="CD13" if j == 0 else "",
            xticks=[[-4, 0, 4], [0, 2, 4, 6]][j],
            yticks=[0, 2, 4, 6, 8],
        )
        a.scatter(
            x[rank], y[rank], s=3.7, c=density[rank], cmap=FLOW, norm=LogNorm(), lw=0, rasterized=True
        )
        a.axvline(np.arcsinh(focal.loc[other, "threshold_linear"] / 5), color=INK, lw=1.23)
        a.axhline(np.arcsinh(focal.loc["CD13", "threshold_linear"] / 5), color=INK, lw=1.23)
        gate = q[(q.x_marker == "CD13") & (q.y_marker == other)]
        assert len(gate) == 4 and np.isclose(gate.percent_total.sum(), 100)
        for r in gate.itertuples():
            rx = 0.02 if r.y_status == "low" else 0.98
            yy = 0.96 if r.x_status == "high" else 0.035
            a.text(
                rx,
                yy,
                f"{r.percent_total:.2f}%",
                transform=a.transAxes,
                ha="left" if rx < 0.5 else "right",
                va="top" if yy > 0.5 else "bottom",
                fontsize=9.95 * f.SCALE,
                weight="bold",
                path_effects=[patheffects.withStroke(linewidth=3.7, foreground="white")],
            )
    from marrow_plot import marrow
    marrow(f)


def micrographs(f):
    f.panel("K", "LocalStudya2d6a6a8276176f8   ·   Cultured tumor cells")
    scores = read("stain_pairs").set_index(["series", "marker"])
    nuclei = eligible_stains()
    for i, r in enumerate(read("microscopy_fields").itertuples()):
        obj, raw = next(v for num, v in enumerate(data(r.series), 1) if num == r.field)
        assert np.isclose(1 / obj.scale[0], r.um_per_px)
        x, y, width = 12 + i * 370, 1541, 241
        # Scale the inset and overview together, keeping the original optical field.
        zoom = width * r.inset_size / r.width * r.zoom
        h = width * r.height / r.width
        side = r.inset_size
        close = raw[r.inset_top : r.inset_top + side, r.inset_left : r.inset_left + side]
        overview = raw[r.top : r.top + r.height, r.left : r.left + r.width]
        # Apply the same 16-bit display range to every field and magnification.
        a = micro_view(f, x, y, width, h, overview / 65535, r.um_per_px, 100)
        px, py = r.inset_left - r.left, r.inset_top - r.top
        a.add_patch(
            Rectangle((px - 0.5, py - 0.5), side, side, fill=False, ec="white", ls=(0, (3, 2)), lw=1.65)
        )
        for j, (stain, color) in enumerate(
            [(r.green, "#46ff76"), (r.red, "#ff6261"), (r.blue, "#6facff")]
        ):
            a.text(
                0.037,
                0.965 - j * 0.094,
                stain,
                ha="left",
                va="top",
                transform=a.transAxes,
                weight="bold",
                color=color,
                fontsize=12.5 * f.SCALE,
                bbox=dict(facecolor="black", edgecolor="none", alpha=0.55, pad=0.45),
            )
        right = x + width + 4
        micro_view(f, right, y, zoom, zoom, close / 65535, r.um_per_px, 25)
        pair_chart(f, right, y + zoom, zoom, h - zoom, r, scores, nuclei[nuclei.series == r.series])


def pair_chart(f, x, y, width, height, field, scores, nuclei):
    """Box and strip share a scale. Jitter only the horizontal coordinate."""
    markers = [field.green, field.red]
    label(f, x + width/2, y + 11, "MFI (10³ a.u.)", 11.4, True)
    a = f.axes(x + 18, y + 23, width - 20, height - 40, None)
    a.set(xlim=(-0.52, 1.52), ylim=(-3, 61), xticks=[0, 1], yticks=[0, 30, 60])
    a.set_xticklabels(markers, fontsize=10.7 * f.SCALE, weight="bold", color=INK)
    a.tick_params(axis="x", length=0, pad=2.1 * f.SCALE)
    a.tick_params(axis="y", labelsize=10 * f.SCALE, length=2.1 * f.SCALE, pad=1.6 * f.SCALE)
    clean(a)
    a.spines["bottom"].set_visible(False)
    a.axhline(0, lw=.8*f.SCALE, color=INK, zorder=0)
    rng = np.random.default_rng(1740)
    for i, (marker, color) in enumerate(zip(markers, ["#167368", "#a43d20"])):
        key = f"{field.green}-{field.red}-{marker}"
        row = scores.loc[field.series, marker]
        lo, q1, median, q3, hi = row[["q05_mfi","q25_mfi","median_mfi","q75_mfi","q95_mfi"]].astype(float)/1000
        stats = dict(med=median, q1=q1, q3=q3, whislo=lo, whishi=hi)
        fill = "#8dccc1" if i==0 else "#ecaa8f"
        box = a.bxp([stats], positions=[i-.18], widths=.39, capwidths=.25,
                    showfliers=False, manage_ticks=False, patch_artist=True,
                    boxprops=dict(facecolor=fill, edgecolor=color, linewidth=1.1*f.SCALE),
                    medianprops=dict(color=INK, linewidth=1.7*f.SCALE, solid_capstyle="butt"),
                    capprops=dict(color=color, linewidth=1.15*f.SCALE),
                    whiskerprops=dict(color=color, linewidth=1.15*f.SCALE))
        for part, artists in box.items():
            for j, artist in enumerate(artists):
                artist.set_gid(f"mfi-{part}-{j}-{key}")
        a.text(i - .18, hi + 1.3, f"{median:.1f}", ha="center", va="bottom",
               fontsize=10.2*f.SCALE, weight="bold", color=INK)
        rows = nuclei[nuclei.marker == marker]
        values = rows.corrected_mfi.to_numpy() / 1000
        assert (values > -2).all() and (values < 60).all()
        pos = i + rng.uniform(.155, .435, len(values))
        assert len(values) == row.nuclei and rows.marker_clipped_fraction.eq(0).all()
        dots = a.scatter(pos, values, s=(2.1*f.SCALE)**2, c=color, linewidths=0, alpha=.54)
        dots.set_gid(f"mfi-measured-{key}")


def micro_view(f, x, y, w, h, plane, um_per_px, scale):
    a = f.axes(x, y, w, h)
    rows, cols = plane.shape[:2]
    a.imshow(plane, vmin=0, vmax=1, interpolation="none", origin="upper")
    a.set(xticks=[], yticks=[], xlim=(-0.5, cols - 0.5), ylim=(rows - 0.5, -0.5))
    a.spines[:].set_visible(False)
    start, sy = 0.057 * cols, 0.93 * rows
    a.plot(
        [start, start + scale / um_per_px],
        [sy] * 2,
        color="white",
        lw=3.6,
        solid_capstyle="butt",
        path_effects=[patheffects.withStroke(linewidth=5, foreground="#151719")],
    )
    a.text(
        start,
        sy - 0.03 * rows,
        f"{scale} µm",
        color="white",
        fontsize=10.2 * f.SCALE,
        weight="bold",
        va="bottom",
        bbox=dict(facecolor="black", edgecolor="none", alpha=0.48, pad=0.3),
    )
    return a


def main():
    page = Page(6, TILES["K"][3], TILES)
    for j in (0, 1):
        case_header(page, j)
        methylation(page, j)
    cytometry(page)
    micrographs(page)
    style_bars(page.fig)
    page.save()


if __name__ == "__main__":
    main()
