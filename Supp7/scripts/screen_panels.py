"""Distant motifs, matched boundary sites, reference Hi-C and donor measurements."""

from functools import lru_cache

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap

from study_paths import FIG
from blood_panels import text, bar
from evidence import COHORT

BLUE, RED, GREEN = (COHORT[k] for k in ("ALL", "AML", "Control"))
INK, RULE = "#162735", "#adbbc3"
NEAR, FAR = "#097694", "#bc5225"


@lru_cache(maxsize=None)
def screen(name):
    return pd.read_table(FIG / "factor_screen" / (name + ".tsv"))


def panel_q(family):
    rows = screen("panel_tests")
    return rows.loc[rows.display & rows.family.eq(family), "q"].item()


def distant():
    # Rank by adjusted percentage-point difference in absolute value. Include
    # all distant 5mC discoveries regardless of effect size.
    d = screen("display_effects")
    r = d[(d.position == "distant") & (d.q < 0.05)]
    return r.sort_values("difference", key=abs, ascending=False)


def overview(f):
    """Plot every distant 5mC test and highlight discoveries by direction."""
    d = screen("positions").query("volcano")
    hits = d[d.highlight_A]
    background = d[~d.highlight_A]
    names = {name for motif in d.symbol for name in motif.split("::")}
    f.head("A", "Distant 5mC differences")
    grey = "#8c969e"
    f.key(60, 41, "AML higher", RED, "o", 11.8)
    f.key(163, 41, "ALL higher", BLUE, "o", 11.8)
    f.key(264, 41, "q ≥ 0.05", grey, "o", 11.8)
    ax = f.plot(57, 62, 293, 218)
    # Leave space for dots at zero because many adjusted P values are close to one.
    ax.set(
        xlim=(-13, 15.5),
        ylim=(-0.075, 2.7),
        xticks=[-10, -5, 0, 5, 10, 15],
        yticks=np.arange(0, 2.6, 0.5),
    )
    ax.set_ylabel("−log₁₀ (FDR-adjusted P)", fontsize=11.8 * f.s)
    for x in (-5, 5):
        ax.axvline(x, ls=(0, (4, 3)), color="#505963", lw=0.85 * f.s)
    ax.axvline(0, lw=0.5 * f.s, color=RULE)
    threshold = -np.log10(0.05)
    ax.axhline(threshold, ls=(0, (4, 3)), color=INK, lw=0.85 * f.s)
    ax.text(-12.6, threshold - 0.10, "5% FDR", fontsize=11.2 * f.s, va="top")
    ax.scatter(
        background.delta_pp,
        -np.log10(background.q),
        s=(4.8 * f.s) ** 2,
        color=grey,
        edgecolors="none",
        alpha=0.68,
        zorder=3,
    )
    for r in hits.itertuples():
        x, y = r.delta_pp, -np.log10(r.q)
        ink = BLUE if x > 0 else RED
        ax.scatter(x, y, s=(11 * f.s) ** 2, edgecolor="white", facecolor=ink, lw=0.8 * f.s, zorder=4)
        dx, dy = {"EBF1": (0, 0.21), "ZBTB7A": (-1.45, 0.33), "HES1": (3.28, 0.62)}[r.symbol]
        ax.annotate(
            r.symbol,
            xy=(x, y),
            xytext=(x + dx, y + dy),
            va="center",
            ha="center",
            color=ink,
            weight="bold",
            fontsize=12.4 * f.s,
            arrowprops=(
                None
                if dx == 0
                else dict(arrowstyle="-", lw=0.72 * f.s, color=ink, shrinkA=3 * f.s, shrinkB=6 * f.s)
            ),
        )
    for yy, s in [(0.43, f"{len(names)} TF names"), (0.20, f"{len(d):,} site sets")]:
        ax.text(15.2, yy, s, fontsize=11.35 * f.s, ha="right", va="center", weight="bold")
    text(f, 202, 316, "Adjusted ALL − AML (percentage points)", 11.9, "bold")


def positions_key(f, x):
    """Two site classes along a chromosome. Distances are symbolic."""
    y = 69
    f.segment(x + 32, y, x + 787, y, INK, 1.35)
    for i in range(35, 786, 6):
        f.segment(x + i, y - 2.4, x + i, y + 2.4, "#637980", 0.64)
    b = x + 178
    f.segment(b, 34, b, 82, INK, 1.05, (0, (3, 2)))
    text(f, b - 13, 46, "TAD boundary", 11.7, "bold", align="right")
    for offset, c, which, dist in [
        (197, NEAR, "Near", "≤5 kb (EBF1 ≤20 kb)"),
        (569, FAR, "Distant", "≥100 kb"),
    ]:
        p = x + offset
        f.segment(p - 11, y, p + 11, y, c, 10)
        f.segment(p + 12, 47, p + 24, 47, c, 1)
        f.segment(p + 4, 61, p + 12, 47, c, 0.95)
        text(f, p + 30, 47, which + " motif", 12.1, "bold", c, "left")
        text(f, p + (100 if which == "Near" else 117), 47, dist, 11.6, align="left")
    for pos in (x + 401, x + 408):
        f.segment(pos - 3, 75, pos + 3, 63, "white", 5)
        f.segment(pos - 3, 75, pos + 3, 63, INK, 1.2)


def contrasts(f):
    x, y, _, _ = f.TILES["B"]
    f.panel("B")
    text(f, x + 237, 17, "Adjusted 5mC at matched motif sites", 13.7, "bold")
    f.key(x + 475, 17, "ALL (15)", BLUE, "s", 11.9)
    f.key(x + 570, 17, "AML (28)", RED, "s", 11.9)
    text(f, x + 718, 17, "95% bootstrap CI", 11.6)
    positions_key(f, x)
    values = screen("display_effects")
    for k, tf in enumerate([*distant().symbol, "CTCF"]):
        a = values[values.symbol.eq(tf)].set_index("position").loc[["near", "distant"]]
        left = x + 46 + 201 * k
        cx = left + 76
        text(f, cx, 100, f"{tf}   ·   {a.pairs.iloc[0]:,} pairs", 12.2, "bold")
        ax = f.plot(left, 118, 152, 150, grid=True)
        ax.set_axisbelow(True)
        top = 6 if tf == "ZBTB7A" else 60
        ax.set(
            xlim=(-0.53, 1.53),
            ylim=(0, top * 1.18),
            yticks=np.arange(4) * top / 3,
            xticks=[0, 1],
            xticklabels=["Near", "Distant"],
        )
        if k == 0:
            ax.set_ylabel("5mC (%)", labelpad=2 * f.s)
        for diagnosis, c, offset in [("all", BLUE, -0.175), ("aml", RED, 0.175)]:
            mean = a[diagnosis + "_adj"].to_numpy()
            err = np.array([mean - a[diagnosis + "_low"], a[diagnosis + "_high"] - mean])
            assert (mean + err[1]).max() < top
            ax.bar(np.arange(2) + offset, mean, 0.33, facecolor=c, ec="black", lw=0.82 * f.s, zorder=3)
            ax.errorbar(
                np.arange(2) + offset,
                mean,
                yerr=err,
                fmt="none",
                color="black",
                lw=1.07 * f.s,
                capsize=3.4 * f.s,
                capthick=1.07 * f.s,
                zorder=4,
            )
        for j, (pos, r) in enumerate(a.iterrows()):
            q = f"{r.q:.4f}" if r.q < 0.9995 else ">0.999"
            label = ("q = " if q[0] != ">" else "q ") + q
            ax.text(
                j,
                top * 1.093,
                label,
                ha="center",
                va="center",
                fontsize=10.65 * f.s,
                weight="bold" if r.q < 0.05 else "normal",
            )
            ax.plot(
                [j - 0.22, j - 0.22, j + 0.22, j + 0.22],
                np.array([0.959, 0.995, 0.995, 0.959]) * top,
                color=INK,
                lw=0.77 * f.s,
            )
        q = a.interaction_q.iloc[0]
        text(f, cx, 310, f"Interaction q = {q:.4f}", 11.6, "bold" if q < 0.05 else "normal")


# Constant distance-normalized scales within each comparison. Mirroring a
# contact pair across the diagonal is for viewing only. Same and adjacent bins
# have no measurements and stay blank.
CONTACT = LinearSegmentedColormap.from_list(
    "contact", ["#142b69", "#2575b7", "#99c7e3", "#fbfbf9", "#f1aa88", "#cc463b", "#781f3e"], 257
)


def contact_matrix(ax, rows, left, right, value, lo, hi, step, limit):
    n = (hi - lo) // step
    z = np.full((n, n), np.nan)
    a, b = ((rows[name].to_numpy() - lo) // step for name in (left, right))
    assert np.all((a >= 0) & (b < n) & (b - a >= 2))
    z[a, b] = z[b, a] = rows[value]
    assert np.isfinite(z).sum() == 2 * len(rows)
    ax.imshow(
        z,
        extent=(lo, hi, hi, lo),
        cmap=CONTACT,
        interpolation="none",
        rasterized=True,
        vmin=-limit,
        vmax=limit,
        aspect="auto",
    )
    ax.set(xlim=(lo, hi), ylim=(hi, lo))


def motif_map(f, cx, top, size, rows):
    ax = f.plain(cx - size / 2, top, size, size)
    assert len(rows) == 171 and np.all(rows.n == 12)
    contact_matrix(ax, rows, "left_kb", "right_kb", "log2_OE", -500, 500, 50, 0.85)
    ax.axvline(0, color=INK, lw=0.78 * f.s)
    ax.axhline(0, color=INK, lw=0.78 * f.s)
    for offset in (-500, 0, 500):
        pos = offset * size / 1000
        label = str(offset).replace("-", "−")
        text(f, cx + pos, top + size + 10, label, 10.6)
        text(f, cx - size / 2 - 5, top + size / 2 + pos, label, 10.1, align="right")
    f.segment(cx - 5, top - 3, cx + 5, top - 3, INK, 3.6)


def key_map(f, cx, top, size):
    # One drawing locates the two DNA fragments in all four measured maps.
    text(f, cx, top - 21, "Contact map key", 12.7, "bold")
    ax = f.plain(cx - size / 2, top, size, size)
    ax.set(xlim=(0, 2), ylim=(2, 0))
    for i in (0, 1):
        for j in (0, 1):
            c = "#e1e7eb" if i == j else "#f9eccb"
            ax.add_patch(Rectangle((i, j), 1, 1, facecolor=c, edgecolor="white", lw=1 * f.s))
            label = "Same side" if i == j else "Across site"
            ax.text(
                i + 0.5,
                j + 0.71,
                label,
                color=INK,
                ha="center",
                va="center",
                weight="bold",
                fontsize=11.25 * f.s,
            )
            yy = j + 0.49
            ax.plot([i + 0.1, i + 0.9], [yy, yy], color=INK, lw=0.93 * f.s)
            ax.plot(i + 0.5, yy, marker="D", ms=4.8 * f.s, color=INK)
            a, b = (0.13, 0.44) if i == j == 0 else ((0.56, 0.87) if i == j else (0.2, 0.8))
            u = np.linspace(0, np.pi, 61)
            ax.plot(
                i + a + (b - a) * (0.5 - 0.5 * np.cos(u)), yy - 0.24 * np.sin(u), color=INK, lw=1.4 * f.s
            )
    ax.axvline(1, lw=0.8 * f.s, color=INK)
    ax.axhline(1, lw=0.8 * f.s, color=INK)
    text(f, cx, top + size + 11, "0 = motif site", 11.5, "bold")


def insulation(f, cx, y, tf, series):
    """Show donor ratios on a percent scale. Tests retain the original log scale."""
    a = screen("insulation").query("symbol==@tf and series==@series")
    tests = screen("contact_tests").query("symbol==@tf and series==@series")
    q = tests.q.item()
    if series == "GSE243299":
        title = "GSE243298"
        groups = [("Healthy BM", "Control", GREEN), ("B-ALL", "B-ALL", BLUE)]
    else:
        title = series
        groups = [("T-ALL", "T-ALL", "#87548d"), ("AML", "AML", RED)]
    text(f, cx, y, title + "    " + f"q = {q:.3f}", 11.6, "bold" if q < 0.05 else "normal")
    ax = f.plot(cx - 52, y + 13, 153, 53)
    ax.spines["left"].set_visible(False)
    ax.set(
        xlim=(18.8, 31.2),
        ylim=(-0.57, 1.57),
        yticks=[],
        xticks=[20, 25, 30],
        xticklabels=["20%", "25%", "30%"],
    )
    ax.tick_params(labelsize=10.7 * f.s, length=2.1 * f.s, pad=2.8 * f.s)
    for h, (name, label, c) in enumerate(groups):
        z = a[a.group == name]
        v = np.sort(z.reduction_pct.to_numpy())
        assert v.min() > 19 and v.max() < 31
        j = 1 - h
        text(f, cx - 57, y + 27 + 24.9 * h, f"{label} ({len(v)})", 11.3, "bold", c, "right")
        ax.hlines(j, 19, 31, lw=0.64 * f.s, color="#d1dde0", zorder=-1)
        dx = np.zeros(len(v))
        for i in range(len(v)):
            # Keep each measured x value. Pack points across the group row.
            for dx[i] in np.r_[0, np.column_stack((np.arange(1, 24), -np.arange(1, 24))).ravel() / 52]:
                if np.all(np.hypot((v[:i] - v[i]) * 153 / 12.4, (dx[:i] - dx[i]) * 53 / 2.14) > 4.36):
                    break
            else:
                raise ValueError(f"Insufficient vertical space for {tf} {name}")
        ax.scatter(v, j + dx, s=(4.8 * f.s) ** 2, fc=c, ec="white", lw=0.3 * f.s, zorder=3)
        # Back-transform the group mean used in the test, not the mean of ratios.
        mid = 100 * (1 - 2 ** z.near_minus_distant.mean())
        ax.vlines(mid, j - 0.36, j + 0.36, color="black", lw=1.42 * f.s, zorder=4)


def contacts(f):
    _, y, _, _ = f.TILES["C"]
    f.panel("C")
    text(f, 181, y + 17, "Hi-C contacts around motif sites", 13.7, "bold")
    text(f, 552, y + 17, "B-ALL   ·   GSE222679 (12)   ·   50 kb bins", 12, "bold")
    text(f, 868, y + 17, "Contacts", 11.7, "bold")
    bar(f, 938, y + 8, 209, CONTACT, ["Fewer", "Expected", "More"], 11.0)
    table = screen("maps").query("series=='GSE222679'")
    qc = screen("contact_qc").set_index("symbol")
    sel = distant()
    sel = sel[qc.loc[sel.symbol, "eligible_for_display"].to_numpy()]
    assert len(sel) == 2
    size = 172
    key_map(f, 107, y + 84, size)
    for i, r in enumerate(sel.itertuples()):
        tf = r.symbol
        mid = 457 + 489 * i
        text(f, mid, y + 43, f"{tf}    ·    {qc.at[tf,'complete_pairs']:,} matched pairs", 13.2, "bold")
        f.segment(mid - 213, y + 54, mid + 213, y + 54, INK, 0.7)
        for k, label in enumerate(["Near", "Distant"]):
            cx = mid + (k - 0.5) * 237
            cut = "≤20" if r.design == "GM12878 20 kb" else "≤5"
            title = f"Near boundary ({cut} kb)" if not k else "Distant (≥100 kb)"
            text(f, cx, y + 68, title, 11.9, "bold", NEAR if not k else FAR)
            motif_map(f, cx, y + 84, size, table.query("symbol==@tf and position==@label"))
        text(f, mid, y + 284, "Distance to motif on both axes (kb)", 11.2)
        for k, series in enumerate(["GSE243299", "E-MTAB-13122"]):
            insulation(f, mid + (k - 0.5) * 237, y + 311, tf, series)
    f.segment(17, y + 297, 1183, y + 297, RULE, 0.75)
    f.segment(702, y + 37, 702, y + 393, RULE, 0.74)
    text(f, 107, y + 319, "Drop in cross-site contact", 12.3, "bold")
    text(f, 107, y + 335, "ratio near a boundary", 12.3, "bold")
    f.key(44, y + 359, "Donor", INK, "o", 11.3)
    f.segment(115, y + 352, 115, y + 366, "black", 1.55)
    text(f, 124, y + 359, "Mean", 11.3, align="left")
    text(f, 107, y + 384, "Independent Hi-C cohorts", 11.25)
