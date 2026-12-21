"""Shared figure keys and the PDGFRA reference region in panel F."""

from functools import lru_cache

import numpy as np
import pandas as pd
from matplotlib.patches import Polygon
from matplotlib import patheffects

from study_paths import OUT8
from evidence import LINK, COHORT

BLUE, RED = COHORT["ALL"], COHORT["AML"]
GREY = "#455661"
NAMES = {
    "PDGFRA": "FIP1L1 LNX1 PDGFRA KIT KDR CLOCK",
}


@lru_cache(None)
def data(name):
    return pd.read_table(OUT8 / (name + ".tsv"))


def text(f, x, y, s, size=11, weight="normal", color="black", align="center", **kw):
    f.label(x, y, s, size, weight, color, align, **kw)


def bar(f, x, y, w, cmap, labels, fontsize=10):
    ax = f.plain(x, y, w, 6)
    ax.imshow(np.linspace(-1, 1, 256)[None], aspect="auto", cmap=cmap)
    for value, xx in zip(labels, np.linspace(x, x + w, len(labels))):
        text(f, xx, y + 14, value, fontsize)


LEFT, WIDTH, HI_TOP = 82, 494, 50


def domain_ridge(ax, a, b, scale):
    """A fine ink line with a light halo stays visible on both ends of the map."""
    (line,) = ax.plot(
        [a, (a + b) / 2, b],
        [0, (b - a) / 2, 0],
        color="#172d3f",
        lw=1.12 * scale,
        solid_capstyle="butt",
        solid_joinstyle="miter",
    )
    line.set_path_effects([patheffects.withStroke(linewidth=2.3 * scale, foreground=(1, 1, 1, 0.81))])
    return line


def map_triangle(f, x, y, w, h, contacts, dom, lo, hi):
    mat = np.full((56, 56), np.nan)
    mat[(contacts.bin2 - lo) // 50_000, (contacts.bin1 - lo) // 50_000] = contacts.log2_OE
    ticks = np.linspace(lo, hi, 57)
    i, j = np.meshgrid(ticks, ticks)
    ax = f.plain(x, y, w, h)
    ax.pcolormesh(
        (i + j) / 2,
        (j - i) / 2,
        mat,
        cmap=LINK,
        vmin=-2,
        vmax=2,
        shading="flat",
        rasterized=True,
        antialiased=False,
    )
    ax.set(xlim=(lo, hi), ylim=(0, (hi - lo) / 2))
    frame = Polygon([[lo, 0], [(lo + hi) / 2, (hi - lo) / 2], [hi, 0]], transform=ax.transData)
    for r in dom.itertuples():
        domain_ridge(ax, r.start, r.end, f.s).set_clip_path(frame)
    text(f, x + 46, y + 9, "log₂ contact ratio", 11.2)
    bar(f, x, y + 20, 96, LINK, ["−2", "0", "2"])
    text(f, x + w - 55, y + 9, "50 kb bins", 11.3)
    f.segment(x + w - 104, y + 28, x + w - 79, y + 28, "#172d3f", 1.3)
    text(f, x + w - 37, y + 28, "TAD limits", 11.2)


def context(f, key, gene, motifs):
    x, y, right, bot = f.TILES[key]
    assert right - x == 600
    contacts = data("HiC").query("locus=='PDGFRA'")
    dom = data("domains").query("locus=='PDGFRA'")
    chrom = int(dom.chr.iloc[0])
    lo, hi = int(contacts.bin1.min()), int(contacts.bin2.max()) + 50_000
    assert len(contacts) == 1540 and hi - lo == 2_800_000
    left, w = x + LEFT, WIDTH
    project = lambda pos: left + (pos - lo) * w / (hi - lo)
    f.panel(key)
    f.gene_label(x + 300, y + 16, "", gene, " region   ·   chromosome " + str(chrom), 14, "black")
    text(f, x + 305, y + 38, "Reference Hi-C   ·   Prefrontal cortex   ·   GSE87112", 11.9, "bold")
    top_offset, h = HI_TOP, 202
    map_triangle(f, left, y + top_offset, w, h, contacts, dom, lo, hi)
    top = y + top_offset + h + 9
    for j, r in enumerate(dom.itertuples()):
        a, b = max(lo, r.start), min(hi, r.end)
        if project(b) - project(a) > 1:
            f.segment(project(a) + 0.55, top, project(b) - 0.55, top, ["#347aa3", "#a6cadd"][j % 2], 7)
    text(f, left - 7, top, "TADs", 10.8, "bold", align="right")
    text(f, left - 7, top + 17, "CTCF", 11, "bold", align="right")
    t = motifs[
        (motifs.chr == chrom)
        & (motifs.mid >= lo)
        & (motifs.mid < hi)
        & motifs.ChIP
        & ~motifs.dup
        & motifs.valid
    ]
    ax = f.plain(left, top + 11, w, 12)
    ax.set(xlim=(lo, hi), ylim=(-1, 1))
    ax.axhline(0, c="#a2adb5", lw=0.55 * f.s)
    for strand, color in [(1, BLUE), (-1, RED)]:
        ax.vlines(t[t.strand == strand].mid, 0, strand, color=color, linewidth=0.92 * f.s)
    genes = (
        data("genes")
        .query("locus=='PDGFRA'")
        .sort_values("pos")
        .drop_duplicates("gene")
        .set_index("gene")
    )
    yy = top + 28
    for name in NAMES[gene].split():
        p = project(genes.loc[name, "pos"])
        dx = {"FIP1L1": -10, "LNX1": 8}.get(name, 0)
        f.segment(p, yy - 4, p + dx, yy + 1, GREY, 0.7)
        text(
            f,
            p + dx,
            yy + 10,
            name,
            11.4,
            "bold" if name == gene else "normal",
            "black" if name == gene else GREY,
            style="italic",
        )
    return left, lo, hi


def axis_labels(ax, lo, hi, f):
    ticks = np.linspace(lo, hi, 8)
    ax.set_xticks(ticks, [f"{bp/1e6:.2f}".rstrip("0").rstrip(".") for bp in ticks])
    ax.tick_params(labelsize=10.6 * f.s, length=3 * f.s, pad=2.8 * f.s)
