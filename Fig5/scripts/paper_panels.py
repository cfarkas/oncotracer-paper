"""Shared drawing conventions for sequencing depth and motif profiles."""

from pathlib import Path
import json
import tempfile

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

FIG = Path(__file__).resolve().parents[1]
OUT = FIG / "source_data"
STYLE = json.loads((FIG.parent / "run_settings/paper_figures/figure4_style.json").read_text())
BLUE, TEAL, ORANGE, PURPLE, PINK = [STYLE[k] for k in ("blood", "control", "orange", "consensus", "cns")]
INK = "#14191D"
GRAY = "#626D73"
GROUPS = {"Control": TEAL, "ALL": BLUE, "AML": ORANGE, "CNS": PINK}


class Page:
    """Place axes in figure coordinates and export exactly the same panel boundaries."""

    INK, GROUPS = INK, GROUPS
    W = 1120

    def __init__(self, number, height, tiles, *, supplementary=False):
        self.number = number
        self.H = height
        self.TILES = tiles
        self.folder = FIG.parent / (f"Supp{number}" if supplementary else f"Fig{number}")
        self.stem = ("Supplementary_Figure_" if supplementary else "Figure_") + str(number)
        self.SCALE = scale = 72 * 22.5 / self.W
        assert height <= 1.6 * self.W
        mpl.rcParams.update(
            {
                "font.family": STYLE["font"],
                "font.size": 11.6 * scale,
                "pdf.fonttype": 42,
                "svg.fonttype": "none",
                "svg.hashsalt": f"oncotracer-{number}",
                "axes.labelsize": 11.8 * scale,
                "axes.linewidth": scale,
                "xtick.labelsize": 10.8 * scale,
                "ytick.labelsize": 10.8 * scale,
                "figure.facecolor": "white",
            }
        )
        self.fig = plt.figure(figsize=(self.W * scale / 72, height * scale / 72))

    @staticmethod
    def read(name):
        return pd.read_table(OUT / (name + ".tsv"))

    def save(self):
        with tempfile.TemporaryDirectory(dir=self.folder) as tmp:
            for fmt in ("pdf", "png", "svg"):
                path = Path(tmp) / f"{self.stem}.{fmt}"
                self.fig.savefig(path, dpi=300)
                path.replace(self.folder / path.name)
        plt.close(self.fig)
        boxes = {key: [self.SCALE * v for v in rect] for key, rect in self.TILES.items()}
        (self.folder / "provenance/panels.json").write_text(json.dumps(boxes, indent=2) + "\n")

    def label(self, x, y, s, size=12, weight="normal", color=INK, align="left", **kw):
        return self.fig.text(
            x / self.W,
            1 - y / self.H,
            s,
            fontsize=size * self.SCALE,
            fontweight=weight,
            color=color,
            ha=align,
            va="center",
            **kw,
        )

    def gene_label(self, x, y, before, symbol, after, size, ink=INK):
        """Center three runs with only the genomic locus in italics."""
        from matplotlib.font_manager import FontProperties
        renderer = self.fig.canvas.get_renderer()
        runs = [(before, "normal"), (symbol, "italic"), (after, "normal")]
        widths = []
        for text, style in runs:
            prop = FontProperties(style=style, weight="bold", size=size*self.SCALE)
            pixels, _, _ = renderer.get_text_width_height_descent(text, prop, False)
            widths.append(pixels*self.W/self.fig.bbox.width)
        left = x-sum(widths)/2
        for (text,style),w in zip(runs,widths):
            self.label(left,y,text,size,"bold",ink,style=style)
            left += w

    def panel(self, letter, title=None):
        x, y, _, _ = self.TILES[letter]
        self.label(x + 9, y + 17, letter, 21, "bold", "black")
        if title:
            self.label(x + 34, y + 17, title, 16.5, "bold", "black")

    def section_rules(self, accents):
        """Place a thin rule below each heading, inside its export bounds."""
        for key, ink in accents.items():
            x0, y0, x1, _ = self.TILES[key]
            y = 1 - (y0 + 35) / self.H
            self.fig.add_artist(Line2D([(x0 + 12) / self.W, (x1 - 12) / self.W], [y, y],
                                       color=ink, lw=1.45, transform=self.fig.transFigure))

    def axes(self, x, y, w, h, grid="y"):
        ax = self.fig.add_axes([x / self.W, 1 - (y + h) / self.H, w / self.W, h / self.H])
        ax.spines[:].set_linewidth(0.82 * self.SCALE)
        ax.tick_params(width=0.92 * self.SCALE, length=3.5 * self.SCALE, pad=3 * self.SCALE)
        ax.set_axisbelow(True)
        return ax

    def legend(self, x, y, items, columns=3, size=11.6):
        handles = [
            Line2D(
                [],
                [],
                label=name,
                marker=m,
                color=c,
                lw=1.6 * self.SCALE if line else 0,
                ms=6.4 * self.SCALE,
                mew=0.5 * self.SCALE,
                mec="white",
            )
            for name, c, m, line in items
        ]
        self.fig.legend(
            handles=handles,
            ncol=columns,
            bbox_to_anchor=(x / self.W, 1 - y / self.H),
            loc="center",
            borderaxespad=0,
            frameon=False,
            fontsize=size * self.SCALE,
            handlelength=1.55,
            handletextpad=0.3,
            columnspacing=1.05,
        )
