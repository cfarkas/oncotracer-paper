"""Alternate evidence marks, including individual templates, using the frozen study tables."""

import sys
from matplotlib.patches import Rectangle
from plots import (
    BLUE,
    GRAY,
    INK,
    LinearSegmentedColormap,
    PAPER,
    RAMP,
    TEAL,
    finish,
    module,
    mpl,
    np,
    plt,
)
import json


def variant_chart():
    # The methods write tables only after figure export. The S2 example table is
    # produced earlier, so compare the selected rows with the existing copy.
    class Exported(Exception):
        pass

    save = mpl.figure.Figure.savefig

    def end(f, *args, **kwargs):
        mpl.figure.Figure.savefig = save
        n = 0
        for ax in f.axes:
            if ax.get_xlabel() == "Read templates":
                n += 1
                for bar in list(ax.patches):
                    x = bar.get_x()
                    w = bar.get_width()
                    assert int(w) == w
                    for j in range(int(w)):
                        ax.add_patch(
                            Rectangle(
                                (x + j + 0.05, -0.21),
                                0.90,
                                0.42,
                                fc=bar.get_facecolor(),
                                ec="black",
                                lw=0.68,
                            )
                        )
                    bar.remove()
                for obj in ax.texts:
                    if obj.get_text().isdigit():
                        obj.set_y(0.41)
                        obj.set_fontsize(9.0)
        assert n == 2
        finish(f, "Supp2")
        raise Exported

    mpl.figure.Figure.savefig = end
    try:
        m = module("Supp2/scripts/supp2.py", "support")

        def match(path, rows, fields):
            expected = list(m.rows(path))
            assert [{k: str(v) for k, v in r.items()} for r in rows] == expected

        m.table = match
        m.render()
    except Exported:
        pass
    finally:
        mpl.figure.Figure.savefig = save


def sequences():
    m = module("Supp1/scripts/lib/plot_strong_fusions.py", "junctions")
    m.PARTNER.update(a=BLUE, b=TEAL)
    m.FILLS.update(a="#d8ebf7", b="#daefe7", overlap="#d5b9dc", gap="#e8eaeb")
    m.JUNCTION = "#c64c1c"
    events = json.loads((m.SUPP1 / "strong_fusions/data/strong_fusion_reads.json").read_text())["events"]
    f, panels = m.compact_sheet(events)
    assert len(panels) == 14
    for obj in f.axes[0].texts:
        if len(obj.get_text()) == 1 and obj.get_text() in "ABCDEFGHIJKLMN" and obj.get_fontsize() > 9:
            obj.set_color("#142c3b")
    for line in f.axes[0].lines:
        if line.is_dashed():
            line.set_linewidth(0.88)
    finish(f, "Supp1")


def scores():
    import pandas as pd

    m = module("Supp3/scripts/06_render.py", "methods").detection_figure
    m.CMAP = LinearSegmentedColormap.from_list("detection", RAMP)
    base = PAPER / "Supp4"
    results = pd.read_csv(base / "Supplementary_Table_Figure_S4.csv")
    details = pd.read_table(base / "source_data/cell_type_detection.tsv")
    curves = pd.read_table(base / "source_data/recall_by_cutoff.tsv")

    # Short observed distributions are displayed directly without estimating densities.
    def marginal(ax, values, pos, colour, gid, *, horizontal=False):
        v = np.sort(np.asarray(values, float))
        v = v[np.isfinite(v)]
        if len(v) == 0:
            return
        spread = ((np.arange(len(v)) * 0.618) % 1 - 0.5) * 0.46
        lo, mid, hi = np.percentile(v, [25, 50, 75])

        def xy(x, y):
            return (x, y) if horizontal else (y, x)

        ax.plot(*xy([v.min(), v.max()], [pos - 0.09] * 2), lw=0.77, color=GRAY)
        ax.plot(*xy([lo, hi], [pos - 0.09] * 2), lw=4.6, color=colour, solid_capstyle="butt")
        ax.plot(*xy([mid, mid], [pos - 0.27, pos + 0.08]), lw=1.25, color=INK)
        ax.scatter(
            *xy(v, pos + 0.17 + spread * 0.70),
            fc=GRAY if horizontal else colour,
            ec=INK,
            s=6,
            lw=0.23,
            zorder=3,
        )

    m.distribution = marginal
    plt.rcParams.update(
        {"font.family": "Liberation Sans", "font.size": 8, "text.color": INK, "axes.edgecolor": INK}
    )
    f = plt.figure(figsize=m.SIZE, facecolor="white")
    m.plot_curves(f, curves)
    m.plot_type_scores(f, details)
    m.confusion_matrices(f, results)
    m.score_heatmap(f, results, details)
    finish(f, "Supp4")


if __name__ == "__main__":
    k = sys.argv[1]
    {"Supp1": sequences, "Supp2": variant_chart, "Supp4": scores}[k]()
