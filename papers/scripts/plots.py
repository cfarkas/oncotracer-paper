"""Render study data into a separate proof, sharing the original coordinate systems."""

from pathlib import Path
import sys
import importlib.util
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

HERE = Path(__file__).resolve().parents[1]
PAPER = HERE.parent
ART = HERE / "analysis/art"
ART.mkdir(exist_ok=True)
sys.path.insert(0, str(PAPER))
BLUE, TEAL, RUST, PLUM, INK, GRAY = "#195e92", "#007d73", "#b24923", "#694288", "#161f26", "#516471"
RAMP = ["#fbfcfd", "#d4eeec", "#83c9c1", "#228d9e", "#255c8d", "#332358"]


def module(path, key):
    src = PAPER / path
    sys.path.insert(0, str(src.parent))
    spec = importlib.util.spec_from_file_location(key, src)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


def finish(fig, key):
    for ax in fig.axes:
        for line in ax.get_xgridlines() + ax.get_ygridlines():
            line.set_color("#d3dfe3")
            line.set_linestyle("-")
            line.set_linewidth(0.49 * fig.get_figwidth() / 10)
        for spine in ax.spines.values():
            if spine.get_visible():
                spine.set_edgecolor("#18242b")
    mpl.rcParams.update({"pdf.fonttype": 42, "pdf.compression": 6})
    fig.savefig(ART / f"{key}.pdf", dpi=300, facecolor="white")
    plt.close(fig)
    print(key, flush=True)


def strip_boxes(ax, groups, s, colors=(BLUE, RUST), focus=None):
    import clinical_panels as cp

    cp.plain(ax)
    for i, (a, c) in enumerate(zip(groups, colors)):
        y = np.asarray(a)
        ax.boxplot(
            y,
            positions=[i - 0.19],
            widths=0.25,
            patch_artist=True,
            showfliers=False,
            boxprops=dict(fc=c + "30", ec=INK, lw=1.2 * s),
            whiskerprops=dict(color=INK, lw=0.95 * s),
            capprops=dict(color=INK, lw=0.95 * s),
            medianprops=dict(color=INK, lw=1.7 * s),
            manage_ticks=False,
        )
        rank = np.argsort(np.argsort(y, kind="stable"))
        offsets = np.array([0.16, 0.04, 0.28, 0.1, 0.22])[rank % 5]
        ax.scatter(i + offsets, y, marker="s", s=27 * s * s, fc=c, ec="white", lw=0.52 * s, zorder=4)
        if focus is not None and focus in a.index:
            j = list(a.index).index(focus)
            ax.scatter(
                i + offsets[j], y[j], s=66 * s * s, marker="D", fc=INK, ec="white", lw=0.65 * s, zorder=5
            )
    ax.set_xlim(-0.50, 1.50)


def pages(key):
    if key == "Supp6":
        from Fig5.scripts import paper_panels as pp
    else:
        sys.path.insert(0, str(PAPER / "Fig5/scripts"))
        import paper_panels as pp
    pp.STYLE["font"] = "Liberation Sans"
    pp.Page.save = lambda page: finish(page.fig, key)
    if key == "Fig5":
        sys.path.insert(0, str(PAPER / "analyses/clinical_associations/scripts"))
        import clinical_panels as cp

        cp.boxes = strip_boxes
        import regulatory_plots as f

        f.CENTER = LinearSegmentedColormap.from_list("site", RAMP)
        f.draw()
    elif key == "Fig6":
        m = module("Fig6/scripts/molecules.py", "case_summary")
        old = m.confidence

        def confidence(f, j, t):
            old(f, j, t)
            ax = f.fig.axes[-1]
            for band in list(ax.collections):
                band.remove()
            z = m.read("case_curves", m.CASES[j])
            for field, c in [("alternative_score", "#718390"), ("score", m.COLORS[j])]:
                y = z.groupby("retained_pct")[field].quantile([0.25, 0.75]).unstack()
                ax.vlines(y.index, y[0.25], y[0.75], lw=2.3, color=c, zorder=1.7)
                for bound in [0.25, 0.75]:
                    ax.plot(y.index, y[bound], marker="_", ls="none", ms=7, mew=1.25, c=c, zorder=1.75)

        m.confidence = confidence
        m.main()
    elif key == "Supp6":
        f = module("Supp6/scripts/depth_figure.py", "depth_render")
        depth = f.depth_axis

        def depth_axis(*a):
            ax = depth(*a)
            ax.axvspan(1.76, 2.24, color="#ebf2f3", lw=0, zorder=-3)
            return ax

        f.depth_axis = depth_axis
        for draw in [
            f.titration,
            f.consistency,
            f.neurons,
            f.signature,
            f.external_markers,
            f.comparable_coverage,
        ]:
            draw()
        for ax in f.page.fig.axes:
            ax.spines[["right", "top"]].set_visible(False)
        f.style_bars(f.page.fig)
        f.page.save()


if __name__ == "__main__":
    pages(sys.argv[1])
