"""Render the comparison and export detection scores for each reference cell type."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from tune_blood_vae import DEST, METHOD, core, np, pd, record_table, score, vae

EB = score.CONSENSUS
SHOW = (EB, "bulk_vae", METHOD)
STYLE = {EB:("EB50", "#006963", "o"), "bulk_vae":("Original bVAE", "#625D82", "s"),
         METHOD:("Tuned bVAE", "#AF461F", "D")}
SETS = ("outer_pooled", score.EXTERNAL, score.UNSEEN)
DARK, LINE = "#22313A", "#CFD9DC"
TEXT = {"Naive B cell":"Naïve B cell", "Naive CD4 T cell":"Naïve CD4 T cell", "Naive CD8 T cell":"Naïve CD8 T cell"}


def by_cell():
    sets = {part:vae.load(DEST / "predictions" / (part + ".npz")) for part in (*score.OUTER, score.EXTERNAL, score.UNSEEN)}
    sets["outer_pooled"] = {k:np.concatenate([sets[p][k] for p in score.OUTER]) for k in ("y",*SHOW)}
    sets["outer_pooled"]["classes"] = sets[score.OUTER[0]]["classes"]
    rows = []
    for part, values in sets.items():
        for m in SHOW:
            _, cells = score.metrics(values["y"], values[m], values["classes"])
            rows.extend(dict(partition=part, method=m, **cell) for cell in cells)
    record_table(DEST / "cell_type_scores.tsv", rows)


def axes_style(ax):
    ax.spines[["right","left","top"]].set_visible(False)
    ax.spines["bottom"].set_color("#849397")
    ax.tick_params(axis="y", length=0, pad=7)
    ax.tick_params(axis="x", length=3, color="#849397")
    ax.grid(axis="x", linewidth=.55, color=LINE)
    ax.set_axisbelow(True)


def benchmark(ax, frame, field, left):
    f1 = field == "macro_f1"
    for i, m in enumerate(SHOW):
        _, col, mark = STYLE[m]
        vals = frame.loc[m].reindex(SETS)[field].to_numpy()
        x = vals * 100 if f1 else vals
        y = np.arange(3) + (i-1)*.24
        ax.scatter(x, y, color=col, marker=mark, s=28, edgecolor="white", linewidth=.45, zorder=3)
        for a,b in zip(x,y):
            ax.annotate(f"{a:.2f}", (a,b), xytext=(5,0), textcoords="offset points",
                        va="center", fontsize=7.6, color=col)
    ax.set_yticks(range(3), ["Three outer validation folds\n1,728 mixtures", "External selection study\nGSE35069 · 576 mixtures",
                             "Six donors, reporting only\nGSE184269 · 576 mixtures"] if left else [""]*3)
    ax.set_ylim(2.54,-.52)
    ax.set_xlim((51,98) if f1 else (8,50))
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.set_xlabel("Macro F1 at a 5% presence threshold (%)" if f1 else "Mean fraction error (percentage points)")
    ax.axhline(1.50, color="#8A989D", lw=.8, ls=(0,(2,3)), zorder=1)
    axes_style(ax)


def render():
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9.0, "text.color":DARK, "axes.labelcolor":DARK,
                         "xtick.color":DARK, "ytick.color":DARK, "pdf.fonttype":42, "axes.labelpad":6})
    fig = plt.figure(figsize=(9.35,9.1), facecolor="white")
    fig.text(.045,.972,"Tuning a bulk variational autoencoder for blood cell fractions",
             va="top", fontsize=16.7, weight="bold")
    handles = [Line2D([],[], marker=marker, color=color, lw=0, markersize=6, label=name)
               for name,color,marker in STYLE.values()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.038,.939), ncol=3, frameon=False,
               handletextpad=.35, columnspacing=1.8, borderaxespad=0)
    frame = pd.read_csv(DEST / "benchmark_scores.tsv", sep="\t").set_index(["method","partition"])
    fig.text(.045,.874,"A   Fraction recovery", fontsize=13, weight="bold")
    fig.text(.571,.874,"B   Cell-type detection", fontsize=13, weight="bold")
    benchmark(fig.add_axes([.220,.678,.292,.168]), frame, "mean_TV_pp", True)
    benchmark(fig.add_axes([.571,.678,.377,.168]), frame, "macro_f1", False)

    fig.text(.045,.583,"C   Acute lymphoblastic leukemia versus controls", fontsize=13, weight="bold")
    fig.text(.045,.558,"Six cases and seven controls. Horizontal lines show 95% confidence intervals for the mean difference.", fontsize=9)
    tests = pd.read_csv(DEST / "all_vs_controls.tsv", sep="\t").set_index(["method","cell_type"])
    ordered = tests.loc[EB].sort_values("raw_p_value").index
    ax = fig.add_axes([.240,.119,.493,.400])
    raw = fig.add_axes([.769,.119,.18,.400], sharey=ax)
    for col_idx, (m, dy) in enumerate([(EB,-.17),(METHOD,.17)]):
        lab, color, marker = STYLE[m]
        points = tests.loc[m].reindex(ordered)
        diff = points.difference_pp.to_numpy()
        err = np.vstack((diff-points.ci95_low_pp.to_numpy(), points.ci95_high_pp.to_numpy()-diff))
        y = np.arange(len(ordered))+dy
        ax.errorbar(diff, y, xerr=err, fmt=marker, lw=1.0, elinewidth=1.0, markersize=4.5, capsize=1.7,
                    color=color, markeredgewidth=.7, zorder=3)
        for idx, p in enumerate(points.raw_p_value):
            raw.text(col_idx+.5, idx, f"{p:.4f}", ha="center", va="center", fontsize=8.2, color=color)
        raw.text((col_idx+.5)/2,1.023,lab,transform=raw.transAxes,ha="center",fontsize=8.5,color=color,weight="bold")
    ax.set_yticks(range(len(ordered)), [TEXT.get(x,x) for x in ordered])
    ax.set_ylim(len(ordered)-.45,-.56)
    ax.set_xlabel("Estimated reference fraction in cases minus controls (percentage points)")
    ax.xaxis.set_major_locator(MultipleLocator(10))
    axes_style(ax)
    ax.axvline(0, color=DARK, lw=1.1)
    for i in range(1,len(ordered),2):
        ax.axhspan(i-.48,i+.48,color="#F3F6F6",zorder=0,lw=0)
        raw.axhspan(i-.48,i+.48,color="#F3F6F6",zorder=0,lw=0)
    raw.set_xlim(0,2)
    raw.set_axis_off()
    raw.text(.5,1.080,"Raw P",weight="bold",ha="center",transform=raw.transAxes)
    for extension, settings in [("pdf",{}),("png",{"dpi":235})]:
        path = DEST / ("Figure_4_blood_model_sensitivity." + extension)
        partial = path.with_suffix(".partial")
        fig.savefig(partial, format=extension, **settings)
        partial.replace(path)
    plt.close(fig)
    label = STYLE[core.load_json(DEST / "development_decision.json")["selected"]][0]
    legend = ("Blood cell fractions estimated by EB50 and the bulk variational autoencoder (bVAE). "
              "EB50 averages the fractions from a supervised encoder–decoder and a Bayesian read mixture. "
              "(A) Mean total-variation error, half the sum of absolute differences between estimated and known "
              "fractions in each simulated mixture, expressed in percentage points. Lower values indicate better fraction recovery. "
              "(B) Macro F1 averages cell-type F1 scores for types present in at least one mixture at the 5% threshold. "
              "Higher values indicate better detection. Three outer folds and the external study GSE35069 determined eligibility. "
              "The six GSE184269 donors supplied a separate reporting set. "
              f"The replacement rule selected {label} for Figure 4. "
              "(C) Each point gives the difference in mean reference DNA fraction between six donors with acute lymphoblastic "
              "leukemia and seven controls. Intervals and raw two-sided P values use the unpaired Student t-test. "
              "Controls provided peripheral blood. Case specimens included two peripheral blood, one bone marrow and three "
              "recorded as peripheral blood/bone marrow. NK denotes natural killer cells. HSC/MPP denotes hematopoietic "
              "stem cells and multipotent progenitors.\n")
    (DEST / "Figure_4_blood_model_sensitivity_legend.txt").write_text(legend)


if __name__ == "__main__":
    by_cell()
    render()
