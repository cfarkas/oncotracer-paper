"""Private field-level plots for the paired fluorescence analysis in Figure 6K."""
from pathlib import Path
import sys
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PAPER / "Fig6/scripts"))
from quantify_stains import OUT, MARKERS, eligible_stains, paired_fields

INK = "#15292f"
TEAL = "#12685f"
RUST = "#a54121"
RULE = "#b2c3c7"


def draw():
    groups = list(paired_fields(eligible_stains()))
    groups.sort(key=lambda item: (item[0][1] == "GFAP", item[0][1] == "Iba1", item[0][2]))
    stats = pd.read_table(OUT / "stain_associations.tsv").set_index(["sample","series","field"])
    assert len(groups) == 4 and sum(len(d) for _, d in groups) == 417
    mpl.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42, "text.color":INK,
                         "axes.labelcolor":INK, "axes.edgecolor":INK, "font.size":10})
    fig = plt.figure(figsize=(12.5, 6.65), facecolor="white")

    def text(x, y, label, size, weight="normal", color=INK, align="left"):
        fig.text(x, y, label, ha=align, va="center", weight=weight, color=color, fontsize=size)

    def rule(y, color=RULE):
        fig.add_artist(Line2D([.043,.978], [y,y], transform=fig.transFigure, color=color, lw=.75))

    text(.043,.944,"Nuclear and perinuclear fluorescence in LocalStudya2d6a6a8276176f8",17,"bold")
    text(.043,.890,"Each point pairs a nucleus with its 3-µm outer ring. Both antibody measurements were unsaturated.",10.5)
    text(.974,.944,"417 pairs across four fields",11,"bold",TEAL,"right")
    text(.974,.890,"One culture",10.5,align="right")
    rule(.848, INK)
    text(.043,.793,"A",14,"bold")
    text(.069,.793,"Paired measurements",12,"bold")
    text(.978,.793,"Background-corrected mean fluorescence intensity (10³ arbitrary units)",10,align="right")
    for j, ((sample, series, scan), d) in enumerate(groups):
        x_marker, y_marker = MARKERS[series]
        ax = fig.add_axes([.074 + j*.237, .433, .182, .265])
        ax.scatter(d.nucleus/1000, d.perinuclear/1000, s=16, alpha=.67,
                   facecolors=TEAL, edgecolors=TEAL, linewidths=.15)
        ax.set(xlim=(-2,56), ylim=(-2,56), xticks=[0,15,30,45], yticks=[0,15,30,45],
               xlabel=f"Nuclear {x_marker}", ylabel=f"Perinuclear {y_marker}")
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(direction="out", length=3, labelsize=9)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, linewidth=.42, color="#d4dedd")
        ax.set_title(f"{x_marker} / {y_marker}   ·   Field {scan}", size=10.5, color=INK, weight="bold", pad=9)

    rule(.322, INK)
    text(.043,.281,"B",14,"bold")
    text(.069,.281,"Within-field associations",12,"bold")
    text(.978,.281,"Median ring intensity in the bottom and top quartiles of nuclear intensity (10³ arbitrary units)",10,align="right")
    headers = ["Stains", "Field", "Complete pairs", "Spearman ρ", "Bottom 25%", "Top 25%"]
    xs = [.044,.263,.414,.581,.755,.916]
    for col,(x,h) in enumerate(zip(xs,headers)):
        text(x,.226,h,9.6,"bold",TEAL if col == 3 else INK, "left" if col==0 else "center")
    rule(.204)
    for j,(key, d) in enumerate(groups):
        row = stats.loc[key]
        assert row.nuclei == len(d)
        assert np.isclose(d.nucleus.rank().corr(d.perinuclear.rank()),row.spearman_rho)
        values = [row.stain_pair, str(key[2]), str(row.nuclei), f"{row.spearman_rho:.2f}",
                  f"{row.low_ring_median/1000:.2f}", f"{row.high_ring_median/1000:.2f}"]
        for col,(x,s) in enumerate(zip(xs,values)):
            text(x,.181-.037*j, s.replace("-0.", "−0."),10, color=TEAL if col==3 else INK,
                 align="left" if col==0 else "center")
    rule(.049)
    path = PAPER / "dossiers/reports/LocalStudya2d6a6a8276176f8_paired_fluorescence.pdf"
    with PdfPages(path, metadata={"Title":"LocalStudya2d6a6a8276176f8 paired fluorescence by field", "Author":"OncoTracer study team"}) as report:
        report.savefig(fig)
        plt.close(fig)
        normalized = relative_view(groups)
        report.savefig(normalized)
        plt.close(normalized)


def relative_view(groups):
    """Plot the actual Table 6 rows in field order, including values below background."""
    columns = ["section", "sample", "series", "field", "nucleus_id", "marker", "relative_mfi",
               "corrected_mfi", "field_median_mfi", "marker_clipped_fraction", "complete_pair"]
    data = pd.read_csv(PAPER / "Supplementary_Tables/Supp_Table6.csv", usecols=columns,
                       dtype={"complete_pair":"boolean"})
    data = data[data.section == "stain_nuclei"]
    assert len(data) == 1021 and data.marker_clipped_fraction.eq(0).all()
    fig = plt.figure(figsize=(12.5, 6.65), facecolor="white")
    def text(x,y,s,size=10,weight="normal",color=INK,align="left"):
        fig.text(x,y,s,ha=align,va="center",size=size,color=color,weight=weight)
    def rule(y,color=RULE):
        fig.add_artist(Line2D([.043,.974], [y,y], transform=fig.transFigure, color=color, lw=.75))

    text(.043,.944,"Fluorescence relative to the field median",17,"bold")
    text(.043,.889,"LocalStudya2d6a6a8276176f8    Each unsaturated measurement is divided by the median for its marker in the same field. A value of 2 means twice that median.",10.5)
    rule(.848,INK)
    text(.043,.804,"C",14,"bold")
    text(.069,.804,"Variation within fields",12,"bold")
    text(.721,.804,"D",14,"bold")
    text(.748,.804,"Corrected intensity",12,"bold")
    text(.043,.751,"Stain pair",9.6,"bold")
    text(.179,.751,"Marker",9.6,"bold")
    text(.467,.751,"Relative intensity",9.6,"bold",align="center")
    text(.658,.751,"Middle 50%",9.6,"bold",align="center")
    for x,s in [(.745,"Regions"),(.822,"Median"),(.921,"5th–95th pct.")]:
        text(x,.751,s,9.6,"bold",align="center")
    top, bottom = .716, .193
    step = (top-bottom)/8
    ax = fig.add_axes([.233,bottom,.374,top-bottom])
    ax.set_xscale("asinh",linear_width=.32)
    ax.set(xlim=(-.10,40),ylim=(0,8),yticks=[])
    ax.set_xticks([0,.25,.5,1,2,4,8,16,32],["0","0.25","0.5","1","2","4","8","16","32"])
    ax.minorticks_off()
    ax.tick_params(labelsize=9,length=3)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True,lw=.5,color="#d8e2e3")
    ax.axvline(1,c=INK,lw=.95,ls=(0,(3,3)),zorder=0)
    rng = np.random.default_rng(6142)
    for i, ((sample,series,field), pair) in enumerate(groups):
        labels = MARKERS[series]
        rule(top-2*i*step)
        text(.043,top-(2*i+.79)*step," / ".join(labels),10,"bold")
        text(.043,top-(2*i+1.26)*step,f"Field {field}",9)
        for j,marker in enumerate(labels):
            k = 2*i + j
            y = top-(k+.5)*step
            color = [TEAL, RUST][j]
            rows = data[(data["sample"] == sample) & (data.series == series) &
                        (data.field == field) & (data.marker == marker)].sort_values("nucleus_id")
            raw = rows.corrected_mfi
            values = rows.relative_mfi.to_numpy()
            complete = rows[rows.complete_pair.eq(True)]
            assert np.array_equal(complete.nucleus_id, pair.index)
            assert np.allclose(complete.corrected_mfi, pair[["nucleus","perinuclear"][j]])
            assert np.allclose(rows.field_median_mfi, raw.median())
            assert np.allclose(values, raw/raw.median()) and raw.median() > 0
            assert values.min() > -.1 and values.max() < 40
            q05,q25,med,q75,q95 = np.quantile(values,[.05,.25,.50,.75,.95])
            stats = dict(whislo=q05,q1=q25,med=med,q3=q75,whishi=q95)
            ax.bxp([stats],positions=[7.67-k],widths=.27,capwidths=.19,orientation="horizontal",
                   manage_ticks=False,showfliers=False,patch_artist=True,
                   boxprops=dict(facecolor=color+"38",edgecolor=color,lw=1.1),
                   medianprops=dict(color=INK,lw=1.5),capprops=dict(color=color,lw=1.1),
                   whiskerprops=dict(color=color,lw=1.1))
            offset = 7.30-k+rng.uniform(-.135,.135,len(values))
            ax.scatter(values,offset,s=7.5,facecolor=color,edgecolor=color,lw=.1,alpha=.6,zorder=3)
            text(.179,y,marker,9.7,"bold",color)
            text(.658,y,f"{q25:.2f}–{q75:.2f}",9.6,align="center")
            text(.745,y,str(len(raw)),9.8,align="center")
            text(.822,y,f"{raw.median()/1000:.2f}",9.8,"bold",align="center")
            lo,hi = raw.quantile([.05,.95])/1000
            text(.921,y,f"{lo:.2f}–{hi:.2f}",9.8,align="center")
    rule(bottom)
    text(.043,.112,"C",10.2,"bold")
    text(.061,.112,"Boxes span the middle 50%. Caps mark the 5th and 95th percentiles. Each point represents one of 1,021 regions. We excluded saturated regions by marker.",9.5)
    text(.061,.08,"The axis compresses high intensities. The dashed line marks each field median (1). Values below zero fall below the estimated background.",9.5)
    text(.043,.043,"D",10.2,"bold")
    text(.061,.043,"Medians and percentiles use thousands of arbitrary units after background subtraction. Each marker includes all of its unsaturated regions.",9.5)
    return fig


if __name__ == "__main__":
    draw()
