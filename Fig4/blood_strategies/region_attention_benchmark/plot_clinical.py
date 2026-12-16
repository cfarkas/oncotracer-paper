"""Compare the three blood estimates using the exact samples and NNLS dots in Figure 4C."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FIG4 = ROOT.parents[1]
RESULTS = ROOT / "results"
EB = "encoder_BRM_consensus"
XATTN = "blood_region_transformer"
NNLS = "NNLS_incumbent"


def render():
    clinical = pd.read_csv(RESULTS / "clinical_fractions.tsv", sep="\t")
    sample_order = json.loads((FIG4 / "provenance/rendering.json").read_text())["sample_order"]
    samples = [s for s in sample_order if s in set(clinical["sample"])]
    classes = clinical.sort_values(["broad_lineage","cell_type"]).cell_type.drop_duplicates().tolist()
    assert len(samples) == 16 and len(classes) == 17
    assert not clinical.duplicated(["sample","cell_type"]).any()
    x = np.arange(1,len(samples)+1)
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8, "pdf.fonttype":42})
    fig, axes = plt.subplots(6,3,figsize=(11.7,10.6),sharex=True,sharey=True)
    fig.subplots_adjust(left=.060, right=.981, bottom=.14, top=.875, wspace=.22, hspace=.60)
    for ax, cell in zip(axes.flat,classes):
        group=clinical[clinical.cell_type.eq(cell)].set_index("sample").loc[samples]
        assert np.isfinite(group[[EB,XATTN,NNLS]]).all().all()
        ax.bar(x,100*group[EB],color="#86c5bc",width=.72,zorder=2)
        ax.scatter(x,100*group[XATTN],facecolors="white",edgecolors="#c25921",marker="D",s=18,linewidths=1,zorder=3,clip_on=False)
        ax.scatter(x,100*group[NNLS],c="#17191d",s=10,linewidths=0,zorder=4,clip_on=False)
        ax.set_title(cell,loc="left",fontsize=9,fontweight="bold",pad=2)
        ax.set(xlim=(.35,16.65),ylim=(-3,102),xticks=[1,4,8,12,16],yticks=[0,50,100])
        ax.tick_params(length=2,labelsize=7, pad=2)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color="#dee4e3",lw=.45)
    axes[4,2].tick_params(labelbottom=True)
    axes.flat[-1].set_visible(False)
    fig.text(.06,.965,"Blood reference fractions across 16 clinical libraries",weight="bold",size=18)
    fig.text(.06,.939,"Same 17 cell types and original NNLS estimates as Figure 4C. Each panel uses the same 0–100% scale.",size=10)
    handles=[Patch(color="#86c5bc",label="EB50 consensus"),Line2D([],[],marker="D",linestyle="None",markerfacecolor="white",markeredgecolor="#c25921",label="Regional transformer"),
             Line2D([],[],marker="o",color="#17191d",markersize=4,linestyle="None",label="Original NNLS · Figure 4C dots")]
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.055,.927),ncol=3,frameon=False,fontsize=9)
    fig.text(.011,.53,"Blood-reference DNA fraction (%)",rotation=90,va="center",fontsize=10)
    fig.text(.06,.096,"Library order",fontsize=9,fontweight="bold")
    for start in (0,8):
        fig.text(.06,.073-start*.003,"     ".join(f"{i+1}  {samples[i]}" for i in range(start,start+8)),fontsize=8)
    fig.text(.06,.015,"The clinical libraries have no measured cell fractions. Benchmark error and detection use mixtures with known composition.",fontsize=8,color="#4b5958")
    for ext in ("pdf","png"):
        fig.savefig(RESULTS / ("Figure_4C_NNLS_comparison."+ext),dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    render()
