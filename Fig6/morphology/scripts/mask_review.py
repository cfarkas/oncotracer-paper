"""Review representative segmented objects at a common scale within each stain."""
from pathlib import Path
import sys

from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial.distance import cdist

DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DIR.parent / "scripts"))
from marrow_tiles import OUT, RAW, MASKS, source, projection, acquisition, checksum

INK = "#182027"
COLORS = {"Round":"#24608f", "Oval":"#18806e", "Irregular":"#975725"}
WIDTH, HEIGHT = 810, 1060


def example(ax, r, he_masks):
    """Preserve pixel values and indicate which contour the measurements describe."""
    if r.stain=="H&E":
        with Image.open(RAW/"HE_100x"/f"{r.field}.tif") as src:
            rgb = np.asarray(src)
        mask = he_masks[str(r.field)]==r.label
        x, y = [int(np.clip(round(v)-152,0,l-304)) for v,l in zip((r.x,r.y),rgb.shape[1::-1])]
        ax.imshow(rgb[y:y+304,x:x+304],interpolation="none")
        ax.contour(4*np.arange(409)+1.5-x,4*np.arange(272)+1.5-y,mask,
                   levels=[.5],colors=["#133451"],linewidths=.83)
        ax.set(xlim=(-.5,303.5),ylim=(303.5,-.5))
    else:
        path = source(r.series)
        meta = acquisition(path)
        image = projection(path,meta,r.field)
        with np.load(MASKS/f"{r.series}_{r.field:02d}.npz") as record:
            assert checksum(image)==record["projection"].item()
            mask = record["labels"]==r.label
        x,y=int(round(r.x)),int(round(r.y))
        area = np.s_[y-42:y+42,x-42:x+42]
        assert mask[area].sum()==mask.sum() and image[0][mask].max()<65535
        ax.imshow(image[0][area],cmap="gray",vmin=0,vmax=65535,interpolation="none")
        ax.contour(mask[area],levels=[.5],colors=["#46e1df"],linewidths=.8)
        ax.plot([.94-5/(meta["um_per_px"]*84),.94],[.07,.07],transform=ax.transAxes,
                linewidth=1.75,color="white",solid_capstyle="butt")
    ax.set_axis_off()


def ranking_check(geom):
    """Repeat selection after dropping each contributing field and refitting cutoffs."""
    def leaders(d):
        size = pd.cut(d.diameter, [-np.inf, *d.diameter.quantile([1/3,2/3]), np.inf],
                      labels=["Small", "Medium", "Large"])
        counts = d.groupby([size, "shape"], observed=True).size().sort_values(ascending=False)
        if counts.iloc[5] == counts.iloc[6]:
            return None
        return set(counts.index[:6])
    full = leaders(geom)
    assert full == set(geom.loc[geom.frequency_rank.le(6), ["size_group","shape"]].itertuples(index=False,name=None))
    fields = geom.groupby(["series","field"]).groups
    return sum(leaders(geom.drop(index))==full for index in fields.values()), len(fields)


def review(pdf, geom, cohorts, he_masks):
    stain = geom.stain.unique().item()
    he = stain=="H&E"
    title = "H&E objects at 100×" if he else "DAPI nuclei"
    fig = plt.figure(figsize=(WIDTH/72,HEIGHT/72))
    def text(x,y,s,size=12,weight="normal",color=INK,align="left"):
        fig.text(x/WIDTH,1-y/HEIGHT,s,ha=align,va="center",color=color,fontsize=size,weight=weight)
    def rule(y):
        fig.add_artist(Line2D([30/WIDTH,780/WIDTH],[1-y/HEIGHT]*2,lw=.7,c="#bcc9d1"))
    text(30,26,"LocalStudy6f449086d666035d    /    CULTURED MARROW CELLS",10,"bold","#3e546a")
    text(30,58,title,23,"bold")
    text(780,58,f"{len(geom)} eligible masks",16,"bold",align="right")
    info = ("49 fields examined. We excluded 117 edge objects, 26 repeat detections and 9 size outliers."
            if he else "64 tiles examined. We excluded 247 border masks, 108 size outliers and 183 saturated nuclei.")
    text(30,90,info,12)
    stable, fields = ranking_check(geom)
    text(30,111,f"The same six groups led in {stable} of {fields} field omissions after recalculating diameter cutoffs.",11.5,"bold")
    rule(132)
    for x,s in [(30,"Rank"),(80,"Size and shape"),(249,"Count"),(318,"Frequency"),(539,"Medoid"),(650,"Other fields")]:
        text(x,150,s,11,"bold")
    rule(167)
    f = geom[["diameter","aspect","solidity"]]
    z = (f-f.mean())/f.std()
    spots = geom.groupby(["series","field"]).size()
    for i,group in enumerate(cohorts.itertuples()):
        selected = geom.frequency_rank.eq(group.frequency_rank)
        members = geom.loc[selected].copy()
        pts = z.loc[selected]
        members["sum_distance"] = cdist(pts,pts).sum(axis=1)
        ranked = members.sort_values("sum_distance",kind="stable").drop_duplicates(["series","field"])
        assert len(ranked)==group.fields and ranked.iloc[0].medoid and group.n==len(members)
        mid = 210+85*i
        color = COLORS[group.shape]
        text(42,mid,str(i+1),13,"bold",color)
        text(80,mid-10,group.size_group+" "+group.shape.lower(),13,"bold")
        text(80,mid+11,f"{len(ranked)} fields",11,color="#43525d")
        text(270,mid,str(group.n),14,"bold",align="center")
        ax=fig.add_axes([318/WIDTH,1-(mid+10)/HEIGHT,138/WIDTH,20/HEIGHT])
        ax.set(xlim=(0,25),ylim=(0,1))
        ax.barh(.5,group.percent,height=.82,color=color)
        leftout=members.groupby(["series","field"]).size().reindex(spots.index,fill_value=0)
        pct=100*(len(members)-leftout)/(len(geom)-spots)
        low,high=pct.min(),pct.max()
        ax.plot([low,high],[.5,.5],"k-",lw=1.2)
        ax.vlines([low,high],.23,.77,color="black",lw=1)
        ax.set_axis_off()
        text(511,mid,f"{group.percent:.1f}%",12,"bold",color,"right")
        for j,r in enumerate(ranked.iloc[:3].itertuples()):
            ax=fig.add_axes([(527+j*88)/WIDTH,1-(mid+37)/HEIGHT,74/WIDTH,74/HEIGHT])
            example(ax,r,he_masks)
        if len(ranked)<3:
            text(741,mid-7,"Only two",10,align="center")
            text(741,mid+7,"fields",10,align="center")
        rule(mid+42)
    unit="pixels" if he else "µm"
    a=cohorts.iloc[0]
    text(30,966,f"Diameter cutoffs     {a.diameter_tertile1:.2f} and {a.diameter_tertile2:.2f} {unit}",12,"bold")
    text(30,989,"Diameters use within-stain thirds. Solidity below 0.90 defines irregular masks. Among other masks,",11)
    text(30,1006,"axis ratios above 1.30 define oval shapes. Black whiskers show the range after omitting one field at a time.",11)
    text(30,1033,("304-pixel crops. Outlines show objects, which can include fragments or clusters." if he else
                 "Bars indicate 5 µm. Nuclear shapes cannot be assigned to individual H&E objects."),11,"bold")
    pdf.savefig(fig,dpi=200)
    plt.close(fig)


if __name__=="__main__":
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42})
    table=pd.read_table(DIR/"results/segmentation_geometry.tsv")
    stats=pd.read_table(OUT/"marrow_morphology.tsv")
    path=DIR/"review/LocalStudy6f449086d666035d_mask_review.pdf"
    with PdfPages(path) as pdf, np.load(DIR/"results/he_masks.npz") as masks:
        for stain in ["H&E","DAPI"]:
            review(pdf,table[table.stain.eq(stain)],stats[stats.stain.eq(stain)],masks)
    print(path)
