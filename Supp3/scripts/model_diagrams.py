"""Vector diagrams of blood deconvolution. Coordinates are page points from the upper left."""
import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle
from matplotlib.colors import to_rgb
from input_workflow import label
from benchmark_figures import ACRONYMS

INK = "#101417"
BLUE, ORANGE, VIOLET = "#1261aa", "#c05811", "#7032a1"
ICE, PEACH, LILAC = "#e4f0fa", "#fbe6d6", "#f0e9f6"
TINT = [ICE, PEACH, LILAC]
HUE = [BLUE, ORANGE, VIOLET]
REFERENCES = ["https://www.embedded.com/understanding-convolutional-neural-networks/",
              "https://www.nature.com/articles/s41567-019-0648-8/figures/1"]


def center(ax,x,y,s,size=9,color=INK,bold=False,gid=None):
    return label(ax,x,y,s,size,align="center",weight="bold" if bold else "normal",color=color,gid=gid)


def arrow(ax,x,y,u,v,scale=7,color=INK,width=1.05):
    ax.annotate("",xy=(u,v),xytext=(x,y),arrowprops=dict(arrowstyle="-|>",shrinkA=0,shrinkB=0,
                color=color,lw=width,mutation_scale=scale),zorder=3)


def sheet(ax,x,y,w,h,tilt,fill,edge,grid=None,gid=None):
    """Projected layer, with optional data cells. (x,y) is the left-edge midpoint."""
    def corners(a,b,c,d):
        return [(x+w*u,y+h*(v-.5)-tilt*u) for u,v in ((a,b),(c,b),(c,d),(a,d))]
    if grid is not None:
        r,n=grid.shape
        tint=np.array(to_rgb(fill))
        for i,j in np.ndindex(r,n):
            shade=1-(1-tint)*float(grid[i,j])
            ax.add_patch(Polygon(corners(j/n,i/r,(j+1)/n,(i+1)/r),fc=shade,ec="white",lw=.22))
    layer=Polygon(corners(0,0,1,1),fc=fill if grid is None else "none",ec=edge,lw=.75)
    if gid: layer.set_gid(gid)
    ax.add_patch(layer)


def mesh(ax,xs,counts,cy,spacing,radius,colors):
    """Show a representative subset of nodes. Numeric labels give the full layer sizes."""
    layers=[cy+spacing*(np.arange(n)-(n-1)/2) for n in counts]
    for i,(left,right) in enumerate(zip(layers,layers[1:])):
        for a in left:
            for b in right:
                ax.plot(xs[i:i+2],[a,b],lw=.44,c="#374049",alpha=.70,zorder=1.7)
    for x,ys,col in zip(xs,layers,colors):
        for y in ys:
            ax.add_patch(Circle((x,y),radius,facecolor=col,edgecolor="#152638",lw=.62,zorder=2.3))


def profiles(ax,x,y,ref,w=41,h=41):
    for j,shade in enumerate(("#bad4f2","#86b0e3")):
        sheet(ax,x+8*j,y-j*2,w,h,15,shade,"#315589")
    sheet(ax,x+16,y-4,w,h,15,"#225cb4","#254f84",ref)


def output_hist(ax,x,y,pred,key):
    # The y axis spans 0–100% identically in the two component distributions.
    baseline=y+19
    ax.plot([x,x+61],[baseline]*2,lw=.9,c="black")
    for i,p in enumerate(pred):
        bar=Rectangle((x+1+3.5*i,baseline-47*p),2.8,47*p,ec="black",lw=min(.48,10*p),fc=VIOLET)
        bar.set_gid(f"allocation-{key}-{i}")
        ax.add_patch(bar)


def reference_row(ax, d, art):
    """Separate the source of methylation values from the source of sequencing depth."""
    for x, title, color in [(10, "Sorted blood cells", BLUE), (233, "Nanopore coverage", ORANGE),
                            (396, "Simulated blood DNA mixtures", BLUE)]:
        label(ax, x, 34, title, 10.8, weight="bold", color=color)

    profiles(ax, 10, 80, art["ref"], 35, 38)
    label(ax, 68, 51, f"{d['profiles']} methylation profiles", 9.2, weight="bold", gid="blood-reference-count")
    label(ax, 68, 66, f"{d['blood_types']} blood cell types · {d['studies']} studies", 8.9, gid="blood-reference-scope")
    label(ax, 68, 82, f"{d['groups']} groups for train/test splits", 8.7, gid="blood-reference-groups")
    label(ax, 68, 96, f"{d['donor_groups']} donor groups + {d['study_blocks']} whole studies", 8.6, gid="blood-split-units")
    center(ax, 219, 74, "+", 18)

    sheet(ax, 233, 79, 49, 33, 11, "#e47626", "#a34d15", art["masks"], "observed-maps")
    label(ax, 289, 56, f"{d['coverage_masks']} clinical maps", 9, weight="bold", gid="coverage-pattern-count")
    label(ax, 289, 73, "Covered CpGs", 8.9)
    label(ax, 289, 88, "and read depth", 8.9)
    arrow(ax, 362, 74, 386, 74, 10, width=1.4)

    label(ax, 396, 51, "Each cell type contributes a known fraction of the DNA", 8.8, gid="mixture-input")
    for i, color in enumerate(["#6e9bda", "#8cb2e3", "#4576c4"]):
        sheet(ax, 396 + 12*i, 90 - 3*i, 32, 27, 10, color, "#274d89")
    for y, value, name in [(68, d["training_mixtures"], "ED training"),
                           (83, d["validation_mixtures"], "ED inner validation")]:
        label(ax, 466, y, f"{value:,} mixtures", 9, weight="bold")
        label(ax, 548, y, name, 8.9)
    label(ax, 466, 98, f"{d['regions']:,} genomic regions in the final fit", 8.8)


def encoder(ax,art):
    center(ax,64,128,"Regional inputs",9.5,BLUE,True)
    center(ax,208,128,"Encoder–decoder (ED)",9.5,ORANGE,True)
    center(ax,340,128,f"{art['types']} fractions",9.5,BLUE,True)
    for i,shade in enumerate(["#4674bc","#6b96d5","#315eaa"]):
        sheet(ax,22+i*19,175-i*2,45,36,18,shade,"#244779",gid=f"ed-input-{i}")
    center(ax,64,206,"Methylation, mask",8.7)
    center(ax,64,217,"and coverage",8.7)
    arrow(ax,107,164,139,164)
    for k in range(-1,2):
        ax.add_patch(Circle((122,164+7*k),2.42,ec=INK,fc=BLUE if k else "white",lw=.76,zorder=3.2))
    center(ax,122,186,"Gate",8.1)
    mesh(ax,[148,185,222],[7,5,3],164,8.25,3.34,["#ef883b","#ef883b","#ef883b"])
    for i,(x,n) in enumerate(zip((148,185,222),art["encoder_units"])):
        center(ax,x,201,str(n),8.9,INK,True,gid=f"ed-units-{i}")
    center(ax,185,215,"Dense layers",8.4)
    # Separate heads predict parent fractions and conditional subtype fractions.
    for y,txt in [(149,f"{art['parent_groups']} lineages"),(180,"Subtypes")]:
        ax.plot([227,235,238],[164,y,y],color=INK,lw=1)
        ax.add_patch(Rectangle((238,y-8),46,16,ec=INK,fc="white",lw=.9))
        center(ax,261,y,txt,8.5)
        ax.plot([284,287,294],[y,y,164],color=INK,lw=1)
    ax.add_patch(Circle((294,164),6.5,fc="white",ec=INK,lw=.9,zorder=2.1))
    center(ax,294,164,"×",11,INK,True)
    arrow(ax,301,164,308,164)
    output_hist(ax,311,163,art["predictions"]["encoder_decoder"],"encoder_decoder")
    center(ax,341,200,"ED",9.3,VIOLET,True)


def bayesian(ax,art):
    center(ax,64,237,"CpG counts",9.5,BLUE,True)
    center(ax,208,237,"Bayesian read mixture (BRM)",9.4,ORANGE,True)
    counts=art["counts"]
    for i,(m,n) in enumerate(zip(counts["meth"][:3],counts["calls"][:3])):
        y=255+i*15
        label(ax,34,y,f"{m}/{n}",8.5,align="right",gid=f"read-count-{i}")
        ax.plot([40,40+2.8*(n-1)],[y,y],c=INK,lw=.5)
        for j in range(n):
            ax.add_patch(Circle((40+2.8*j,y),1.16,fc=BLUE if j<m else "white",ec=BLUE,lw=.5,zorder=2.1))
    center(ax,64,305,"Modified / total",8.7)
    arrow(ax,115,270,134,270)
    sheet(ax,141,276,50,34,11,"#d05e0a","#994609",art["ref"],"read-reference")
    center(ax,166,305,"Reference",8.7)
    arrow(ax,198,270,222,270)
    # Iterate the read likelihood fit until the mixture weights stabilize.
    u=np.linspace(.42,np.pi*2-.45,70)
    ax.plot(251+22*np.cos(u),270+20*np.sin(u),c=INK,lw=1.05)
    arrow(ax,269.5,259.1,273.4,268.7,8.8)
    center(ax,251,270,"Fit",9.7,INK,True)
    center(ax,251,305,"Beta-binomial",8.7)
    arrow(ax,279,270,307,270)
    output_hist(ax,311,268,art["predictions"]["BRM"],"BRM")
    center(ax,341,305,"BRM",9.3,VIOLET,True)


def mixture(ax,d,example):
    """All four bars use one archived mixture, including both EB50 components."""
    center(ax,513,128,"Held-out mixture · GSE184269",10,VIOLET,True)
    for col,name,y in [("known","Known",151),("encoder_decoder","ED",176),
                       ("estimated","EB50",202),("BRM","BRM",228)]:
        label(ax,476,y,name,9.4,weight="bold" if name=="EB50" else "normal",
              align="right",color=VIOLET if name=="EB50" else INK,gid="final-blood" if col=="estimated" else None)
        left=487
        for j,g in enumerate(example["groups"]):
            w=648*.220*g[col]
            if w>0:
                tile=Rectangle((left,y-7.5),w,15,facecolor=g["color"],ec="black",lw=min(.85,.22*w))
                tile.set_gid(f"mixture-{col}-{j}")
                ax.add_patch(tile)
                if j==0:
                    center(ax,left+.5*w,y,f"{100*g[col]:.1f}%",8.5,"white",True,gid="cd8-"+col)
                left+=w
    # Each component contributes half of the estimate for every cell type.
    for y0,y1 in [(163,176),(267,228)]:
        ax.plot([376,393,393,417],[y0,y0,y1,y1],c=INK,lw=1.05)
        arrow(ax,417,y1,447,y1,6.8)
        ax.plot([417,417],[y1,202],c=INK,lw=1.05)
        ax.add_patch(Circle((417,y1),1.65,fc=INK,ec="none",zorder=3.1))
    ax.add_patch(Rectangle((402,194),30,16,ec=INK,fc="white",lw=1,zorder=2.1))
    center(ax,417,202,"Mean",8.3,INK,True)
    arrow(ax,432,202,450,202,7.5)
    formula=" + ".join(f"{w:.0%} {ACRONYMS[m]}" for m,w in d["weights"].items())
    center(ax,517,247,formula,9.4,VIOLET,True,"workflow-blood-choice")
    for j,g in enumerate(example["groups"]):
        x=407+(j%2)*111
        y=265+15*(j//2)
        ax.add_patch(Rectangle((x,y-3.25),8,6.5,fc=g["color"],ec="none"))
        label(ax,x+13,y,g["label"],8.8,gid=f"mixture-group-{j}")
    center(ax,516,305,f"Fraction error   {example['error_pp']:.2f} pp",9.4,INK,True,"mixture-example-error")


def design(ax,d,example,art):
    reference_row(ax,d,art)
    for i,(x,w,shade) in enumerate([(6,115,ICE),(121,175,PEACH),(296,89,ICE),(385,257,LILAC)]):
        band=Rectangle((x,114),w,205,fc=shade,ec="none",zorder=0)
        band.set_gid(f"stage-{i}")
        ax.add_patch(band)
    encoder(ax,art)
    bayesian(ax,art)
    mixture(ax,d,example)


def training_schemes(ax,art,y):
    """The three training objectives are distinct. EB50 has no optimization epochs."""
    lefts = [6, 348, 495]
    widths = [342,147,147]
    methods=["encoder_decoder","bulk_vae","blood_region_transformer"]
    titles=["ED · Encoder–decoder","bVAE · Variational autoencoder","XAttn · Cross-attention"]
    for x,w,shade,c,m,t in zip(lefts,widths,TINT,HUE,methods,titles):
        ax.add_patch(Rectangle((x,y),w,71,fc=shade,ec="none",zorder=0))
        center(ax,x+w/2,y+10,t,9.2,c,True,"curve-heading-"+m)
    cy=y+37
    # The decoder reconstructs observed methylation from the mixture and a low-rank residual.
    output_hist(ax,19,cy-7,art["predictions"]["encoder_decoder"],"decoder")
    center(ax,48,y+61,"Fractions",8.6)
    center(ax,93,cy,"×",14,INK,True)
    sheet(ax,107,cy+5,36,23,10,BLUE,"#26558c",art["ref"])
    center(ax,125,y+61,"Reference",8.6)
    center(ax,160,cy,"+",13,INK,True)
    mesh(ax,[179,202,225],[5,2,5],cy,5.6,2.0,["#4f82c8",VIOLET,"#4f82c8"])
    center(ax,202,y+61,"Correction",8.6)
    arrow(ax,238,cy,258,cy)
    # Symbolic decoder output, not another estimated methylation dataset.
    for i in range(3):
        sheet(ax,268+10*i,cy+4-i,32,20,8,["#91b9e6","#648fd3","#3e6db4"][i],"#2a5391")
    center(ax,293,y+61,"Reconstruction",8.6)

    # The bVAE uses a logistic-normal latent composition.
    mesh(ax,[362,383,404],[6,5,4],cy,5.0,2.0,["#497abe","#ef873b","#ef873b"])
    for x,t in [(362,"38"),(383,"64"),(404,"48")]:
        center(ax,x,y+61,t,8.5)
    arrow(ax,411,cy,422,cy,6)
    grid=np.linspace(-3.1,3.1,55)
    ax.fill_between(440+4.6*grid,cy+10,cy+10-22*np.exp(-grid**2/2),lw=.8,ec=VIOLET,fc="#c9a9e5")
    center(ax,440,y+61,"Latent",8.5)
    arrow(ax,457,cy,467,cy,6)
    for j in range(5):
        ax.add_patch(Circle((476,cy+6*(j-2)),2.2,fc=VIOLET,ec=INK,lw=.5))
    center(ax,476,y+61,"17",8.5)

    # Four parallel attention heads connect cell-type queries to observed regions.
    center(ax,516,y+61,"Queries",8.5)
    center(ax,567,y+61,f"{art['attention_heads']} heads",8.5)
    center(ax,617,y+61,"Types",8.5)
    for i in range(4):
        h=cy-10.5+7*i
        ax.add_patch(Rectangle((508,h-2.5),15,5,ec="#244779",fc="#4b79c0",lw=.5))
        ax.add_patch(Rectangle((610,h-2.5),14,5,ec="#51237d",fc=VIOLET,lw=.5))
        ax.plot([523,545],[h,cy],c=INK,lw=.62)
        ax.plot([593,610],[cy,h],c=INK,lw=.62)
    for i in range(art["attention_heads"]):
        sheet(ax,544+9*i,cy+6-i,21,21,8,["#9abadd","#6c9adb","#497abd","#285299"][i],
              "#203e71",gid=f"attention-head-{i}")
