"""Draw the leukemia results and the supplementary CNS analysis from checked tables."""
import sys

import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Circle, Wedge

from study_paths import FIG, OUT8
sys.path.insert(0, str(FIG.parent / "Fig5/scripts"))
from paper_panels import Page
from evidence import COHORT
import screen_panels
from blood_panels import text, data, context, WIDTH, axis_labels

BLUE, WINE, GREEN, RED = [COHORT[x] for x in ('ALL','CNS','Control','AML')]
BOUND, INSIDE = '#247ba0', '#c15332'
BLACK, RULE = '#000000', '#b3bfc5'
FONT = 'Liberation Sans'
SUPP = dict(A=(0,0,376,337), B=(376,0,1200,337), C=(0,337,1200,749),
            D=(0,749,600,1133), E=(600,749,1200,1133), F=(0,1133,600,1578),
            G=(600,1133,1200,1578), H=(0,1578,1200,1848))


class Plate(Page):
    W = 1200

    def __init__(self):
        super().__init__(7,1848,SUPP,supplementary=True)
        (self.folder/'provenance').mkdir(exist_ok=True,parents=True)
        mpl.rcParams.update({'font.family':FONT, 'text.color':BLACK,
                            'xtick.labelsize':11*self.SCALE,'ytick.labelsize':11*self.SCALE,
                            'axes.labelsize':11.8*self.SCALE, 'axes.labelcolor':BLACK})
        self.s = self.SCALE
        mpl.rcParams['axes.unicode_minus']=True

    def head(self, letter, title):
        x,y,r,_ = self.TILES[letter]
        self.panel(letter)
        self.label((x+r)/2+8,y+17,title,13.25,'bold','black','center')

    def segment(self,x,y,x2,y2,color=BLACK,width=1,style='-'):
        self.fig.add_artist(Line2D([x/self.W,x2/self.W],[1-y/self.H,1-y2/self.H],
                            transform=self.fig.transFigure,color=color,lw=width*self.s,
                            linestyle=style,solid_capstyle='butt'))

    def key(self,x,y,txt,col,mode='line',size=11.4):
        if mode=='line':
            self.segment(x,y,x+18,y,col,2.4)
            left=x+23
        else:
            self.fig.add_artist(Line2D([x/self.W],[1-y/self.H],marker=mode,
                                ms=7.3*self.s,markeredgewidth=0,markerfacecolor=col,
                                transform=self.fig.transFigure))
            left=x+9
        self.label(left,y,txt,size)

    def plot(self,x,y,w,h,grid=False):
        ax=self.axes(x,y,w,h)
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(length=3*self.s,pad=3*self.s,width=.72*self.s)
        ax.spines[:].set_linewidth(.65*self.s)
        if grid:
            ax.grid(axis='y',lw=.52*self.s,color='#DFE5E8')
        return ax

    def plain(self,x,y,w,h):
        ax=self.axes(x,y,w,h)
        ax.set_axis_off()
        return ax



SYMBOL = {'ALL':'D','AML':'^','Control':'o','CNS':'s'}


def site_diagram(f,x,y,reference):
    """The two diamonds denote motif positions, not measured contacts."""
    n = int(data('designs').set_index('design').loc[reference+' 20 kb','n_pairs'])
    ref = 'GM12878' if reference == 'GM12878' else 'Cortex'
    text(f,x+305,y+42,f'{n:,} matched CTCF pairs   ·   {ref} reference TADs',11.8)
    ax = f.plain(x+26,y+53,548,108)
    ax.set(xlim=(0,548),ylim=(108,0))
    # Signac LinkPlot uses a quadratic Bézier below a genomic baseline.
    # The arcs illustrate the two domains. Neither span nor width encodes a score.
    base, edge = 11, 220
    ax.axvspan(edge-16,edge+16,.43,.99,fc='#d9edf6',ec='none',zorder=-1)
    ax.vlines(edge,1,62,color=BLACK,linestyles=(0,(3,2)),lw=.85*f.s)
    ax.hlines(base,8,540,color=BLACK,lw=1.05*f.s)
    for end in (8,70,140,318,420,540):
        path = Path([(edge,base), ((edge+end)/2,base+88), (end,base)],
                    [Path.MOVETO, Path.CURVE3, Path.CURVE3])
        ax.add_patch(PathPatch(path,fill=False,ec=BLACK,lw=.93*f.s))
    for x0,desc,position,col in [(228,'Boundary site','≤20 kb from edge',BOUND),
                                 (386,'Interior site','≥100 kb from edge',INSIDE)]:
        ax.scatter(x0,base,marker='D',s=(10*f.s)**2,color=col,ec='white',lw=.75*f.s,zorder=5)
        ax.text(x0,74,desc,color=BLACK,ha='center',va='center',fontsize=11.8*f.s,fontweight='bold')
        ax.text(x0,92,position,ha='center',va='center',fontsize=11.3*f.s)
    for yy,title in [(74,'CTCF position'),(92,'Distance to edge')]:
        ax.text(10,yy,title,ha='left',va='center',fontsize=11.1*f.s,color=BLACK)


def primary(f,key,brain=False):
    x,y,_,bot=f.TILES[key]
    cohort = 'CNS' if brain else 'Blood / marrow'
    ref = 'Cortex' if brain else 'GM12878'
    mark,var = ('5hmC','h') if brain else ('5mC','m')
    f.head(key,f'{mark} at boundary and interior CTCF sites')
    if brain:
        site_diagram(f,x,y,ref)
        f.segment(x+26,y+159,x+574,y+159,RULE,.65)
        text(f,x+300,y+176,'This Study   ·   CNS tumors',12,'bold')
    else:
        pairs = data("designs").set_index("design").at["GM12878 20 kb","n_pairs"]
        text(f,x+303,y+42,f"This Study   ·   {pairs:,} matched CTCF pairs   ·   GM12878 domains",12)
        # The boundary diagram now shares the full-width last row with the subtype analysis.
        y -= 132
    d = data('by_person')
    d = d[(d.method=='Pooled')&(d.design==ref+' 20 kb')&(d.mark==mark)].dropna()
    tests = data('comparisons')
    test = tests[tests.primary&(tests.cohort==cohort)&(tests.mark==mark)].iloc[0]
    assert len(d)==test.n and test.holm_p<.05
    a=data('profiles')
    profiles=a[a.cohort==cohort]
    if brain:
        f.key(x+55,y+199,'Boundary',BOUND,size=11.2)
        f.key(x+169,y+199,'Interior',INSIDE,size=11.2)
    else:
        f.key(x+36,y+199,'Boundary ≤20 kb',BOUND,size=11.3)
        f.key(x+162,y+199,'Interior ≥100 kb',INSIDE,size=11.3)
    ax=f.plot(x+57,y+219,207,127,True)
    ax.axvspan(-100,100,color='#eaf0f2',zorder=-4)
    for tag,c in [('Interior',INSIDE),('Boundary',BOUND)]:
        sub=profiles[profiles.region==tag]
        xx=(sub.start+sub.end-1)/2
        v,e=sub[var],sub[var+'_se']
        ax.fill_between(xx,v-e,v+e,fc=c,alpha=.16,ec='none')
        ax.plot(xx,v,color=c,lw=1.65*f.s,marker='o' if tag=='Boundary' else 's',
                ms=4.3*f.s,mec='white',mew=.45*f.s)
    ax.set(xlim=(-425,425),xticks=[-400,-200,0,200,400],ylim=(0,4.3) if brain else (14,62),
           yticks=[0,1,2,3,4] if brain else [20,30,40,50,60],ylabel=mark+' (%)')
    text(f,x+161,y+380,'Distance to CTCF motif (bp)',11.2)
    for j,g in enumerate(['CNS'] if brain else ['Control','ALL','AML']):
        desc = {'CNS':'CNS tumors','Control':'Controls'}.get(g,g)
        f.key(x+([402] if brain else [323,433,514])[j],y+199,
              f'{desc} ({(d.group==g).sum()})',COHORT[g],SYMBOL[g],10.8)
    ax = f.plot(x+362,y+219,195,127)
    for r in d.itertuples():
        ax.plot([0,1],[r.boundary,r.interior],color=COHORT[r.group],lw=1.25*f.s,alpha=.86)
        ax.scatter([0,1],[r.boundary,r.interior],s=(6.4*f.s)**2,color=COHORT[r.group],
                   marker=SYMBOL[r.group],lw=.42*f.s,ec='white',zorder=3)
    ax.set(xlim=(-.31,1.31),ylim=(0,5.2) if brain else (20,45),ylabel=mark+' (%)')
    ax.set_xticks([0,1],['Boundary','Interior'])
    for xx,v in [(399,test.boundary),(519,test.interior)]:
        text(f,x+xx,y+380,f'{v:.2f}%',11.4,'bold')
    lower=int((d.difference<0).sum())
    prob = f'Holm P = {test.holm_p:.3f} *' if brain else f"q = {screen_panels.panel_q('Primary'):.5f} ***"
    text(f,x+302,y+404,f'{lower} of {len(d)} participants had lower {mark} near boundaries',14.7,'bold')
    text(f,x+302,y+426,f'Mean difference {test.difference:.2f} pp    ·    95% CI {test.low:.2f} to {test.high:.2f}    ·    {prob}'.replace('-','−'),11.5)


    if not brain:
        v = data('boundary_checks').query("study=='GSE280090' and method=='Pooled'").iloc[0]
        f.segment(x+26,y+447,x+574,y+447,RULE,.65)
        text(f,x+302,y+466,f'GSE280090   ·   lower boundary 5mC in {v.lower} of {v.n} leukemia profiles',
             12.6,'bold')
        assert screen_panels.panel_q('Public') < .001
        text(f,x+302,y+489,f'Mean difference {v.difference:.2f} pp    ·    95% CI {v.low:.2f} to {v.high:.2f}    ·    q < 0.001 ***'.replace('-','−'),11.5)


def profile_dots(f, ax, group, values, field, at, color, span, height, step=5.5):
    """Pool by diagnosis and retain a cohort symbol for each observation."""
    d = values[values.subtype.eq(group)].sort_values([field,'study','unit'])
    y = d[field].to_numpy()
    centers = []
    for i, value in enumerate(y):
        # Prefer a centered point. Move sideways only to avoid earlier points.
        options = [0] + [sign*j for j in range(1,5) for sign in (-1,1)]
        room = lambda dx: min([step] + [
            np.hypot((dx-old)*span/9, (value-y[q])*height/np.ptp(ax.get_ylim()))
            for q,old in enumerate(centers)])
        centers.append(max(options, key=room))
    xs = at + np.asarray(centers)*.086
    for source, shape in [('GSE280090','o'),('This Study','D')]:
        use = d.study.eq(source)
        ax.scatter(xs[use],y[use],c=color,s=(step*f.s)**2,marker=shape,
                   edgecolor='white',lw=.38*f.s,zorder=3)
    ax.hlines(y.mean(),at-.35,at+.35,lw=1.35*f.s,color='black',zorder=4)


def example_domain(f):
    """One AML-map domain with the two cohort estimates pooled by subtype."""
    from blood_panels import bar
    x,y,_,_=f.TILES['E']
    f.panel('E')
    f.gene_label(x+301,y+17,'','EBF1','   ·   Domain methylation in ALL and AML (chr5)',13.5,'black')
    tests = pd.read_table(FIG/'position_results/joint_loci.tsv').query("gene == 'EBF1'").set_index('mark')
    d = data('example_AML_methylation').query("gene == 'EBF1'")
    row = d.iloc[0]
    v = data('example_AML_contacts')
    lo,hi = v.bin1_hg19.min(),v.bin2_hg19.max()+50_000
    # Use the same DNA-by-DNA orientation as the aligned motif maps in C.
    # Map coordinates are native hg19. The label gives the lifted GRCh38 interval.
    from matplotlib.patches import Rectangle
    from matplotlib import patheffects
    left,w = x+43,193
    text(f,left+w/2,y+49,'AML reference Hi-C',12.0,'bold')
    text(f,left+w/2,y+67,'E-MTAB-13122   ·   n = 5',11.3)
    a = f.plain(left,y+83,w,w)
    screen_panels.contact_matrix(a,v,'bin1_hg19','bin2_hg19','median_log2_OE',lo,hi,50000,2.4)
    start,width=row.left_hg19,row.right_hg19-row.left_hg19
    border=Rectangle((start,start),width,width,fill=False,ec=BLACK,lw=1.22*f.s)
    border.set_path_effects([patheffects.withStroke(linewidth=2.8*f.s,foreground='white')])
    a.add_patch(border)
    text(f,left+w/2,y+292,'EBF1 domain (outlined)',11.7,'bold')
    text(f,left+w/2,y+309,f'{row.start/1e6:.3f}–{row.end/1e6:.3f} Mb  ·  GRCh38',11.1)
    bar(f,left+15,y+326,w-30,screen_panels.CONTACT,['Fewer','Expected','More'],11.05)
    f.key(x+332,y+47,'GSE280090',BLACK,'o',11.6)
    f.key(x+454,y+47,'This Study',BLACK,'D',11.6)
    for k,(mark,field,limits,ticks) in enumerate([
            ('5mC','m_pct',(49,103),[50,60,70,80,90]),
            ('5hmC','h_pct',(0,11.8),[0,2,4,6,8,10])]):
        start=x+277+169*k
        test=tests.loc[mark]
        text(f,start+66,y+74,mark+' (%)',12.4,'bold')
        ax=f.plot(start,y+87,132,195,True)
        ax.set_axisbelow(True)
        ax.set(xlim=(-.55,1.55),ylim=limits,yticks=ticks)
        ax.plot([0,0,1,1],[.858,.878,.878,.858],transform=ax.get_xaxis_transform(),
                color=BLACK,lw=.8*f.s)
        label = f'q = {test.q_BH:.4f}' if test.q_BH < .01 else f'q = {test.q_BH:.3f}'
        ax.text(.5,.944,label,fontsize=11.3*f.s,transform=ax.transAxes,ha='center',va='center',
                weight='bold' if test.q_BH<.05 else 'normal')
        for j,(group,color) in enumerate([('ALL',BLUE),('AML',RED)]):
            profile_dots(f, ax, group, d, field, j, color, 54,195,6.2)
        ax.tick_params(labelsize=11.2*f.s)
        ax.set_xticks([0,1],['ALL\n(18)','AML\n(28)'],fontsize=11.4*f.s)
        delta=f'{test.delta_pp:+.2f} pp'.replace('-','−')
        text(f,start+66,y+358,delta,13.2,'bold')
    text(f,x+427,y+337,'Adjusted ALL − AML',11.7)


def cns_reference(f,motifs):
    x,y,_,_=f.TILES['F']
    left,lo,hi=context(f,'F','PDGFRA',motifs)
    a=data('locus_means').query("locus=='PDGFRA'").sort_values('mid')
    ax=f.plot(left,y+341,WIDTH,56)
    ax.plot(a.mid,a.h,c=WINE,lw=1.42*f.s,marker='o',ms=2.5*f.s,mew=0)
    ax.set(xlim=(lo,hi),ylim=(0,10),yticks=[0,4,8])
    for r in data('domains').query("locus=='PDGFRA'").itertuples():
        if lo<r.end<hi:
            ax.axvline(r.end,color='#687984',lw=.75*f.s,ls=(0,(2,2)))
    axis_labels(ax,lo,hi,f)
    text(f,left-27,y+369,'5hmC\n(%)',11.1,align='right')
    text(f,left-30,y+410,'Mb',10.9,align='right')
    text(f,x+303,y+321,'This Study   ·   CNS tumor tissue',11.8,'bold')


def cns_profiles(f):
    x,y,_,_=f.TILES['H']
    f.head('H','CpG modification at CNS domain boundaries')
    d=data('combined_units').query("cohort=='CNS' and endpoint=='Genome' and mark=='Modified'")
    a=data('extension_tests').query("locus=='PDGFRA' and endpoint=='Genome' and mark=='Modified'")
    res=a[a.source=='Combined'].iloc[0]
    assert res.holm_p<.05 and len(d)==res.n
    ax=f.plot(x+75,y+68,732,155,True)
    ax.axhline(0,c='#444',ls='--',lw=.9*f.s)
    ix=0
    for i,(series,col) in enumerate([('This Study',WINE),('EPI2ME','#ab6f34'),
                                      ('GSE289246','#426e8b'),('GSE280038','#247c75')]):
        v=d.loc[d.study==series,'difference'].sort_values()
        xx=ix+np.arange(len(v))
        ax.vlines(xx,0,v,lw=1*f.s,color=col,alpha=.68)
        ax.scatter(xx,v,s=(4.1*f.s)**2,c=col,ec='none',zorder=4)
        f.key(x+91+[0,171,314,488][i],y+44,series+f' ({len(v)})',col,'s',size=11.4)
        ix+=len(v)+3
        if i<3:
            ax.axvline(ix-2,c=RULE,lw=.66*f.s)
    ax.set(xticks=[],xlim=(-1.6,ix-2),ylim=(-18,22),yticks=[-15,-10,-5,0,5,10,15,20],
           ylabel='Boundary − interior (pp)')
    text(f,x+448,y+247,'Individual tumor profiles, ordered by difference within each source',11.5)
    text(f,x+1007,y+80,f'{res.negative} of {res.n} profiles',16,'bold')
    text(f,x+1007,y+106,'had lower CpG modification',12.5)
    text(f,x+1007,y+125,'near TAD boundaries',12.5)
    text(f,x+1007,y+165,f'Mean difference {res.difference:.2f} pp'.replace('-','−'),12.6,'bold')
    text(f,x+1007,y+189,f'95% CI {res.low:.2f} to {res.high:.2f}'.replace('-','−'),11.9)
    text(f,x+1007,y+219,'Holm P < 0.001 ***',12.4,'bold')


def finish(fig):
    if '--preview' in sys.argv:
        fig.fig.savefig(FIG/'work'/(fig.stem+'_preview.png'),dpi=62)
    else:
        fig.save()


if __name__=='__main__':
    motifs=pd.read_table(OUT8/'motifs.tsv.gz')
    fig=Plate()
    screen_panels.overview(fig)
    screen_panels.contrasts(fig)
    screen_panels.contacts(fig)
    primary(fig,'D')
    example_domain(fig)
    cns_reference(fig,motifs)
    primary(fig,'G',brain=True)
    cns_profiles(fig)
    finish(fig)
