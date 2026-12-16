"""Draw the fine CNS reference panel from its checked clinical projection table."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.patches import Rectangle
from matplotlib.transforms import Affine2D
from common import ROOT, load_json, read_tsv, sha

BASE=ROOT/'cns_fine'
# Zhou's level-two states. Roman numerals are not substituted for the atlas's layer numbers.
GROUPS={
    'Glial': [('c31-b0','Astrocyte'),('c14-b2','OPC'),('c14-b0','Oligo 1'),('c14-b1','Oligo 2'),('c14-b3','Oligo 3'),('c14-b4','Oligo 4')],
    'Other CNS': [('c0-b16','Microglia'),('c3-b13','Endothelium'),('c12-b7','Pericyte'),('c19-b3','Leptomeningeal fibro.')],
    'Excitatory neurons': [('c10-b0','L2/3 IT 1'),('c10-b1','L2/3 IT 2'),('c10-b5','L2/3 IT 3'),('c10-b3','L2/3 IT 4'),('c10-b12','L2/3 IT 5'),
                           ('c10-b6','L4 IT'),('c10-b4','L5 IT 1'),('c10-b8','L5 IT 2'),('c10-b13','L5 ET'),('c10-b2','L6 IT'),
                           ('c10-b7','L6 CT'),('c10-b9','L6b'),('c10-b10','Claustrum'),('c10-b11','Near-projecting')],
    'Inhibitory neurons': [('c16-b0','SNCG 1'),('c16-b13','SNCG 2'),('c16-b1','VIP 1'),('c16-b8','VIP 2'),('c16-b10','VIP 3'),
                          ('c16-b7','LAMP5 1'),('c16-b9','LAMP5 2'),('c16-b11','LAMP5 LHX6'),('c16-b5','SST 1'),('c16-b3','SST 2'),
                          ('c16-b6','SST 3'),('c16-b4','PVALB basket 1'),('c16-b2','PVALB basket 2'),('c16-b12','PVALB chandelier')]
}
HEIGHT=27.2
EXTRA=HEIGHT-22


def extra_row_height(sample_count):
    return max(0, sample_count - 7) * 2.04 / 7


def upper_bounds(bounds, bottom_inches=0, row_extension=0):
    x,y,w,h=bounds
    height = HEIGHT + bottom_inches + row_extension
    return [x,(bottom_inches+row_extension+EXTRA+22*y)/height,w,22*h/height]


def verified_rows(sources):
    report=load_json(BASE/'validation.json')
    for item in [report[k] for k in ('source','script','native_extractor','atlas','taxonomy','policy','table')]+report['extractions']:
        if sha(item['path'])!=item['sha256']:
            raise ValueError('CNS fine analysis needs rebuilding: '+item['path'])
    if Path(report['source']['path'])!=sources['library_inventory'] or report['status']!='passed':
        raise ValueError('CNS fine analysis uses a different publication inventory')
    rows=read_tsv(BASE/'source_data/clinical_projections.tsv')
    expected={c for cells in GROUPS.values() for c,_ in cells}
    samples={r['sample']:r.get('analysis_modbam',r['bam']) for r in read_tsv(sources['library_inventory']) if r['domain']=='CNS'}
    if len(rows)!=len(expected)*len(samples) or {(r['sample'],r['subtype']) for r in rows}!={(s,c) for s in samples for c in expected}:
        raise ValueError('Missing or duplicated CNS reference states')
    if any(r['analysis_modbam']!=samples[r['sample']] for r in rows):
        raise ValueError('CNS projection references a different analysis BAM')
    return rows


def fraction_palette():
    turbo=plt.get_cmap('turbo')
    return LinearSegmentedColormap.from_list('turbo_pale_zero',
        [(0.,'#fbfbff'),(.10,'#bbd1fb'),(.26,turbo(.17)),(.44,turbo(.32)),
         (.60,turbo(.53)),(.80,turbo(.73)),(1.,turbo(.93))],N=1024)


def percentage_ink(fill):
    # Choose the higher-contrast text color using relative sRGB luminance.
    linear=[v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4 for v in fill[:3]]
    luminance=sum(v*w for v,w in zip(linear,(.2126,.7152,.0722)))
    return 'black' if (luminance+.05)/.05 >= 1.05/(luminance+.05) else 'white'


def draw(fig,samples,rows,title_size,method_label="NNLS",bottom_inches=0):
    # Preserve physical positions, type sizes and t-SNE geometry of panels A–E.
    axes=list(fig.axes)
    texts=list(fig.texts)
    row_extension=extra_row_height(len(samples))
    height = HEIGHT + bottom_inches + row_extension
    offset = EXTRA + bottom_inches + row_extension
    fig.set_size_inches(fig.get_figwidth(), height)
    transform=Affine2D().scale(1,22/height).translate(0,offset/height)+fig.transFigure
    for artist in fig.artists:
        if artist.get_transform()==fig.transFigure:
            artist.set_transform(transform)
    for ax in axes:
        ax.set_position(upper_bounds(ax.get_position().bounds,bottom_inches,row_extension))
    for t in texts:
        x,y=t.get_position()
        t.set_position((x,(offset+22*y)/height))
    fig.text(.035,(bottom_inches+row_extension+4.95)/height,'F  Fine CNS cell-type projections · '+method_label,fontsize=title_size,fontweight='bold',va='top')
    cmap=fraction_palette()
    norm=PowerNorm(.55,vmin=0,vmax=100)
    ax=fig.add_axes([.105,(bottom_inches+1.62)/height,.87,(2.04+row_extension)/height])
    states=[v for block in GROUPS.values() for v in block]
    by={(r['sample'],r['subtype']):r for r in rows}
    for i,s in enumerate(samples):
        for j,(code,_) in enumerate(states):
            r=by[s,code]
            ok=r['assessable']=='True'
            percent=100*float(r['fraction']) if ok else None
            color=cmap(norm(percent)) if ok else '#D5DBDF'
            patch=Rectangle((j-.5,i-.5),1,1,facecolor=color,edgecolor='white',linewidth=.42)
            patch.set_gid(f'cns-subtype-{s}-{code}')
            ax.add_patch(patch)
            if ok:
                label='<0.1%' if 0<percent<.1 else f'{percent:.1f}'.removesuffix('.0')+'%'
                ax.text(j,i+.06,label,ha='center',va='center',fontsize=(9.5 if len(label) >= 5 else 10.5) if percent else 9,
                        fontweight='bold' if percent else 'normal',
                        color=percentage_ink(color) if percent else '#67707b').set_gid(f'cns-percent-{s}-{code}')
                if r['numerically_stable']!='True':
                    flag=ax.plot(j+.39,i-.39,'o',markersize=2.7,mfc='black',mec='white',mew=.38)[0]
                    flag.set_gid(f'cns-flag-{s}-{code}')
        if by[s,states[0][0]]['assessable']!='True':
            ax.text((len(states)-1)/2,i,'Insufficient coverage',fontsize=11,ha='center',va='center',
                    bbox=dict(facecolor='#D5DBDF',edgecolor='none',pad=1.2))
    ax.set_xlim(-.5,len(states)-.5)
    ax.set_ylim(len(samples)-.5,-.5)
    ax.set_xticks(range(len(states)),[x[1] for x in states],rotation=55,ha='right',rotation_mode='anchor',fontsize=11)
    ax.set_yticks(range(len(samples)),samples,fontsize=12)
    ax.tick_params(axis='both',length=0,pad=5)
    for spine in ax.spines.values():spine.set_visible(False)
    start=0
    for name,block in GROUPS.items():
        if start:ax.axvline(start-.5,color='white',lw=2.3)
        ax.text(start+(len(block)-1)/2,1.07,name,transform=ax.get_xaxis_transform(),ha='center',va='bottom',fontsize=13,fontweight='bold')
        start+=len(block)
    fig.text(.734,(bottom_inches+row_extension+4.89)/height,'Conditional reference DNA (%)',fontsize=13,va='top')
    cax=fig.add_axes([.735,(bottom_inches+row_extension+4.46)/height,.240,.135/height])
    cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal',ticks=[0,1,5,10,25,50,75,100])
    cb.ax.tick_params(labelsize=10,length=3)
    return list(ax.get_position().bounds)
