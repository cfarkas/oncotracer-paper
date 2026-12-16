#!/usr/bin/env python3
"""Render the current H&E/VUS figure and an evidence-focused variant review."""
import json,math,textwrap
from collections import Counter
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Patch
from matplotlib.backends.backend_pdf import PdfPages
from common import *

DARK='#203440';BLUE='#347da4';GRAY='#b5c0c6';INK='#263540'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':INK,'axes.labelcolor':INK,
    'axes.edgecolor':'#71818a','xtick.color':INK,'ytick.color':INK,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})

def panel(fig,letter,title,x,y):
    fig.text(x,y,letter,fontsize=18,fontweight='bold',va='baseline')
    fig.text(x+.025,y,title,fontsize=12,fontweight='bold',va='baseline')

def af_text(r):
    # A missing population frequency is distinct from an observed zero when assessing variants.
    v=number(r['population_AF_max'])
    return 'NA' if v is None else f'{v*100:.3g}%'

def clean(s):return s.replace('_',' ').replace('|','; ')

def figure(cases,counts,review,summary):
    from matplotlib.text import Text
    from matplotlib.colors import to_rgba
    from matplotlib.transforms import Bbox
    # Match the current Fig1/2 palette and typography; all scientific inputs are reused.
    palette={'Follicular / small B-cell':'#53821B','Hodgkin':'#CC538B','Large B-cell':'#198A98','Mantle cell':'#EB7947'}
    evidence_colors={'Limited / ambiguous':'#3572A5','Imputation-supported only':'#AF4F80','Caller-supported':'#000000'}
    style={'canvas_inches':[14.6,20.35],'png_dpi':400,'case_label_pt':12.5,'diagnosis_label_pt':11.3,
        'tick_label_pt':11.5,'value_label_pt':11.5,'table_label_pt':11.5,'panel_title_pt':16,
        'group_title_pt':13,'text_color':'#000000','numeric_weight':'bold',
        'pathology_colors':palette,'evidence_colors':evidence_colors,'scale_bar_color':'#000000',
        'scale_bar_backing':'white, fitted to bar and label', 'scale_backing_padding_pt':1.2, 'histology_column_gap_inches':.24, 'histology_row_pitch_inches':3.35,'explanatory_annotations':'legends/Figure_3_legend.txt',
        'references':['Fig1/scripts/lib/figure_style.py','Fig2/scripts/fig2.py']}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11.5,'text.color':'black','axes.labelcolor':'black',
        'axes.edgecolor':'black','xtick.color':'black','ytick.color':'black','axes.linewidth':1.05,
        'axes.titlesize':16,'axes.titleweight':'bold','axes.labelsize':12,
        'xtick.major.width':1.05,'ytick.major.width':1.05,'xtick.major.size':4.5,'ytick.major.size':4.5})
    fw,fh=style['canvas_inches'];fig=plt.figure(figsize=(fw,fh),facecolor='white')
    x_offset=0;y_offset=4.73
    def axes(x,y,w,h):return fig.add_axes([(x+x_offset)/fw,(y+y_offset)/fh,w/fw,h/fh])
    def text_at(x,y,text,**kwargs):return fig.text((x+x_offset)/fw,(y+y_offset)/fh,text,color='black',**kwargs)
    def title(letter,name,x,y):
        text_at(x,y,letter,fontsize=21,weight='bold')
        text_at(x+.31,y,name,fontsize=16,weight='bold')
    title('A','Matched lymphoma histology',.30,15.18)
    # A: compact six-column gallery, grouped by reported lymphoma family.
    cm={r['sample']:r for r in cases}
    top=[c for family in ['Follicular / small B-cell','Hodgkin','Mantle cell'] for c in cases if c['pathology_family']==family]
    large=[c for c in cases if c['pathology_family']=='Large B-cell']
    gallery=[top,large[:6],large[6:]];display_cases=[c for row in gallery for c in row]
    gap=.24;width=(14.0-5*gap)/6;pitch=width+gap;image_tops=[13.85,10.50,7.15]
    compact={'LocalLocalabbe25ecfa046792':'Follicular, grade 2','LocalLocal1408b35a27a1ea6f':'Compatible with follicular',
        'LocalLocal24724edb23382f79':'Lymphocyte-rich','LocalLocal246e24cd8654f996':'Nodular sclerosis','LocalLocal0051292cb15611af':'Subtype unspecified',
        'LocalLocala3e292b5f0fa130a':'Mediastinal /\nhigh-grade B-cell'}
    label_artists=[];scale_items=[]
    def group_header(label,family,x,w,top):
        label_artists.append(text_at(x,top+.90,label,fontsize=13,weight='bold'))
        fig.add_artist(plt.Line2D([x/fw,(x+w)/fw],[(top+.76+y_offset)/fh]*2,transform=fig.transFigure,color=palette[family],lw=2.6,solid_capstyle='butt'))
    group_header('Follicular / small B-cell','Follicular / small B-cell',.30,width*2+gap,image_tops[0])
    group_header('Hodgkin lymphoma','Hodgkin',.30+2*pitch,width*3+2*gap,image_tops[0])
    group_header('Mantle cell','Mantle cell',.30+5*pitch,width,image_tops[0])
    for rownum,row in enumerate(gallery):
        left=.30 if rownum<2 else .30+pitch/2
        top_y=image_tops[rownum]
        if rownum:group_header('Large B-cell lymphoma' if rownum==1 else 'Large B-cell lymphoma · continued','Large B-cell',left,width*len(row)+gap*(len(row)-1),top_y)
        for col,c in enumerate(row):
            x=left+col*pitch;y=top_y-width;sample=c['sample']
            label_artists.append(text_at(x,top_y+.52,sample,fontsize=12.5,weight='bold'))
            diagnosis=compact.get(sample,c['short_diagnosis'])
            label_artists.append(text_at(x,top_y+.34,diagnosis,fontsize=11.3,va='top',linespacing=1.02))
            ax=axes(x,y,width,width);ax.imshow(Image.open(ROOT/'histology'/f'{sample}_context.png'));ax.set_xticks([]);ax.set_yticks([]);ax.set_axis_off()
            ax.add_patch(Rectangle((0,0),1,1,transform=ax.transAxes,fill=False,edgecolor=palette[c['pathology_family']],lw=1.6,clip_on=False))
            ax.add_patch(Rectangle((.375,.375),.25,.25,transform=ax.transAxes,fill=False,edgecolor='white',lw=.9))
            # Record each physical bar/label pair; a tight white backing is fitted after text layout.
            bar,=ax.plot([.19-50/600,.19+50/600],[.075,.075],transform=ax.transAxes,color='black',lw=3,solid_capstyle='butt',zorder=6)
            scale_text=ax.text(.19,.115,'100 µm',transform=ax.transAxes,color='black',weight='bold',ha='center',fontsize=10.2,zorder=6)
            scale_items.append((ax,bar,scale_text))
            inset=ax.inset_axes([.575,.025,.40,.40]);inset.imshow(Image.open(ROOT/'histology'/f'{sample}_detail.png'));inset.set_xticks([]);inset.set_yticks([])
            for spine in inset.spines.values():spine.set_color('white');spine.set_linewidth(1.6)
            bar,=inset.plot([.32-12.5/150,.32+12.5/150],[.125,.125],transform=inset.transAxes,color='black',lw=2.4,solid_capstyle='butt',zorder=6)
            scale_text=inset.text(.32,.22,'25 µm',transform=inset.transAxes,color='black',weight='bold',ha='center',fontsize=8.8,zorder=6)
            scale_items.append((inset,bar,scale_text))
    # Center the analysis panels beneath the slightly broader histology gallery.
    x_offset=.30
    # B: aligned black count labels, with the same blue/magenta used in Figure 2.
    title('B','VUS candidates',.30,4.42)
    ax=axes(1.10,.58,1.88,3.49);yy=np.arange(len(display_cases));lookup={r['sample']:r for r in counts};ordered=[lookup[c['sample']] for c in display_cases]
    caller=np.array([int(r['caller_supported']) for r in ordered]);imp=np.array([int(r['imputation_supported_only']) for r in ordered]);limited=np.array([int(r['limited_ambiguous']) for r in ordered])
    ax.barh(yy,caller,color=evidence_colors['Caller-supported'],height=.71)
    ax.barh(yy,imp,left=caller,color=evidence_colors['Imputation-supported only'],height=.71)
    ax.barh(yy,limited,left=caller+imp,color=evidence_colors['Limited / ambiguous'],height=.71)
    for y,r in enumerate(ordered):
        ax.text((4.10-1.10)/1.88,y,f"{int(r['vus_total']):,} ({r['core_cancer_vus']})",transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=11.5,weight='bold',color='black',clip_on=False)
    ax.set_yticks(yy);ax.set_yticklabels([c['sample'] for c in display_cases],fontsize=11.5,fontweight='bold')
    ax.set_ylim(len(display_cases)-.45,-.55);ax.set_xlim(0,1700);ax.set_xticks([0,750,1500]);ax.set_xticklabels(['0','750','1,500'],fontsize=11.5,fontweight='bold')
    ax.set_xlabel('VUS candidates',fontsize=12,labelpad=5);ax.tick_params(axis='y',length=0,pad=5)
    ax.set_axisbelow(True);ax.grid(axis='x',color='#E4E6E9',lw=.65)
    for line in [1.5,4.5,5.5]:ax.axhline(line,color='#CCD0D5',lw=.65,zorder=0)
    for side in ['top','right','left']:ax.spines[side].set_visible(False)
    fig.legend(handles=[Patch(facecolor=evidence_colors[status],label=status) for status in ['Limited / ambiguous','Imputation-supported only','Caller-supported']],
        loc='upper left',bbox_to_anchor=((.30+x_offset)/fw,(y_offset+.05)/fh),frameon=False,fontsize=10.5,
        handlelength=1.1,handletextpad=.45,labelspacing=.35,borderaxespad=0)
    # C: larger solid marks and black values; color/shape definitions are in the legend.
    title('C','Cancer-gene effects',4.35,4.42)
    effects=read(ROOT/'source_data/vus_cancer_effect_summary.tsv')
    cats=['Missense','Noncoding','Synonymous','Stop gained','Essential splice','In-frame indel','Frameshift','Start / stop lost','Other gene / unresolved']
    ax=axes(6.05,.58,2.15,3.49)
    for status,offset,marker in [('Limited / ambiguous',.23,'o'),('Imputation-supported only',-.23,'D')]:
        color=evidence_colors[status];lookup={r['effect_group']:int(r['n_observations']) for r in effects if r['evidence_status']==status}
        for i,e in enumerate(cats):
            n=lookup[e]
            if n:
                ax.plot([1,n],[i+offset]*2,color=color,lw=1.6,alpha=1)
                ax.scatter([n],[i+offset],s=42,color=color,marker=marker,zorder=3,edgecolors='white',linewidths=.35)
                ax.annotate(f'{n:,}',(n,i+offset),xytext=(5,0),textcoords='offset points',va='center',fontsize=11.5,color='black',weight='bold')
    ax.set_xscale('log');ax.set_xlim(.8,6500);ax.set_xticks([1,10,100,1000]);ax.set_xticklabels(['1','10','100','1,000'],fontsize=11.5,fontweight='bold');ax.minorticks_off()
    ax.set_yticks(range(len(cats)));ax.set_yticklabels([c.replace('Other gene / unresolved','Other gene /\nunresolved') for c in cats],fontsize=11.3)
    ax.set_ylim(len(cats)-.45,-.65);ax.set_xlabel('VUS observations',fontsize=12,labelpad=5)
    ax.grid(axis='x',color='#E4E6E9',lw=.65);ax.tick_params(axis='y',length=0,pad=6)
    for side in ['top','right','left']:ax.spines[side].set_visible(False)
    fig.legend(handles=[plt.Line2D([],[],color=evidence_colors[status],marker=marker,linestyle='',markersize=6.5,label=status)
        for status,marker in [('Limited / ambiguous','o'),('Imputation-supported only','D')]],
        loc='upper left',bbox_to_anchor=((4.35+x_offset)/fw,(y_offset+.05)/fh),frameon=False,fontsize=10.5,
        handlelength=1.1,handletextpad=.45,labelspacing=.35,borderaxespad=0)
    # D: larger black values and a clean white table, matching the current paper figures.
    title('D','Protein-changing VUS',8.50,4.42)
    ax=axes(8.50,.58,5.20,3.49);ax.axis('off');ax.set_xticks([]);ax.set_yticks([])
    rr=sorted(review,key=lambda r:r['cancer_effect_genes'])
    table_rows=[[r['cancer_effect_genes'],r['clinvar_preferred_protein'],r['sample'],f"{r['bam_ref_templates']} : {r['bam_alt_templates']}",af_text(r)] for r in rr]
    tab=ax.table(cellText=table_rows,colLabels=['Gene','Protein change','Case','REF:ALT','Pop. AF'],colWidths=[.90/5.20,1.45/5.20,.90/5.20,1.02/5.20,.93/5.20],cellLoc='left',colLoc='left',bbox=[0,0,1,1])
    tab.auto_set_font_size(False);tab.set_fontsize(11.5)
    for (r,c),cell in tab.get_celld().items():
        cell.set_facecolor('white');cell.set_edgecolor('#D4D9DC');cell.visible_edges='B';cell.set_linewidth(.45);cell.PAD=.035
        cell.set_text_props(color='black',weight='bold' if r==0 or c==0 else 'normal',style='italic' if r>0 and c==0 else 'normal')
        if r==0:cell.set_edgecolor('black');cell.set_linewidth(1.1)
    # One observation per case. The images selected for A are illustrative only.
    x_offset=0
    title('E','Nuclear staining across lymphoma cases',.30,-.99)
    text_at(14.25,-.99,'n=17',ha='right',fontsize=13)
    results=ROOT.parent/'analyses/clinical_associations/results'
    metrics={r['panel']:r for r in read(results/'sensitivity.tsv')}
    cohort=read(results/'lymphoma.tsv')
    columns=[('3_age','Age (years)'),('3_vus','VUS candidates'),('3_depth','Sequencing depth (×)'),
             ('3_cna','Copy-number events')]
    for j,(name,xlab) in enumerate(columns):
        m=metrics[name]
        x,y=[np.asarray([float(r[k]) for r in cohort]) for k in (m['exposure'],m['feature'])]
        ax=axes(1.02+3.48*j,-3.97,2.76,2.03)
        ax.set(ylim=(0,100),yticks=[0,25,50,75,100],xlabel=xlab)
        if j==0:ax.set_ylabel('Nuclear color (%)')
        if j==3:ax.set_xticks([0,20,40,60])
        xs=np.array([x.min(),x.max()])
        ax.plot(xs,np.polyval(np.polyfit(x,y,1),xs),color='#3B444D',lw=1.5)
        ax.scatter(x,y,c=[palette[r['pathology_family']] for r in cohort],s=61,
                   edgecolor='white',linewidth=.65,zorder=3)
        info=f"r = {float(m['r']):.2f}    q = {float(m['q_r']):.3f}".replace('-','−')
        ax.set_title(info,fontsize=11.7,pad=9)
        ax.spines[['right','top']].set_visible(False)
    # Make every displayed number (including case IDs/protein positions) bold black.
    fig.canvas.draw()
    all_text=list(fig.findobj(match=Text))+[cell.get_text() for cell in tab.get_celld().values()]
    all_text=list({id(a):a for a in all_text}.values())
    for artist in all_text:
        if not artist.get_visible() or not artist.get_text().strip():continue
        artist.set_color('black')
        if re.search(r'\d',artist.get_text()):artist.set_fontweight('bold')
    fig.canvas.draw();renderer=fig.canvas.get_renderer();canvas_w,canvas_h=fig.canvas.get_width_height()
    scale_backings=[]
    for scale_ax,bar,label in scale_items:
        bb=bar.get_window_extent(renderer);half=renderer.points_to_pixels(bar.get_linewidth()/2)
        bb=Bbox.from_extents(bb.x0,bb.y0-half,bb.x1,bb.y1+half)
        tight=Bbox.union([bb,label.get_window_extent(renderer)]).padded(renderer.points_to_pixels(style['scale_backing_padding_pt']))
        (x0,y0),(x1,y1)=scale_ax.transAxes.inverted().transform(tight.get_points())
        assert 0<=x0<x1<=1 and 0<=y0<y1<=1
        scale_ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,transform=scale_ax.transAxes,facecolor='white',edgecolor='none',zorder=5))
        scale_backings.append(dict(label=label.get_text(),width_axes=x1-x0,height_axes=y1-y0,padding_pt=style['scale_backing_padding_pt']))
    assert len(scale_backings)==34
    clipped=[];numeric=[];nonblack=[]
    for artist in all_text:
        if not artist.get_visible() or not artist.get_text().strip():continue
        text=artist.get_text();box=artist.get_window_extent(renderer)
        if box.x0<-.75 or box.y0<-.75 or box.x1>canvas_w+.75 or box.y1>canvas_h+.75:clipped.append(text)
        if to_rgba(artist.get_color())!=to_rgba('black'):nonblack.append(text)
        if re.search(r'\d',text):numeric.append({'text':text,'weight':artist.get_fontweight(),'color':artist.get_color(),'size_pt':artist.get_fontsize()})
    # Header/diagnosis collisions are checked separately from intentional image overlays.
    collisions=[]
    for i,a in enumerate(label_artists):
        aa=a.get_window_extent(renderer)
        for b in label_artists[i+1:]:
            bb=b.get_window_extent(renderer)
            if aa.overlaps(bb):collisions.append([a.get_text(),b.get_text()])
    table_overflow=[]
    for cell in tab.get_celld().values():
        box=cell.get_window_extent(renderer);tb=cell.get_text().get_window_extent(renderer)
        if tb.x0<box.x0-.5 or tb.x1>box.x1+.5:table_overflow.append(cell.get_text().get_text())
    style.update(scale_backings=scale_backings,evidence_keys={'B':['Limited / ambiguous','Imputation-supported only','Caller-supported'],'C':['Limited / ambiguous','Imputation-supported only']},table_text_overflow=table_overflow,display_case_order=[c['sample'] for c in display_cases],number_labels=numeric,clipped_text=clipped,nonblack_text=nonblack,histology_label_collisions=collisions)
    assert not table_overflow,('Table text exceeds cell',table_overflow)
    assert not clipped,('Clipped text',clipped)
    assert not nonblack and all(n['weight']=='bold' for n in numeric)
    assert not collisions,('Histology title collisions',collisions)
    for ext in ['pdf','svg','png']:fig.savefig(ROOT/f'Figure_3.{ext}',dpi=style['png_dpi'],facecolor='white')
    plt.close(fig)
    return style

def paragraph(fig,x,y,text,width=105,fontsize=9.6,color=INK,spacing=1.48):
    lines='\n'.join(textwrap.fill(p,width=width) for p in text.split('\n'))
    fig.text(x,y,lines,fontsize=fontsize,va='top',linespacing=spacing,color=color)
    return y-(lines.count('\n')+1)*fontsize*spacing/72/11.7

def report(cases,review,summary):
    cm={c['sample']:c for c in cases};rr=sorted(review,key=lambda r:r['cancer_effect_genes'])
    with PdfPages(ROOT/'VUS_characterization_report.pdf') as pdf:
        fig=plt.figure(figsize=(8.3,11.7),facecolor='white')
        fig.text(.075,.94,'Figure 3 | Cancer-focused VUS review',fontsize=17,weight='bold')
        y=paragraph(fig,.075,.90,'The 17 matched lymphoma cases contain 18,999 source-snapshot VUS case–allele observations (17,390 distinct alleles). Of these, 2,227 overlap the defined cancer-gene set. These counts include candidates with limited genotype support.',width=96,fontsize=10.5)
        y-=.025
        for title,body in [
            ('Genotype evidence', 'Within the cancer-gene set, 2,105 observations have limited or ambiguous genotype evidence and 122 have source imputation support. None meets the source-caller gate. The 11 transcript-resolved protein-changing review candidates are all missense and imputation-supported only.'),
            ('Existing-read review', 'Four of the 11 shortlisted sites have at least one quality-filtered alternate template: CYSLTR2 (1), H1-3 (1), ETAA1 (1), and KAT7 (3). Total informative template depth ranges from 0 to 4; none meets the review gate of depth >=10 and >=3 ALT templates. Read recounting uses the original BAMs, not a new validation experiment.'),
            ('Gene attribution and classification', 'Fifty cancer-set observations have an unresolved effect-to-gene assignment or a positional overlap with another gene. For example, PRSS1 p.Asn224Ser overlaps the TRB locus and is excluded from the cancer-protein shortlist. Seven VUS observations have a changed aggregate classification in ClinVar on 8 November 2026; source-snapshot counts remain unchanged and the updates are supplied separately.'),
            ('Cancer interpretation', 'The cancer-gene set uses frozen OncoKB oncogene/tumor-suppressor roles or membership in its COSMIC CGC v99 column. Broader assay-panel membership is tracked separately. Membership in a cancer-gene set, a missense annotation, or an amino-acid property change does not establish an activating or inactivating effect, lymphoma causality, or a treatment biomarker. Germline versus somatic origin is unresolved.'),
            ('Histology pairing', 'Each H&E image is linked by exact case year and biopsy number. Cellular fields were chosen using deterministic image quality and color/texture criteria, without access to genotype. Diagnoses are from pathology reports. Fields have not been reviewed by a pathologist, and matching of the sequenced FFPE block to the displayed section is not established.')]:
            fig.text(.075,y,title,fontsize=11,weight='bold');y-=.018
            y=paragraph(fig,.075,y,body,width=101,fontsize=9.6)-.028
        fig.text(.075,.075,'Main results and cancer VUS: Figure_3_VUS_characterization.xlsx\nComplete candidate annotations and audit tables: source_data/\nMethods and source citations: legends/Figure_3_legend.txt',fontsize=9,linespacing=1.6)
        pdf.savefig(fig);plt.close(fig)
        for start in range(0,len(rr),3):
            fig=plt.figure(figsize=(8.3,11.7),facecolor='white')
            fig.text(.075,.95,'Transcript and evidence review',fontsize=16,weight='bold')
            for index,r in enumerate(rr[start:start+3]):
                top=.91-index*.282
                gene=r['cancer_effect_genes'];color=COLORS[r['pathology_family']]
                fig.add_artist(Rectangle((.075,top-.249),.85,.258,transform=fig.transFigure,facecolor='#f6f8f9',edgecolor='#dce4e8',lw=.6))
                fig.text(.09,top-.012,f"{gene}  |  {r['clinvar_preferred_protein']}  |  {r['sample']}",fontsize=12,weight='bold',color=color)
                fig.text(.09,top-.034,cm[r['sample']]['short_diagnosis']+'  ·  '+r['variant_id']+' (GRCh38)',fontsize=8.8)
                y=top-.051
                contents=[
                    'Transcript: '+r['clinvar_preferred_name'],
                    'Gene context: '+r['biological_function']+' Role: '+r['cancer_roles'].replace('_',' ')+'.',
                    'Sequence change: '+r['amino_acid_property_change']+'. Variant-specific gain/loss of function is unknown.',
                    f"Genotype: imputed {r['imputed_genotype']} (GT {r['imputed_GT']}); GP {float(r['imputed_GP']):.3f}, INFO {float(r['imputed_INFO']):.3f}. Existing-read templates: REF {r['bam_ref_templates']}, ALT {r['bam_alt_templates']}, other {r['bam_other_templates']}. {r['bam_read_assessment']}.",
                    'Population AF: '+af_text(r)+'; '+(r['population_AF_sources'] or 'not available in the frozen ClinVar frequency fields')+'. ClinVar: VUS; '+clean(r['latest_review_status'])+'.',
                    'Clinical assertion context: '+clean(r['latest_conditions'])+'.'
                ]
                for text in contents:
                    y=paragraph(fig,.09,y,text,width=105,fontsize=8.5,spacing=1.32)-.006
                fig.text(.09,top-.237,'ClinVar record',fontsize=8.2,color=BLUE,url=r['clinvar_url'])
                fig.text(.28,top-.237,'NCBI Gene',fontsize=8.2,color=BLUE,url=r['ncbi_gene_url'])
            fig.text(.075,.045,'AF = maximum of available ESP, ExAC and 1000 Genomes frequencies in the frozen record; NA is unknown.\nTranscript-specific protein coordinates are retained. No new clinical classification is assigned.',fontsize=8.3,linespacing=1.6)
            pdf.savefig(fig);plt.close(fig)

def main():
    import sys
    if sys.argv[1:] not in [[],['--figure-only']]:raise SystemExit('Usage: render.py [--figure-only]')
    cases=read(ROOT/'source_data/cases.tsv');counts=read(ROOT/'source_data/vus_counts.tsv');review=read(ROOT/'source_data/vus_targeted_review.tsv')
    summary=json.loads((ROOT/'provenance/vus_characterization.json').read_text())
    previous_rc=plt.rcParams.copy()
    style=figure(cases,counts,review,summary)
    plt.rcParams.update(previous_rc)
    if '--figure-only' not in sys.argv:report(cases,review,summary)
    dump('provenance/render.json',dict(figure_panels=['A: 17 case-linked H&E fields','B: VUS counts by evidence','C: gene-attributed cancer-set consequences','D: 11 transcript-resolved VUS and read counts','E: case-level histology associations'],
        figure_size_inches=style['canvas_inches'],png_dpi=style['png_dpi'],style=style,
        review_report_pages=1+math.ceil(len(review)/3),n_h_and_e_fields=len(cases),n_review_candidates=len(review),
        output_hashes={p.name:digest(p) for p in [ROOT/'Figure_3.pdf',ROOT/'Figure_3.png',ROOT/'Figure_3.svg',ROOT/'VUS_characterization_report.pdf']}))
    print('Wrote Figure_3.pdf/.svg/.png; numeric and histology-label checks passed.')
if __name__=='__main__':main()
