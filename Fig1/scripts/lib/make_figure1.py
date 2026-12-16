#!/usr/bin/env python3
"""One paper figure: genome-wide CNA profiles, FFPE CNA map and domain-gated ONT classifiers."""
import argparse,collections,json,math,textwrap,uuid
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from paper_data import PAPER,DATA,PROV,read_table,table,write_json,stamp
from model_scope import sturgeon_eligible,marlin_eligible,model_eligible
from figure_style import INK,MUTED,BLUE,PURPLE,MISSING,PATHOLOGY_COLORS,pathology_color,group_color,model_colors
from methylation_sources import sources

METHYLATION_SOURCES,CALLSET=sources()
STEM='Figure_1';MODELS=['MARLIN','Sturgeon']
BAR_OUTLINE_PT=.55
WIDTHS=[.74,.54,5.60,1.26,.90,2.16,.98,2.70,.98]

def strip(ax,n):
 ax.set_ylim(n-.5,-.5);ax.set_yticks([]);ax.spines[:].set_visible(False);ax.set_xticks([])
def gid(prefix,key):return prefix+'-'+key.replace(':','-').replace('_','-')
def panel_letter(fig,ax,letter,x=-.1):
 ax.text(x,1.085,letter.upper(),transform=ax.transAxes,fontsize=20,fontweight='bold',ha='left',va='bottom',color='black')
def boundaries(axes,rows):
 # Tissue sections are grouped by pathology. Fresh libraries are grouped by study role.
 for i,(previous,current) in enumerate(zip(rows,rows[1:]),start=1):
  field='pathology_family' if current['collection']=='FFPE' else 'analysis_role'
  if current[field]!=previous[field]:
   for ax in axes:
    ax.axhline(i-.5,lw=.65,color='#C7CBD0')

def collect_display():
 rows=read_table(DATA/'selected_cna_summary.tsv');meta=read_table(DATA/'figure_row_metadata.tsv')
 coverage={r['library_id']:r for r in read_table(DATA/'selected_coverage.tsv')};z=np.load(DATA/'selected_cna_profiles.npz',allow_pickle=False)
 ids=[r['library_id'] for r in rows]
 if ids!=[r['library_id'] for r in meta] or ids!=z['library_id'].tolist():raise ValueError('Display order differs from selected profiles')
 result=[]
 for r in rows:
  c=coverage[r['library_id']]
  if c['selected_library_id']!=r['selected_library_id'] or c['source_mode']!=r['source_mode']:raise ValueError('Coverage must describe the displayed CNA library')
  eligible=r['final_cna_assessment']=='assessable'
  if eligible and r['accepted_events']=='':raise ValueError('Eligible CNA source has no event count')
  if not eligible and r['accepted_events']!='':raise ValueError('Unassessable CNA source has a numeric event count')
  result.append(dict(r,red_not_assessable_flag=int(r['red_not_assessable_flag']),mean_depth_x=c['mean_depth_x'],coverage_label=c['coverage_label'],coverage_source_library_id=c['selected_library_id'],
   cna_call_count=int(r['accepted_events']) if eligible else '',cna_call_label=str(int(r['accepted_events'])) if eligible else 'NA',
   display_panel='A' if r['collection']=='FFPE' else 'C',pathology_display_color=group_color(r)))
 table(DATA/'figure_display_rows.tsv',result)
 np.savez_compressed(DATA/'figure_display_profiles.npz',log2=z['log2'],library_id=z['library_id'],source_library_id=z['source_library_id'])
 return result,z['log2']

def methylome_rows(rows,colors):
 status={(r['library_id'],r['model']):r for r in read_table(METHYLATION_SOURCES['fig1_methylation_status'])};result=[]
 for sample in rows:
  if not sample['ont_library_id']:continue
  for model in MODELS:
   r=dict(status[(sample['ont_library_id'],model)])
   r.update(figure_row_id=sample['library_id'],display_status=r['status'],low_probe_warning='',display_class_label='-',display_score_label='-',display_class_color=MUTED)
   if not model_eligible(sample,model) and (r['status']!='not_applicable' or any(r[k] for k in ['top_class','top_score','covered_probes'])):raise ValueError('Forbidden model result reached display: '+sample['library_id']+' '+model)
   if r['status']=='completed':
    score=float(r['top_score']);n=int(r['covered_probes'])
    if not math.isfinite(score) or not 0<=score<=1 or n<0:raise ValueError('Invalid methylome quantities')
    if n==0:r.update(display_status='not_assessable_no_CpGs',display_class_label='No observed CpGs')
    else:
     name=r['top_class'].replace('_',' ')
     if model=='MARLIN' and n<1000:r['low_probe_warning']='Below MARLIN 1000-probe warning threshold'
     if model=='Sturgeon' and score<.8:r['low_probe_warning']='Inconclusive Sturgeon score below 0.8'
     r.update(display_class_label=name,display_score_label=f'{score:.3f}',display_class_color=colors[model].get(r['top_class'],'#5C879E'))
   elif r['status']!='not_applicable':r['display_class_label']={'not_started':'Pending','pending':'Pending','running':'Running','failed':'Failed','interrupted':'Interrupted','input_unavailable':'No input','not_assessable_no_CpGs':'No observed CpGs'}.get(r['status'],r['status'])
   result.append(r)
 table(DATA/'figure_methylome_rows.tsv',result)
 return {(r['figure_row_id'],r['model']):r for r in result},result

def ont_support(heat,rows,windows):
 """One narrow ONT track per eligible library. Primary event counts stay separate."""
 decisions=read_table(DATA/'relative_cna_decisions.tsv')
 palette={'gain':'#b22b16','loss':'#143d91'}
 loci=collections.defaultdict(list)
 for i,w in enumerate(windows):
  loci[int(w['chrom'])].append((i,(int(w['start_0based'])+int(w['end_0based']))/2))
 by_library=collections.defaultdict(list)
 for record in decisions:
  by_library['ONT:'+record['sample']].append(record)
 for y,r in enumerate(rows):
  recs=by_library.get(r['ont_library_id'],[])
  if not any(d['decision']!='insufficient' for d in recs):
   continue
  # A white boundary separates the v7 comparison from the main profile.
  heat.axhline(y+.365,lw=3.4,color='white',zorder=3)
  heat.axhline(y+.365,lw=1.95,color='#d9e1e7',zorder=4)
  for rec in recs:
   if rec['decision'] not in palette:continue
   start,end=int(rec['start']),int(rec['end'])
   x=[i for i,mid in loci[int(rec['chrom'])] if start<=mid<=end]
   if x:
    heat.plot([x[0]-.5,x[-1]+.5],[y+.365]*2,c=palette[rec['decision']],lw=2.4,solid_capstyle='butt',zorder=5)
 heat.text(.48,1.034,'ONT relative depth',transform=heat.transAxes,ha='left',va='bottom',fontsize=10.5,color=INK)
 for x,state in [(.795,'gain'),(.91,'loss')]:
  heat.text(x,1.034,state,transform=heat.transAxes,ha='left',va='bottom',fontweight='bold',fontsize=10.5,color=palette[state])


def draw_genomes(fig,slots,rows,matrix,windows,letter,depth_max,count_max):
 source,profile,heat,depth,calls=[fig.add_subplot(slots[i]) for i in range(5)];axes=[source,profile,heat,depth,calls];n=len(rows)
 for ax in axes:strip(ax,n)
 for ax in [source,profile]:ax.set_xlim(0,1)
 names=[r['sample']+(' (control)' if r['analysis_role']=='control' else '') for r in rows]
 source.set_yticks(range(n),names,fontsize=10.5);source.tick_params(axis='y',length=0,pad=8)
 for label,row in zip(source.get_yticklabels(),rows):label.set_color(INK)
 for ax,title in [(source,'CNA\nsource'),(profile,'Profile'),(depth,'Coverage'),(calls,'CNA calls')]:ax.set_title(title,fontsize=11,fontweight='bold',pad=12,color=INK)
 panel_letter(fig,source,letter,x=-1.6)
 cmap=LinearSegmentedColormap.from_list('CNA_direction',['#21497D','#4A75B9','#FFFFFF','#C74B50','#932831']);cmap.set_bad(MISSING)
 im=heat.imshow(matrix,aspect='auto',interpolation='nearest',cmap=cmap,vmin=-1,vmax=1,rasterized=True)
 boundaries(axes,rows)
 for i,r in enumerate(rows):
  technology_color={'FFPE':'#3572A5','Illumina_fresh':'#C5652A','ONT':'#377E5C'}[r['collection'] if r['sequencing_technology']=='ONT' or r['collection']=='FFPE' else 'Illumina_fresh']
  source.text(.5,i,r['sequencing_technology'],ha='center',va='center',fontsize=9.2,color=INK,
   bbox={'boxstyle':'round,pad=.22','facecolor':technology_color,'edgecolor':'none','alpha':.16})
  profile.text(.5,i,{'refined_50kb':'50 kb','ichorcna_500kb':'500 kb','exploratory_chromosome_arm':'Broad','unavailable':'-'}[r['profile_source']],ha='center',va='center',fontsize=9.5,color=INK)
  if r['collection']=='FFPE':profile.scatter([.06],[i],s=29,c=[pathology_color(r)],edgecolors='white',linewidths=.4,zorder=5,clip_on=False)
  depth.barh(i,float(r['mean_depth_x']),height=.65,edgecolor='none',linewidth=0,color=technology_color)
  depth.text(.98,i,r['coverage_label'],transform=depth.get_yaxis_transform(),ha='right',va='center',fontsize=9.5,color=INK)
  # Draw only positive counts. A zero-width rectangle can print as a thin line.
  count=r['cna_call_count']
  if count!='' and count>0:
   width_pt=calls.bbox.width*72/fig.dpi*.68*count/count_max
   bar=calls.barh(i,count,height=.65,color=group_color(r),edgecolor=INK,
                  linewidth=min(BAR_OUTLINE_PT,.30*width_pt),joinstyle='miter')[0]
   bar.set_gid(gid('cna-bar',r['library_id']))
  txt=calls.text(.96,i,r['cna_call_label'],transform=calls.get_yaxis_transform(),ha='right',va='center',
                 fontsize=9.2 if count=='' else 10,fontweight='normal',color=INK)
  txt.set_gid(gid('cna-count',r['library_id']))
 # Reserve a number column so opaque text boxes cannot cover the ends of bars.
 for ax,limit,share in [(depth,depth_max,.56),(calls,count_max,.68)]:
  ticks=matplotlib.ticker.MaxNLocator(2).tick_values(0,limit)
  ax.set_xticks(ticks[(ticks>=0)&(ticks<=limit)])
  ax.set_xlim(0,limit/share)
  ax.tick_params(axis='x',labelsize=9.5,length=4)
  ax.spines['bottom'].set_visible(True)
  ax.spines['bottom'].set_bounds(0,limit)
 depth.set_xlabel('Mean depth (×)',fontsize=9.5);calls.set_xlabel('Events (n)',fontsize=9.5)
 ticks=[]
 for chrom in range(1,23):
  idx=[i for i,w in enumerate(windows) if int(w['chrom'])==chrom];ticks.append((idx[0]+idx[-1])/2);heat.axvline(idx[0]-.5,lw=.35,color='#ABB0B6',alpha=.65)
 heat.set_xticks(ticks,[str(i) for i in range(1,23)],fontsize=9.5,rotation=90,ha='center');heat.set_xlabel('Chromosome (hg38)',fontsize=11)
 # Stagger the chr21 label so the short terminal chromosomes remain legible.
 heat.xaxis.get_major_ticks()[20].set_pad(17)
 if letter=='A':
  heat.set_title('FFPE',loc='left',fontsize=14.5,fontweight='bold',pad=12,color=INK)
  colorax=heat.inset_axes([.63,1.052,.37,.017]);fig.colorbar(im,cax=colorax,orientation='horizontal',ticks=[-1,0,1]);colorax.tick_params(labelsize=9.5,length=3.5,pad=2);colorax.set_title('log₂ ratio',fontsize=10.5,pad=4)
 else:
  heat.set_title('Fresh / ONT',loc='left',fontsize=14.5,fontweight='bold',pad=12,color=INK)
  ont_support(heat,rows,windows)
 return axes

def place_map_labels(fig,ax,rows,coords):
 # Only labels move; the measured embedding coordinates are never jittered.
 fig.canvas.draw();renderer=fig.canvas.get_renderer();occupied=[];dots=ax.transData.transform(coords);boundary=ax.get_window_extent(renderer)
 for r,xy,pixel in zip(rows,coords,dots):
  annotation=ax.annotate(r['sample'],xy,xytext=(5,4),textcoords='offset points',fontsize=9.5,ha='left',va='center',color=INK,
   arrowprops={'arrowstyle':'-','color':'#707780','lw':.65,'shrinkA':1,'shrinkB':4},zorder=6)
  candidates=[]
  for radius in [7,15,24,35,48]:
   for angle in [25,155,-25,-155,70,110,-70,-110,0,180]:
    radians=np.deg2rad(angle);dx=radius*np.cos(radians);dy=radius*np.sin(radians)
    annotation.set_position((dx,dy));annotation.set_ha('left' if dx>=0 else 'right');annotation.update_positions(renderer)
    box=matplotlib.text.Text.get_window_extent(annotation,renderer).expanded(1.05,1.12)
    collisions=sum(box.overlaps(other) for other in occupied);dot_overlap=sum(box.contains(*point) for point in dots)
    outside=max(0,boundary.x0-box.x0)+max(0,box.x1-boundary.x1)+max(0,boundary.y0-box.y0)+max(0,box.y1-boundary.y1)
    candidates.append((collisions*10000+dot_overlap*1000+outside*100+radius,dx,dy,box))
  _,dx,dy,box=min(candidates,key=lambda x:x[0]);annotation.set_position((dx,dy));annotation.set_ha('left' if dx>=0 else 'right');annotation.update_positions(renderer);occupied.append(box)


def draw_ffpe_map(fig,slot,rows):
 grid=slot.subgridspec(2,2,width_ratios=[.98,3.2],height_ratios=[4.7,.75],hspace=.12,wspace=.015)
 legend=fig.add_subplot(grid[0,0]);ax=fig.add_subplot(grid[0,1]);zero=fig.add_subplot(grid[1,:])
 for a in [legend,zero]:a.set_axis_off();a.set_xlim(0,1);a.set_ylim(0,1)
 legend.set_title('Pathology',loc='left',fontsize=11,fontweight='bold',pad=12,color=INK)
 panel_letter(fig,legend,'B',x=-.08)
 present=list(dict.fromkeys(r['pathology_family'] for r in rows))
 for i,group in enumerate(present):
  y=.945-i*.117;color=PATHOLOGY_COLORS.get(group,MUTED)
  swatch=legend.scatter([.045],[y],s=65,c=[color],edgecolors='none')
  swatch.set_gid('pathology-key-'+str(i))
  labels={'Follicular / small B-cell lymphoma':'Follicular / small\nB-cell lymphoma','Large B-cell lymphoma':'Large B-cell\nlymphoma','Hodgkin lymphoma':'Hodgkin\nlymphoma','Mantle cell lymphoma':'Mantle cell\nlymphoma'}
  legend.text(.15,y,labels.get(group,group),ha='left',va='center',fontsize=10,linespacing=1.15,color=INK)
 legend.plot([0,0],[.04,.99],color='#4C5257',lw=.65,clip_on=False)
 mapping=read_table(DATA/'ffpe_cna_map.tsv');xy=np.array([[float(r['tSNE1']),float(r['tSNE2'])] for r in mapping])
 ax.set_title('FFPE · CNA patterns',loc='left',fontsize=14.5,fontweight='bold',pad=12,color=INK)
 for group in present:
  idx=[i for i,r in enumerate(mapping) if r['pathology_family']==group]
  ax.scatter(xy[idx,0],xy[idx,1],s=100,c=[PATHOLOGY_COLORS.get(group,MUTED)],edgecolors='white',linewidths=.8,zorder=4)
 margin=np.maximum(np.ptp(xy,axis=0)*.20,1);ax.set_xlim(xy[:,0].min()-margin[0],xy[:,0].max()+margin[0]);ax.set_ylim(xy[:,1].min()-margin[1],xy[:,1].max()+margin[1]);ax.set_aspect('equal',adjustable='box');ax.set_anchor('N')
 ax.spines[:].set_visible(False);ax.set_xticks([]);ax.set_yticks([])
 ax.annotate('',xy=(.24,.045),xytext=(.06,.045),xycoords='axes fraction',arrowprops={'arrowstyle':'->','lw':1.05,'color':INK})
 ax.annotate('',xy=(.06,.23),xytext=(.06,.045),xycoords='axes fraction',arrowprops={'arrowstyle':'->','lw':1.05,'color':INK})
 ax.text(.16,.01,'t-SNE 1',transform=ax.transAxes,fontsize=9.5,ha='center',va='top');ax.text(.02,.15,'t-SNE 2',transform=ax.transAxes,fontsize=9.5,ha='right',va='center',rotation=90)
 place_map_labels(fig,ax,mapping,xy)
 excluded=read_table(DATA/'ffpe_cna_map_unembedded.tsv')
 zero.plot([0,1],[.98,.98],color='#D4D9DC',lw=.55);zero.text(.02,.74,'No accepted primary CNA calls',fontsize=10.5,fontweight='bold',va='center',color=INK)
 for i,r in enumerate(excluded):
  x=.04+i*.34;zero.scatter([x],[.27],s=56,facecolors='none',edgecolors=PATHOLOGY_COLORS.get(r['pathology_family'],MUTED),linewidths=1.1);zero.text(x+.045,.27,r['sample'],fontsize=10,va='center',color=INK)
 return mapping

def draw_models(fig,slots,rows,indexed):
 for model,pos in [('MARLIN',5),('Sturgeon',7)]:
  cls=fig.add_subplot(slots[pos]);score=fig.add_subplot(slots[pos+1]);n=len(rows)
  for ax in [cls,score]:strip(ax,n);ax.set_xlim(0,1)
  # The left half is the 0–1 score scale. Print the value in the right half.
  score.set_xlim(0,2)
  boundaries([cls,score],rows)
  cls.set_title(model+' closest class',loc='left',fontsize=12,fontweight='bold',pad=12,color=INK)
  if model=='MARLIN':cls.text(0,1.105,'ONT methylome',transform=cls.transAxes,fontsize=12,fontweight='bold',ha='left',va='bottom',color=INK)
  score.set_title('Score',fontsize=11,fontweight='bold',pad=12,color=INK)
  for i,sample in enumerate(rows):
   if not sample['ont_library_id']:
    cls.text(.46,i,'-',va='center',ha='center',fontsize=10,color=INK);score.text(1,i,'-',ha='center',va='center',fontsize=10,color=INK);continue
   r=indexed[(sample['library_id'],model)];state=r['display_status']
   if state=='completed':
    color=r['display_class_color']
    value=float(r['top_score'])
    score.barh(i,1,height=.65,edgecolor='none',linewidth=0,color='#F0F1F2',zorder=-2)
    score.barh(i,value,height=.65,edgecolor='none',linewidth=0,color=color)
    # A single frame keeps the outline equally thick on both sides of the score.
    frame=Rectangle((0,i-.325),1,.65,facecolor='none',edgecolor=INK,linewidth=BAR_OUTLINE_PT,clip_on=False,zorder=2)
    frame.set_gid(gid('score-frame-'+model,sample['library_id']))
    score.add_patch(frame)
    if 0<value<1:
     score.vlines(value,i-.325,i+.325,colors=INK,linewidth=BAR_OUTLINE_PT,zorder=2)
    cls.scatter([.025],[i],s=32,c=[color],edgecolors='#50565C',linewidths=.45,zorder=4)
    ctext=cls.text(.075,i,textwrap.fill(r['display_class_label'],width=25 if model=='MARLIN' else 32,break_long_words=False),va='center',fontsize=9.5,color=INK,linespacing=1.0)
    stext=score.text(1.99,i,r['display_score_label'],ha='right',va='center',fontsize=9.5,color=INK)
   else:
    na=state=='not_applicable';ctext=cls.text(.46 if na else .075,i,r['display_class_label'],ha='center' if na else 'left',va='center',fontsize=10,color=INK)
    stext=score.text(1,i,'-',ha='center',va='center',fontsize=10,color=INK)
   ctext.set_gid(gid('model-class-'+model,sample['library_id']));stext.set_gid(gid('model-score-'+model,sample['library_id']))


def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--final',action='store_true');parser.add_argument('--native-proof',type=Path);a=parser.parse_args()
 if a.native_proof and json.loads(a.native_proof.read_text()).get('status')!='passed':raise ValueError('Native parity checks must pass before rendering')
 meta=read_table(DATA/'library_metadata.tsv');rows,matrix=collect_display();colors,color_inputs=model_colors();indexed,methyl=methylome_rows(rows,colors)
 from relative_cna import compare_illumina
 compare_illumina()
 profile=json.loads((PROV/'profiles.json').read_text());map_prov=json.loads((PROV/'ffpe_cna_map.json').read_text());windows=read_table(DATA/'genome_windows.tsv')
 if a.final:
  proof=PROV/'final-benchmark-validation.json'
  if not proof.exists() or not json.loads(proof.read_text()).get('validated') or profile['source_mode']!='benchmark':raise ValueError('Final figure requires validated raw benchmark')
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'axes.linewidth':1.05,'axes.titlesize':14.5,'axes.titleweight':'bold','axes.labelsize':11,'xtick.major.width':1.05,'ytick.major.width':1.05,'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
 fig=plt.figure(figsize=(18,14.2+max(0,len(rows)-49)*.16));gs=fig.add_gridspec(2,9,width_ratios=WIDTHS,height_ratios=[sum(r['display_panel']==p for r in rows) for p in ('A','C')],left=.096,right=.985,top=.934,bottom=.06,hspace=.30,wspace=.13)
 subsets={p:[i for i,r in enumerate(rows) if r['display_panel']==p] for p in ['A','C']};depth_max=max(float(r['mean_depth_x']) for r in rows)*1.15;count_max=max(r['cna_call_count'] for r in rows if r['cna_call_count']!='')*1.16
 for j,p in enumerate(['A','C']):
  ix=subsets[p];draw_genomes(fig,[gs[j,i] for i in range(9)],[rows[i] for i in ix],matrix[ix],windows,p,depth_max,count_max)
 mapping=draw_ffpe_map(fig,gs[0,5:],[rows[i] for i in subsets['A']])
 draw_models(fig,[gs[1,i] for i in range(9)],[rows[i] for i in subsets['C']],indexed)
 for ext in ['pdf','svg','png']:
  dest=PAPER/'Fig1'/f'{STEM}.{ext}';tmp=dest.with_name('.'+dest.stem+'-'+uuid.uuid4().hex+'.'+ext);fig.savefig(tmp,dpi=600,facecolor='white');tmp.replace(dest)
 plt.close(fig)
 counts=collections.Counter(r['display_status'] for r in methyl if r['display_status']!='not_applicable');pairs=sum(r['selected_library_id']!=r['library_id'] for r in rows)
 n_marlin=sum(marlin_eligible(r) for r in meta);n_sturgeon=sum(sturgeon_eligible(r) for r in meta)
 ffpe_comparison=read_table(DATA/'ffpe_ichorcna_comparison.tsv')
 ffpe_note='The three zero-primary-call FFPE samples passed coverage QC; their 3, 4 and 1 above-threshold candidate regions, respectively, were all shorter than the required 1 Mb (maximum spans 0.50, 0.60 and 0.77 Mb). Native ichorCNA was also run at 500 kb and 1 Mb without a matched normal panel. '
 ffpe_note+='; '.join(r['sample']+': '+r['ichor_native_nonneutral_segments']+' native nonneutral segments and '+(r['ichor_supported_broad_regions'] or 'not assessable')+' supported broad relative regions' for r in ffpe_comparison)+'. '
 ffpe_note+='The comparison applies the same conservative broad-relative support rules described below, including an absolute log2 threshold of 0.2 and two-resolution support. Native low-amplitude, model-dependent copy-number calls are retained in the audit and do not replace primary QDNAseq calls or map membership. These coarse analyses do not adjudicate sub-megabase candidates. '
 rescue_samples=', '.join(r['sample'] for r in rows if r['profile_source']=='ichorcna_500kb')
 caption=('Figure 1. '+('Native OncoTracer reproduction. ' if a.native_proof else '')+('Verified raw-read benchmark. ' if a.final else 'Current-run results; the final raw-read benchmark is pending. ')
  +f'The two genome-profile panels contain {len(rows)} rows representing {len(meta)} included sequencing libraries (26 FFPE, 11 Illumina Fresh and {sum(r["collection"]=="ONT" for r in meta)} ONT); {pairs} exact recorded cross-platform pairs share a row. Rows do not imply independent patients. '
  'The thin track in C marks relative gains (red) and losses (blue) for the corresponding nanopore library, including when the primary profile uses paired Illumina data. Gray tracks show no retained change at that position. The track is absent for unavailable or unassessable nanopore data. V7 comparisons are separate from the primary counts. '
  'A, all FFPE genome-wide CNA profiles, measured coverage and numbers of accepted autosomal CNA events. Colored markers and call bars identify independent pathology groups from the patient database; the complete per-library diagnoses, including subtype and uncertainty, are retained in ffpe_pathology_labels.tsv. CLL/SLL, chronic lymphocytic leukemia/small lymphocytic lymphoma. Broad pathology families are used only as display labels. '
  +f'B, exploratory t-SNE map of accepted CNA patterns in {map_prov["embedded_libraries"]} informative FFPE libraries. One point is one library; no synthetic points, patient replicates or reference-atlas coordinates are added. Three primary-assessable libraries with no accepted CNA calls (LocalLocal74b4dfe7f9a2428b, LocalLocal246e24cd8654f996 and LocalLocal07eb0677405a5e13) appear in the separate unembedded group; absence of accepted events is not proof of a copy-neutral genome. '
  +ffpe_note+
  'Distances equal one minus the base-pair Jaccard similarity between accepted genomic alterations, matched by chromosome and direction. Gains and amplifications share the gain channel; losses and deep losses share the loss channel. Overlapping intervals within each chromosome/direction are unioned, with 1-based inclusive source coordinates converted to 0-based half-open hg38 autosomal intervals. CNA log2 magnitude is not a distance weight. The fit uses only these distances: clinical diagnoses, pathology classes, model scores, coverage and cohort labels do not enter fitting or parameter selection. '
  'Primary t-SNE settings are perplexity 5, random initialization with seed 2026, exact optimization, automatic learning rate, early exaggeration 12 and 2,000 maximum iterations. No PCA is used. Seeds 2026–2028 and perplexities 3, 5 and 8 are retained as sensitivity analyses; the displayed setting was fixed before inspection and was not chosen for diagnostic separation. '
  +f'Three-neighbor trustworthiness is {map_prov["primary_quality"]["trustworthiness_3NN"]:.3f}; mean three-neighbor overlap with the primary layout across alternative settings ranges from {map_prov["sensitivity_neighbor_Jaccard_range"][0]:.2f} to {map_prov["sensitivity_neighbor_Jaccard_range"][1]:.2f} (Jaccard index). The small-cohort map is exploratory and does not predict or validate lymphoma subtype. Colors are independent pathology labels added after fitting. Text labels may be moved for readability; point coordinates remain unchanged. '
  'C, all included Fresh/ONT libraries with CNA profiles, coverage, accepted call counts and eligible ONT methylome model calls. LocalStudy66703d0c97595303, LocalStudyd8764f3b397d5764, LocalStudy581b0c2270ee518b, LocalStudy3298ea3d4d3e2f97, LocalStudya5b177f093cfd0fa, LocalStudy060928eb5a618c90 and LocalStudyad2047906bf9ee13 have exact recorded Illumina counterparts. Illumina supplies both CNA and coverage for those rows, while original ONT MM/ML-tagged modBAMs supply methylation. Technologies are not pooled; registry links do not establish the same date, aliquot or genetically verified identity. '
  'Coverage bars use the Figure 2 cohort palette: blue for FFPE Illumina, orange for fresh Illumina, and green for ONT. These colors refer to the selected coverage assay, including paired rows. '
  'CNA profiles show hg38 autosomes in 1 Mb display windows, using overlap-weighted medians of refined 50 kb bins with at least 50% finite window coverage. Blue denotes negative and red positive log2 ratios; grey denotes missing values, with one shared fixed -1 to +1 color scale. Broad denotes an exploratory chromosome/arm profile, not focal accepted calls. The CNA calls column counts retained events from the displayed source library, including gains, amplifications, losses and deep losses. A numeric 0 denotes an assessable library with no accepted events. NA indicates insufficient data to assess CNA calls. Exploratory arm screens are reported separately. Primary 50-kb calling thresholds are unchanged. The 500 kb profiles are separate exploratory ichorCNA fallbacks (' + rescue_samples + '): adjacent retained same-direction segments are merged into broad relative regions. This count is not directly comparable with 50-kb event counts. The fallback requires at least 5,000 usable autosomal reads, a median of five reads per valid bin, at most 50% empty bins, at least 90% finite corrected bins and a median adjacent-bin absolute log2 difference at most 0.35. Supported regions span at least 10 Mb and 20 finite 500-kb bins, have at least 80% finite genomic coverage and absolute median log2 at least 0.2, consistent odd/even-bin directions, and a five-bin block-bootstrap interval excluding zero. Regions must retain coverage, direction and effect at 1-Mb resolution using the same reads. This is technical sensitivity, not independent validation; no ONT-matched normal panel or validated absolute ploidy inference is available. Detailed input/output QC and all rejected native segments are retained in the source analysis. '
  'Coverage is retained aligned read bases divided by complete autosomal lengths, including zero-depth positions: primary MAPQ ≥20 alignments, excluding unmapped, secondary, supplementary, QC-failed and duplicate reads; CIGAR M/= /X bases only, with no base-quality filter or overlapping-mate collapse. Values use two decimals; positive depths below 0.005× display <0.01×. '
  'Six CNS libraries from the emailed review deck are retained as rows. LocalStudy2c3490f3a7fed0bf is excluded at user request because it has zero observed CpGs and zero retained autosomal aligned bases. LocalStudy82fd026e552a04d5 remains below the 5,000 usable-read requirement for CNA analysis (923 MAPQ-filtered primary autosomal reads; depth 0.000493×) and is marked NA in the CNA calls column. LocalStudy6f449086d666035d (run 20260904_a14f7cfe, barcode24) remains excluded for zero retained coverage. The other LocalStudy6f449086d666035d library remains included with its accepted chr21 gain. LocalStudy7aa439cf9df0489c remains excluded at the prior study-selection request, without attributing that separate decision to low coverage. '
  +f'MARLIN is restricted to {n_marlin} included non-CNS ONT libraries; Sturgeon is restricted to {n_sturgeon} CNS ONT libraries and is excluded for blood, marrow, PBMCs and controls. Inapplicable class AND score cells display a dash: no MARLIN CNS classifications and no Sturgeon PBMC classifications are reported or exported. Illumina-only rows also have dashes for absent ONT assays. CNS1 in ALL is not a CNS tumour designation. The historical out-of-domain predictions remain in the audit archive only. '
  'MARLIN control outputs are reference-class comparators, not tumor diagnoses. LocalLocal2a9e7f04d339fba9 is a bone marrow library with investigator-confirmed acute myeloid leukemia. Its AMKL-mixed classifier label does not establish a subtype. Fewer than 1,000 observed MARLIN probes or a Sturgeon score below 0.8 require cautious interpretation; sample-specific notes are listed below. All CNS inputs use reference-CpG-only extraction after combining 5mC and 5hmC; implicitly canonical non-CpG cytosines cannot enter probe neighborhoods. LocalStudy64b2f616913a1491 and LocalStudyedcb7f25ddedac4a are separate libraries from the same registry patient; LocalStudya2d6a6a8276176f8 shares a registry patient with the excluded LocalStudy2c3490f3a7fed0bf library. The LocalStudy20879c1ee3b8323a discrepancy between the recorded pineal site and pituitary methylation class remains unresolved. LocalStudy6f449086d666035d has clinical AML, directly confirmed by the user on 2026-11-17, concordant with its MARLIN HOXA/B-activated AML group 4 class. The earlier ALL metadata entry was corrected on this clinical confirmation; the classifier was not used as a substitute for clinical diagnosis. MARLIN CpG calls use exact reference-coordinate joins and coverage-weighted aggregation across both strands into one row per probe ID, verified against native MARLIN conversion for every included MARLIN library. HOX Grp 4 is the native label for HOXA/B-activated AML group 4; associated NPM1, DEK::NUP214, NUP98::NSD1, KMT2A-r and UBTF-ITD alterations are class associations, not genotype calls for LocalStudy6f449086d666035d. Scores are native model outputs, not interchangeable diagnostic probabilities; colored bar length is the score on a 0–1 scale. Native MARLIN/Sturgeon class palettes identify predicted classes, independently of the pathology-group palette. Pending/running/failed results are labeled and have no assigned score. '
  +'Applicable model states: '+', '.join(f'{n} {s.replace("_"," ")}' for s,n in sorted(counts.items()))+'. '
  'Visual organization is inspired by the reference figure at https://www.nature.com/articles/s41588-025-02321-z/figures/1; all measurements and fitted coordinates shown here are from this study. The previous combined CNA–methylation PCA remains omitted. FFPE CNA completion does not imply completion of the separate cohort VCF merge.\n')
 notes=[r['library_id']+' ('+r['model']+'): '+r['low_probe_warning'] for r in methyl if r['low_probe_warning']]
 if notes:caption+='Model review annotations: '+'; '.join(notes)+'.\n'
 if CALLSET['selected']:
  caption=caption.replace('Current-run results; the final raw-read benchmark is pending. ',
   'Genomic profiles and updated methylation classifiers. ')
  original_status={(r['library_id'],r['model']):r for r in read_table(DATA/'methylation_status.tsv')}
  changed=[]
  for row in methyl:
   old=original_status[(row['library_id'],row['model'])]
   if row['status']=='completed' and old['status']=='completed' and row['top_class']!=old['top_class']:
    changed.append(row['library_id']+' ('+row['model']+'): '+old['top_class']+
     f" (score {float(old['top_score']):.3f}) to "+row['top_class']+f" (score {float(row['top_score']):.3f})")
  if changed:
   caption+='Changed top model assignments after recall: '+'; '.join(changed)+'. These are model changes, not independently confirmed diagnostic corrections.\n'
  onco=next(r for r in methyl if r['library_id']=='ONT:LocalStudy6f449086d666035d' and r['model']=='MARLIN')
  caption=caption.replace('while original ONT MM/ML-tagged modBAMs supply methylation',
   'while the recorded ONT molecule sets supply methylation, using the explicitly selected calling inputs')
  caption=caption.replace('concordant with its MARLIN HOXA/B-activated AML group 4 class',
   'with current MARLIN top reference class '+onco['top_class']+' (score '+f"{float(onco['top_score']):.3f}"+')')
  if onco['top_class']!='HOX Grp 4':
   caption=caption.replace('HOX Grp 4 is the native label for HOXA/B-activated AML group 4; associated NPM1, DEK::NUP214, NUP98::NSD1, KMT2A-r and UBTF-ITD alterations are class associations, not genotype calls for LocalStudy6f449086d666035d. ','')
  caption+='Methylation calling update: all eight preplanned originally HAC libraries were reprocessed with the verified SUP5.2/CpGv2 pipeline, retaining 5mC and 5hmC, and the eligible Sturgeon/MARLIN models were rerun with their original reference-CpG conversion. The other eleven original SUP libraries retain their verified native outputs. The exact original and analysis modBAMs, complete class vectors, probe counts and score changes are linked through Figure 4/cpg_calling/inputs/publication_selection.json and Supplementary Table 1. The update does not change genomic CNA/variant inputs or independent clinical diagnoses. Additional CpG sites and changes in model confidence do not demonstrate improved diagnostic accuracy.\n'
 if CALLSET.get('clinical_additions'):
  caption+='November sequencing added four CNS tumor specimens, one bone marrow specimen from LocalStudyd4d18d1dae85e9f0 (acute lymphoblastic leukemia, ALL), and three peripheral-blood specimens from normal donors. Reads from both acquisitions were pooled by barcode. Clinical diagnoses and specimen types come from the registry and investigator confirmation.\n'
 (PAPER/'Fig1/legends/Figure_1_caption.txt').write_text(caption)
 names=['library_metadata.tsv','figure_row_metadata.tsv','cna_summary.tsv','genome_profiles.npz','genome_windows.tsv','ont_broad_summary.tsv','ont_broad_profiles.npz','methylation_status.tsv','methylation_class_scores.tsv','ont_methylome_calls.tsv','sequencing_technology_links.tsv','excluded_libraries.tsv','study_exclusion_evidence.tsv','figure_display_rows.tsv','figure_display_profiles.npz','figure_methylome_rows.tsv','selected_coverage.tsv','selected_cna_summary.tsv','selected_cna_profiles.npz','selected_cna_events.tsv','ffpe_cna_map.tsv','ffpe_cna_map_unembedded.tsv','ffpe_cna_distance.npz','ffpe_cna_map_intervals.tsv','ffpe_cna_map_sensitivity_metrics.tsv','ffpe_pathology_labels.tsv','marlin_cpg_correction.tsv','ffpe_ichorcna_comparison.tsv','ont_score_recalculation.tsv','sturgeon_score_recalculation.tsv']
 write_json(PROV/'figure.json',{'style':{'reference':'Fig2','sample_label_pt':10.5,'tick_label_pt':9.5,'panel_title_pt':14.5,'coverage_colors':{'FFPE':'#3572A5','Illumina_fresh':'#C5652A','ONT':'#377E5C'},'bar_alpha':1,'cna_scale':[-1,1],'text_color':'#000000'},'figure':STEM,'final':a.final,'panels':['A','B','C'],'single_figure':True,'standalone_panel_exports':False,'language':'English',
  'figure_scope':'All included FFPE, Illumina Fresh and ONT; unsupervised FFPE CNA map with independent pathology colors','included_libraries':len(meta),'display_rows':len(rows),
  'panel_rows':{'A':len(subsets['A']),'B':len(mapping),'C':len(subsets['C'])},'heatmap_rows':{'A':len(subsets['A']),'C':len(subsets['C'])},'map_unembedded':map_prov['unembedded_libraries'],
  'cohort_library_counts':dict(collections.Counter(r['collection'] for r in meta)),'paired_illumina_libraries':pairs,'methylome_input_technology':'ONT only','both_model_columns':True,'methylation_callset':CALLSET,
  'sturgeon_CNS_only':True,'marlin_CNS_excluded':True,'sturgeon_blood_PBMC_excluded':True,'sturgeon_eligible_libraries':n_sturgeon,'marlin_eligible_libraries':n_marlin,
  'CNA_count_column':'Accepted events or coarse relative regions. Only positive counts have bars. Zero denotes no accepted events. NA denotes insufficient data.','cna_technology_counts':dict(collections.Counter(r['sequencing_technology'] for r in rows)),
  'coverage_units':'mean autosomal read-base depth (×)','primary_cna_ineligible':sum(r['primary_cna_assessment']!='assessable' for r in rows),'final_cna_red_flags':sum(r['red_not_assessable_flag'] for r in rows),'model_status_counts':dict(counts),
  'overall_title_present':False,'footnotes_present':False,'annotation_location':'separate figure legend','footnote_symbols_present':False,'PCA_included':False,'FFPE_unsupervised_CNA_map':True,'class_labels_used_for_embedding':False,
  'native_reproduction_proof':stamp(a.native_proof) if a.native_proof else None,
  'inputs':[stamp(DATA/f) for f in names]+[stamp(PROV/'ffpe_cna_map.json'),stamp(PAPER/'scripts/lib/model_scope.py'),stamp(PAPER/'scripts/lib/figure_style.py'),stamp(PAPER/'scripts/lib/methylation_sources.py')]+[stamp(METHYLATION_SOURCES[k]) for k in ['fig1_methylation_status','fig1_class_scores','fig1_methylome_calls']]+CALLSET['selection_files']+([stamp(PAPER/'Fig4/scripts/publication_sources.py')] if (PAPER/'Fig4/scripts/publication_sources.py').exists() else [])+color_inputs,
  'script':stamp(Path(__file__)),'font':'DejaVu Sans','raster_dpi':600,'visual_reference':'https://www.nature.com/articles/s41588-025-02321-z/figures/1'})
 print('Created single Figure_1: FFPE CNA profiles + independent-label CNA map + Fresh/ONT profiles and eligible classifiers; counts and inapplicable dashes.',flush=True)
if __name__=='__main__':main()
