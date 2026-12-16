#!/usr/bin/env python3
"""Plot observed strong-candidate read ends and explicitly unassigned DNA translations."""
from __future__ import annotations
import argparse,collections,datetime as dt,hashlib,html,json,math,re,textwrap,uuid
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from strong_fusion_reads import reverse_complement,SUPP1
from supplementary_data import sha,write_json,symbol
plt.rcParams.update({'font.family':['Liberation Sans','DejaVu Sans'],'font.size':10,'text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black','pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
# Partner identity is encoded by both track position and fill.
PARTNER = {'a':'#2260a0', 'b':'#188478'}
FILLS = {'a':'#E2EFF7', 'b':'#E3F3ED', 'overlap':'#D4BFDF', 'gap':'#E5E5E5', 'outside':'#FFFFFF'}
JUNCTION = '#bc431e'
TEXT = '#14191d'



def base_class(read,index):
    in_a=read['a_query_start']<=index<read['a_query_end']
    in_b=read['b_query_start']<=index<read['b_query_end']
    if in_a and in_b:return 'overlap'
    if in_a:return 'a'
    if in_b:return 'b'
    return 'gap' if 0<=index<len(read['sequence']) else 'outside'


def compact_flag(candidate):
    flags=candidate['review_flags'].split(';');words=[]
    if 'CONTROL_SAMPLE' in flags:words.append('CONTROL SAMPLE')
    if 'SINGLE_SPLIT_ALIGNMENT_GEOMETRY' in flags:words.append('single alignment pattern')
    elif 'REPEATED_SPLIT_ALIGNMENT_PATTERN' in flags:words.append('repeated alignment pattern')
    if 'CONTROL_BREAKPOINT_SPLIT_EVIDENCE' in flags:words.append('control breakpoint match')
    return '; '.join(words) or 'No selected review flag'


def dna_row(ax,sequence,classes,y,fontsize=8.3):
    start=0
    while start<len(classes):
        end=start+1
        while end<len(classes) and classes[end]==classes[start]:end+=1
        ax.add_patch(Rectangle((start-.5,y-.38),end-start,.76,facecolor=FILLS[classes[start]],edgecolor='none',zorder=0))
        start=end
    for i,base in enumerate(sequence):
        ax.text(i,y,base,ha='center',va='center',fontfamily='DejaVu Sans Mono',fontsize=fontsize,color='black')


def sequence_window(read,width=93):
    start=read['junction_midpoint']-46;seq=[];classes=[]
    for i in range(start,start+width):
        seq.append(read['sequence'][i] if 0<=i<len(read['sequence']) else '·')
        classes.append(base_class(read,i))
    return ''.join(seq),classes,start


def candidate_page(event,total):
    c=event['candidate'];fig=plt.figure(figsize=(11.7,7.7),facecolor='white')
    fig.text(.05,.952,c['sample'],fontsize=24,fontweight='bold')
    fig.text(.05,.900,symbol(c['gene_a'])+' — '+symbol(c['gene_b']),fontsize=18,fontstyle='italic')
    fig.text(.95,.955,f'Supplementary Figure 1 · {event["number"]}/{total}',ha='right',fontsize=9)
    fig.text(.05,.833,'A',fontsize=14,fontweight='bold')
    fig.text(.085,.833,'Split reads',fontsize=12,fontweight='bold')
    reads=event['reads'];n=len(reads)
    ax=fig.add_axes([.06,.49,.88,.30]);ax.set_xlim(-13,113);ax.set_ylim(-1.25,n+.6);ax.axis('off')
    for x,label in [(-12.4,'Read'),(46,'DNA'),(101,'MAPQ A/B')]:ax.text(x,n+.3,label,fontsize=8.5,ha='left' if x==-12.4 else 'center',fontweight='bold')
    for i,read in enumerate(reads):
        y=n-1-i;seq,classes,_=sequence_window(read)
        selected=read['evidence_id']==event['representative_evidence_id']
        ax.text(-12.4,y,read['read_label'],va='center',fontsize=9,fontweight='bold' if selected else 'normal')
        dna_row(ax,seq,classes,y,fontsize=8.5)
        ax.text(101,y,f'{read["mapq_a"]}/{read["mapq_b"]}',ha='center',va='center',fontsize=8.5)
    ax.plot([45.5,45.5],[-.45,n-.55],color='#313131',linewidth=.65,linestyle=(0,(2,3)),zorder=4)
    for x,label in [(0.5,'−45'),(15.5,'−30'),(30.5,'−15'),(45.5,'0'),(60.5,'+15'),(75.5,'+30'),(90.5,'+45')]:ax.text(x,-1.04,label,ha='center',fontsize=8)
    fig.text(.05,.425,'B',fontsize=14,fontweight='bold')
    fig.text(.085,.425,'Six-frame translation',fontsize=12,fontweight='bold')
    rep=next(r for r in reads if r['evidence_id']==event['representative_evidence_id'])
    window=event['translation_window'];dna=window['sequence'];classes=[base_class(rep,q) for q in range(window['start_0based'],window['end_0based'])]
    tx=fig.add_axes([.06,.06,.88,.33]);tx.set_xlim(-13,113);tx.set_ylim(-.6,7.8);tx.axis('off')
    for strand,base_y in [('+',7),('-',3)]:
        seq=dna if strand=='+' else reverse_complement(dna);colors=classes if strand=='+' else classes[::-1]
        tx.text(-12.4,base_y,'DNA '+strand,fontsize=10,va='center',fontweight='bold')
        dna_row(tx,seq,colors,base_y,fontsize=8.5)
        for frame in [f for f in event['frames'] if f['strand']==strand]:
            y=base_y-1-frame['offset'];tx.text(-12.4,y,frame['frame'],va='center',fontsize=10,fontweight='bold')
            for i,aa in enumerate(frame['amino_acids']):
                start=frame['offset']+3*i;states=set(colors[start:start+3]);kind=next(iter(states)) if len(states)==1 else 'overlap'
                tx.add_patch(Rectangle((start-.5,y-.36),3,.72,facecolor=FILLS[kind],edgecolor='white',linewidth=.35))
                tx.text(start+1,y,aa,ha='center',va='center',fontfamily='DejaVu Sans Mono',fontsize=10.5,color='#A41220' if aa=='*' else 'black',fontweight='bold' if aa=='*' else 'normal')
    return fig


def panel_letter(number):
    """Spreadsheet-style panel letters also work when a later screen has more than 26 events."""
    letters = ""
    while number:
        number, remainder = divmod(number - 1, 26)
        letters = chr(65 + remainder) + letters
    return letters


def locus_label(context):
    positions = context['positions']
    lo, hi = min(positions), max(positions)
    span = f'{lo:,}' if lo == hi else f'{lo:,}–{hi:,}'
    return f"chr{context['chrom']}:{span}"


def compact_sheet(events):
    """Two-column atlas with observed partner alignments on a common read coordinate system."""
    from itertools import groupby

    width, margin, gutter = 884, 12, 16
    panel_width = (width - 2 * margin - gutter) / 2
    font, row_step = 6.55, 7.65
    # The DejaVu Sans Mono 1233/2048 advance keeps base, codon and alignment geometry identical.
    advance = font * 1233 / 2048
    pairs = [events[i:i+2] for i in range(0, len(events), 2)]
    row_heights = [48 + row_step * (max(len(e['reads']) for e in pair) + 8) for pair in pairs]
    top = 22
    height = top + sum(row_heights) + 6 * (len(pairs) - 1) + 6
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()

    def text(x, y, value, size=font, bold=False, color=TEXT, **kwargs):
        return ax.text(x, y, value, fontsize=size, color=color, va='center',
                       fontweight='bold' if bold else 'normal', **kwargs)

    def segment(x, y, count, color):
        ax.add_patch(Rectangle((x, y - row_step*.45), count*advance, row_step*.90, lw=0, fc=color))

    def bases(x, y, seq, classes):
        cursor = 0
        for state, run in groupby(classes):
            count = sum(1 for _ in run)
            if state != 'outside':
                segment(x + cursor*advance, y, count, FILLS[state])
            cursor += count
        text(x, y, seq, fontfamily='DejaVu Sans Mono')

    def peptide_row(x, y, frame, classes):
        peptide, offset = frame['amino_acids'], frame['offset']
        # Only junction-crossing or unaligned codons are shaded in the protein rows.
        for i in range(len(peptide)):
            start = offset+3*i
            states = set(classes[start:start+3])
            state = next(iter(states)) if len(states) == 1 else 'overlap'
            if state in ('gap','overlap'):
                segment(x+start*advance, y, 3, FILLS[state])
        start = 0
        for stop, run in groupby(peptide, key=lambda aa: aa == '*'):
            residues = list(run)
            text(x+(offset+1+3*start)*advance, y, '  '.join(residues),
                 fontfamily='DejaVu Sans Mono', bold=stop, color='#983B25' if stop else TEXT)
            start += len(residues)

    def pointer(x, y):
        ax.add_patch(Polygon([[x-2.7,y-4.0],[x+2.7,y-4.0],[x,y]], closed=True,
                             fc=JUNCTION, ec='#282828', lw=.38, zorder=5))

    def partner_tracks(x, y, read, event):
        # Two tracks show the actual CIGAR-derived intervals clipped to this 93-base window.
        seq, _, start = sequence_window(read)
        center = x+46*advance
        text(x, y-7.4, locus_label(event['contexts']['a']), 7.1)
        text(x+len(seq)*advance, y-7.4, locus_label(event['contexts']['b']), 7.1, ha='right')
        ax.plot([x,x+len(seq)*advance],[y,y],color='#363636',lw=.45,zorder=1)
        for side, offset in [('a',-1.5),('b',1.5)]:
            left=max(0, min(len(seq), read[side+'_query_start']-start))
            right=max(0, min(len(seq), read[side+'_query_end']-start))
            if right>left:
                ax.add_patch(Rectangle((x+left*advance,y+offset-1.55),(right-left)*advance,3.1,
                                       fc=PARTNER[side],ec='#202020',lw=.44,zorder=3))
        pointer(center,y-3.2)

    key_x = (width - 303) / 2
    for name,state,step in [('First gene','a',52),('Second gene','b',65),('Overlap','overlap',48),('Unaligned','gap',54)]:
        ink = PARTNER.get(state,FILLS[state])
        ax.add_patch(Rectangle((key_x,7.9),8,5.9,lw=.43,ec=TEXT,fc=ink))
        text(key_x+11,10.8,name,7.6)
        key_x += step
    pointer(key_x+3,14.0)
    text(key_x+10,10.8,'Junction center',7.6)

    panels=[]
    for pair, panel_height in zip(pairs,row_heights):
        for col,event in enumerate(pair):
            x=margin+col*(panel_width+gutter)
            c, reads=event['candidate'], event['reads']
            letter=panel_letter(event['number'])
            text(x,top+5.8,letter,13.1,True)
            tint = '#176d86' if c['role']=='control' else '#5e418b'
            ax.plot([x,x+panel_width], [top-4]*2, lw=.82, color=tint, solid_capstyle='butt')
            text(x+19,top+5.8,symbol(c['gene_a'])+'  /  '+symbol(c['gene_b']),10.5,True,fontstyle='italic')
            n=int(c['split_templates'])
            sample=c['sample']+(' (control)' if c['role']=='control' else '')
            text(x+panel_width,top+6.0,f'{sample}   ·   {n} templates',8.25,True,color=tint,ha='right')
            sx=x+32
            qx=x+panel_width-10.4
            rep=next(r for r in reads if r['evidence_id']==event['representative_evidence_id'])
            partner_tracks(sx,top+24,rep,event)
            text(x,top+34.6,'Read',6.9,True)
            text(qx,top+34.6,'MAPQ',6.9,True,ha='center')
            for offset,mark in [(-45,'−45'),(0,'0'),(45,'+45')]:
                text(sx+(46+offset)*advance,top+34.6,mark,6.65,ha='center')
            y=top+43.1
            for read in reads:
                seq,classes,_=sequence_window(read)
                text(x,y,read['read_label'],6.85,read['evidence_id']==event['representative_evidence_id'])
                bases(sx,y,seq,classes)
                text(qx,y,f"{read['mapq_a']}/{read['mapq_b']}",6.65,ha='center')
                y+=row_step
            center=sx+46*advance
            ax.plot([center,center],[top+43.1-row_step*.46,y-row_step*.54],color='#333333',
                    lw=.46,ls=(0,(1.0,1.8)),zorder=4)
            window=event['translation_window']
            states=[base_class(rep,q) for q in range(window['start_0based'],window['end_0based'])]
            y+=2.4
            for strand in ['+','-']:
                seq=window['sequence'] if strand=='+' else reverse_complement(window['sequence'])
                colors=states if strand=='+' else states[::-1]
                text(x,y,'DNA '+('+' if strand=='+' else '−'),6.95,True)
                bases(sx,y,seq,colors)
                y+=row_step
                for frame in (f for f in event['frames'] if f['strand']==strand):
                    text(x,y,frame['frame'].replace('-','−'),6.75)
                    peptide_row(sx,y,frame,colors)
                    y+=row_step
                y+=1.4
            panels.append(dict(panel=letter,event_id=c['event_id'],
                               box=[x-2,top-5,x+panel_width+2,y-row_step+3]))
        top+=panel_height+6
    return fig,panels


def figure_legend(events):
    total_templates=sum(int(e['candidate']['split_templates']) for e in events)
    total_reads=sum(len(e['reads']) for e in events)
    total_mates=sum(len(e['mate_only_reads']) for e in events)
    general=(f'Supplementary Figure 1. Read evidence and genomic translation previews for {len(events)} strong DNA rearrangement candidates from the completed study screen. '
        f'The panels show {total_reads} split-read ends from {total_templates} distinct read-name/read-group templates. {total_mates} additional paired-only mates are documented in the per-panel legend and full sequence exports. '
        f'Panels A–{panel_letter(len(events))} contain one candidate each in reading order, across each row. The upper block shows the observed junction-centered read sequences. The bold read label identifies the translation source in the lower block. Blue and green identify the first and second genes in alphabetical display order. The two outlined tracks show aligned segments of the bold read within the displayed window. The coordinate labels give each partner’s observed breakend position or range (GRCh38, 1-based). The orange triangle marks the read junction center. This order does not establish transcript direction. Violet bases retain the split-alignment overlap and its breakpoint uncertainty; grey bases are unaligned. Dots mark positions outside a sequenced read. The dashed line and relative nucleotide positions are centered on the alignment overlap or gap, separately for each read; rows are not a multiple-sequence alignment. MAPQ A/B gives the mapping quality for each partner. Read-end labels sharing a template ID belong to the same read-name/read-group template; distinct names do not prove independent molecules. '
        'The lower block shows all six standard-code translations of one observed 93-nt genomic DNA window, without assembly of a synthetic consensus. DNA− is the reverse complement; all peptide rows read left to right. Frame labels +1/+2/+3 and −1/−2/−3 use offsets 0/1/2 nt relative to the corresponding displayed DNA strand. An asterisk denotes a stop codon and X an unresolved codon. Violet peptide boxes identify codons spanning the junction or its uncertain alignment interval. No splice model, expressed transcript, protein reading frame or unique fusion protein is established by these genomic reads. '
        'All current breakends are intronic except one UTR flank in the supplied RefGene annotation; no direct coding-exon-to-coding-exon junction was found. The support score is a heuristic rank, not a probability. Control samples, control matches, repeated alignment patterns and single geometries retain their original review flags below. Repeated geometry is not proof of PCR duplication. Coordinates are hg38/GRCh38, adjacent aligned bases, 1-based. The current panels comprise 13 FFPE candidates and one Fresh Illumina control; no ONT candidate met the strong threshold. The ongoing benchmark runs are separate from this completed screen.')
    paragraphs=[general]
    for e in events:
        c=e['candidate'];w=e['translation_window'];cohort={'FFPE':'FFPE','Illumina_fresh':'Fresh Illumina','ONT':'ONT'}.get(c['collection'],c['collection'])
        text=f'Panel {panel_letter(e["number"])} — {c["sample"]}, {symbol(c["gene_a"])} / {symbol(c["gene_b"])} (source {c["gene_pair"]}). {cohort}; role: {c["role"]}. Support: {c["split_templates"]} distinct split templates, {len(e["reads"])} split-read ends; score {c["score"]}/100. '
        for side in 'ab':
            x=e['contexts'][side];positions=x['positions'];p=f'{min(positions):,}' if len(positions)==1 else f'{min(positions):,}–{max(positions):,}'
            text+=f'{x["gene"]}: chr{x["chrom"]}:{p}, strand {"/".join(x["gene_strands"])}, {", ".join(x["features"])}, {x["transcript_count"]} overlapping RefSeq transcripts. '
        text+=f'Translation source: {e["representative_read"]}, normalized read bases {w["start_0based"]+1}–{w["end_0based"]}. Review: {compact_flag(c)}. '
        if e['mate_only_reads']:
            text+='Additional paired-only mates (no split junction observed in these ends): '+ '; '.join(f'{m["template_id"]}/R{m["read_end"]}, {m["primary_chrom"]}:{m["primary_start_1based"]:,}–{m["primary_end_1based"]:,}, MAPQ {m["primary_mapq"]}' for m in e['mate_only_reads'])+'. '
        text+=e['protein_interpretation']+'.'
        paragraphs.append(text)
    paragraphs.append('Format references: SAM specification https://samtools.github.io/hts-specs/SAMv1.pdf ; UCSC genePred https://genome.ucsc.edu/FAQ/FAQformat ; NCBI genetic code 1 https://www.ncbi.nlm.nih.gov/Taxonomy/Utils/wprintgc.cgi .')
    return paragraphs


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dpi',type=int,default=600);a=p.parse_args()
    output=SUPP1/'strong_fusions';data_dir=output/'data';pages=output/'pages';pages.mkdir(parents=True,exist_ok=True)
    data=json.loads((data_dir/'strong_fusion_reads.json').read_text());receipt=json.loads((data_dir/'extraction_manifest.json').read_text())
    if sha(data_dir/'strong_fusion_reads.json')!=receipt['outputs']['strong_fusion_reads.json']:raise ValueError('Extracted-data checksum mismatch')
    events=data['events'];exports=[];dest=SUPP1/'Supplementary_Figure_1.pdf';temporary=dest.with_name('.'+dest.stem+'-'+uuid.uuid4().hex+'.pdf')
    for e in events:
        c=e['candidate'];stem=f'{e["number"]-1:02d}_{c["collection"]}_{c["sample"]}_{c["gene_a"]}__{c["gene_b"]}';stem=re.sub(r'[^A-Za-z0-9_.-]','_',stem)
        fig=candidate_page(e,len(events))
        for ext in ['pdf','svg','png']:
            target=pages/(stem+'.'+ext);temp=target.with_name('.'+target.stem+'-'+uuid.uuid4().hex+'.'+ext);fig.savefig(temp,dpi=a.dpi);temp.replace(target)
        plt.close(fig);exports.append(dict(number=e['number'],event_id=c['event_id'],title=c['sample']+' | '+symbol(c['gene_a'])+' / '+symbol(c['gene_b']),stem=stem))
        print('Rendered',stem,flush=True)
    sheet, panels = compact_sheet(events)
    sheet.savefig(temporary, metadata={'Title':'Supplementary Figure 1. Candidate DNA rearrangements'})
    temporary.replace(dest)
    png = dest.with_suffix('.png')
    tmp_png = png.with_name('.'+png.stem+'-'+uuid.uuid4().hex+'.png')
    sheet.savefig(tmp_png, dpi=450)
    tmp_png.replace(png)
    plt.close(sheet)
    paragraphs=figure_legend(events);legend=SUPP1/'legends/Supplementary_Figure_1_legend.txt';legend.parent.mkdir(exist_ok=True);legend.write_text('\n\n'.join(paragraphs)+'\n')
    legend_html='<section id="figure-legend"><h2>Figure legend</h2>'+''.join('<p>'+html.escape(x)+'</p>' for x in paragraphs)+'</section>'
    cards=[]
    for entry in exports:
        stem=html.escape(entry['stem']);title=html.escape(entry['title'])
        cards.append(f'<article><h2>{entry["number"]:02d} · {title}</h2><p><a href="pages/{stem}.pdf">PDF</a> · <a href="pages/{stem}.svg">SVG</a> · <a href="pages/{stem}.png">{a.dpi}-dpi PNG</a></p><a href="pages/{stem}.svg"><img src="pages/{stem}.png" alt="{title}"></a></article>')
    doc='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Supplementary Figure 1</title><style>body{font:16px/1.5 system-ui;color:#000;background:#fff;max-width:1400px;margin:25px auto;padding:0 20px}img{width:100%;height:auto}article,section{border-top:1px solid #bbc6d0;margin-top:32px;padding-top:16px}a{color:#005b92}</style><h1>Supplementary Figure 1</h1><p><a href="../Supplementary_Figure_1.pdf">Single-page PDF</a> · <a href="../Supplementary_Figure_1.png">Full-resolution PNG</a> · <a href="#figure-legend">Figure legend</a> · <a href="../legends/Supplementary_Figure_1_legend.txt">Legend text</a> · <a href="../reports/latest.html">Fusion screening report</a> · <a href="data/supporting_reads.fasta">Supporting sequences</a> · <a href="data/six_frame_translation.csv">Translations</a></p>'+''.join(cards)+legend_html+'</html>'
    (output/'index.html').write_text(doc)
    paths=[dest,png,legend,output/'index.html',*sorted(pages.iterdir())]
    manifest={'status':'complete','created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'figure':'Supplementary Figure 1','candidate_count':len(events),'atlas_pages':1,'overview_panels':panels,'overview_png_dpi':450,'sequence_font_pt':6.55,'per_page_png_dpi':a.dpi,'sample_code_position':'upper right of overview panel, upper left of detail view','footnotes_present':False,'explanatory_annotations':'separate figure legend','paired_only_mates_location':'figure legend and sequence exports','extraction_manifest_sha256':sha(data_dir/'extraction_manifest.json'),'plot_script_sha256':sha(Path(__file__)),'matplotlib_version':matplotlib.__version__,'pages':exports,'outputs':{str(f.relative_to(SUPP1)):{'sha256':sha(f),'bytes':f.stat().st_size} for f in paths}}
    write_json(output/'figure_manifest.json',manifest);print('Figure:',dest,flush=True)
if __name__=='__main__':main()
