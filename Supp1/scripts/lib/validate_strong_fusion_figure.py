#!/usr/bin/env python3
"""Independently check plotted read sequences, translations, and figure exports."""
from __future__ import annotations
import csv,datetime as dt,json,math,re,subprocess,sys
from pathlib import Path
from html.parser import HTMLParser
from Bio.Seq import Seq
from PIL import Image
from supplementary_data import SUPP1,sha,write_json,symbol
sys.path.insert(0,str(SUPP1))
from fusion_analysis import identity

ROOT=SUPP1/'strong_fusions'

def main():
    checks=[]
    def check(condition,description):
        if not condition:raise AssertionError(description)
        checks.append(description)
    def table(path):
        with path.open() as f:return list(csv.DictReader(f))
    data=ROOT/'data';content=json.loads((data/'strong_fusion_reads.json').read_text());events=content['events']
    extract=json.loads((data/'extraction_manifest.json').read_text());figure=json.loads((ROOT/'figure_manifest.json').read_text());source=Path(content['source'])
    check(extract['script_sha256']==sha(SUPP1/'scripts/lib/strong_fusion_reads.py'),'Current extraction script matches provenance')
    check(figure['plot_script_sha256']==sha(SUPP1/'scripts/lib/plot_strong_fusions.py'),'Current plotting script matches provenance')
    check(figure['extraction_manifest_sha256']==sha(data/'extraction_manifest.json'),'Figure references the exact extraction receipt')
    for name,digest in extract['outputs'].items():check(sha(data/name)==digest,'Extracted output checksum: '+name)
    for name,record in figure['outputs'].items():check(sha(SUPP1/name)==record['sha256'],'Figure output checksum: '+name)
    for name,key in [('run_manifest.json','input_manifest_sha256'),('strong_fusion_candidates.csv','strong_candidates_sha256'),('candidate_read_evidence.csv','evidence_sha256')]:check(sha(source/name)==extract[key],'Unchanged source: '+name)
    check(sha(extract['annotation'])==extract['annotation_sha256'],'Unchanged RefGene annotation')
    for record in extract['bam_sources']:
        for kind in ['bam','index']:check(identity(Path(record[kind]['path']))==record[kind],'Unchanged input identity: '+record[kind]['path'])
        check(sha(record['index']['path'])==record['index_sha256'],'Unchanged BAM index checksum')
    candidates=table(source/'strong_fusion_candidates.csv');evidence=table(source/'candidate_read_evidence.csv')
    check({c['event_id'] for c in candidates}=={e['candidate']['event_id'] for e in events},'Every strong candidate is plotted exactly once')
    check(len(events)==len(candidates)==len(figure['pages']),'Candidate and output page counts agree')
    reads=table(data/'supporting_reads.csv');translations=table(data/'six_frame_translation.csv')
    readmap={(r['event_id'],r['read_group'],r['read_name'],r['read_end']):r for r in reads}
    check(len(readmap)==len(reads),'No duplicate exported read-end records')
    template_keys={(r['library_id'],r['read_group'],r['read_name']) for r in reads if r['split_evidence_present']=='True'}
    check(len(template_keys)==extract['split_templates'],'Global distinct-template count matches extraction')
    check(len(reads)==extract['recovered_read_end_records'],'Recovered read-end count matches extraction')
    check(len(translations)==6*len(events),'Six translations are exported for every candidate')
    translation_map={(r['event_id'],r['frame']):r for r in translations}
    split_count=0;mate_count=0
    for event in events:
        c=event['candidate'];event_id=c['event_id'];split_count+=len(event['reads']);mate_count+=len(event['mate_only_reads'])
        source_splits={r['evidence_id'] for r in evidence if r['event_id']==event_id and r['evidence_type']=='split_read'}
        check(source_splits=={r['evidence_id'] for r in event['reads']},event_id+': all source split alignments retained')
        check(len({(r['read_group'],r['read_name']) for r in event['reads']})==int(c['split_templates']),event_id+': template support count')
        for r in event['reads']:
            original=readmap[(event_id,r['read_group'],r['read_name'],r['read_end'])]
            seq=Seq(original['forward_sequence'])
            expected=str(seq.reverse_complement() if r['display_reverse_complemented'] else seq)
            check(r['sequence']==expected,event_id+' '+r['read_label']+': exact observed DNA in display orientation')
            q=[None if x=='NA' else int(x) for x in original['forward_qualities'].split(',')]
            check(r['qualities']==(q[::-1] if r['display_reverse_complemented'] else q),event_id+' '+r['read_label']+': original qualities retained')
        rep=next(r for r in event['reads'] if r['evidence_id']==event['representative_evidence_id'])
        window=event['translation_window'];dna=window['sequence']
        check(dna==rep['sequence'][window['start_0based']:window['end_0based']],event_id+': translated window comes from one observed read')
        check({f['frame'] for f in event['frames']}=={'+1','+2','+3','-1','-2','-3'},event_id+': all six frames represented')
        for f in event['frames']:
            seq=Seq(dna) if f['strand']=='+' else Seq(dna).reverse_complement()
            seq=seq[f['offset']:];seq=seq[:len(seq)//3*3]
            independent=str(seq.translate(table=1))
            check(f['amino_acids']==independent==translation_map[(event_id,f['frame'])]['amino_acids'],event_id+' '+f['frame']+': independent Bio.Seq translation agrees')
        check(event['coding_exon_pair_possible']==all('coding_exon' in event['contexts'][s]['features'] for s in 'ab'),event_id+': coding interpretation agrees with annotation')
    check(split_count==extract['split_read_evidence_rows'],'All split-read ends are represented')
    check(split_count+mate_count==len(reads),'All paired-only mates are represented')
    atlas=SUPP1/'Supplementary_Figure_1.pdf'
    info=subprocess.check_output(['pdfinfo',str(atlas)],text=True)
    pages=int(re.search(r'^Pages:\s+(\d+)',info,re.M).group(1))
    check(pages==figure['atlas_pages']==1,'Complete atlas is a single PDF page')
    panels=figure['overview_panels']
    check([p['event_id'] for p in panels]==[e['candidate']['event_id'] for e in events],
          'The single page contains all strong candidates in source order')
    with Image.open(atlas.with_suffix('.png')) as im:
        check(all(abs(v-figure['overview_png_dpi'])<1 for v in im.info['dpi']), 'Whole-atlas PNG resolution')
    page_texts=[]
    for event, entry, panel in zip(events,figure['pages'],panels,strict=True):
        x0,y0,x1,y1=panel['box']
        args=['pdftotext','-layout','-r','72','-x',str(math.floor(x0)),'-y',str(math.floor(y0)),
              '-W',str(math.ceil(x1)-math.floor(x0)),'-H',str(math.ceil(y1)-math.floor(y0)),str(atlas),'-']
        cropped=subprocess.check_output(args,text=True)
        compact=re.sub(r'\s+', '', cropped)
        check(all(symbol(name) in cropped for name in [event['candidate']['sample'],event['candidate']['gene_a'],event['candidate']['gene_b']]),
              panel['panel']+': specimen and both partner genes in the single-page PDF')
        for side in ('a','b'):
            context=event['contexts'][side]
            low,high=min(context['positions']),max(context['positions'])
            coordinate=f"chr{context['chrom']}:{low:,}"
            if low!=high:
                coordinate+=f"–{high:,}"
            check(coordinate in compact,panel['panel']+' '+side+': genomic breakend range present in the main figure')
        check(all(read['read_label'] in cropped for read in event['reads']),panel['panel']+': read identifiers retained')
        for read in event['reads']:
            start=read['junction_midpoint']-46
            expected=''.join(read['sequence'][i] if 0<=i<len(read['sequence']) else '·' for i in range(start,start+93))
            check(expected in compact,panel['panel']+' '+read['read_label']+': all 93 read positions retained')
        check(event['translation_window']['sequence'] in compact,panel['panel']+': observed translation window in main figure')
        for frame in event['frames']:
            check(frame['amino_acids'] in compact,panel['panel']+': complete translation '+frame['frame'])
        page_texts.append(subprocess.check_output(['pdftotext','-layout',str(ROOT/'pages'/(entry['stem']+'.pdf')),'-'],text=True))
    for event,export,page_text in zip(events,figure['pages'],page_texts):
        c=event['candidate'];check(all(symbol(word) in page_text for word in [c['sample'],c['gene_a'],c['gene_b']]),c['event_id']+': PDF candidate heading')
        for r in event['reads']:
            label=r.get('read_label',r['template_id']+'/R'+r['read_end'])
            check(label in page_text,c['event_id']+': PDF read label '+label)
        normalized=re.sub(r'\s+','',page_text)
        check(event['translation_window']['sequence'] in normalized,c['event_id']+': observed DNA exported in PDF')
        for f in event['frames']:check(f['amino_acids'] in normalized,c['event_id']+': peptide '+f['frame']+' exported in PDF')
        with Image.open(ROOT/'pages'/(export['stem']+'.png')) as im:
            check(all(abs(v-figure['per_page_png_dpi'])<1 for v in im.info['dpi']),c['event_id']+': PNG resolution')
        info=subprocess.check_output(['pdfinfo',str(ROOT/'pages'/(export['stem']+'.pdf'))],text=True)
        check(int(re.search(r'^Pages:\s+(\d+)',info,re.M).group(1))==1,c['event_id']+': individual PDF has one page')
    legend=(SUPP1/'legends/Supplementary_Figure_1_legend.txt').read_text()
    check(figure['figure']=='Supplementary Figure 1','Supplementary figure identity')
    check(not any((SUPP1.parent/'Fig2'/name).exists() for name in ['fusion_analysis.py','fusion_classification.py','run_fusions.sh','strong_fusions']), 'Retired fusion work is absent from the new variant Figure 2')
    check(source.parent==SUPP1/'results','Native fusion export is owned by Supp1')
    screening=json.loads((SUPP1/'provenance/current_report.json').read_text())
    check(Path(screening['native_export'])==source,'Screening report and supplementary figure use the same native export')
    check('Supplementary Figure 1' in Path(screening['html']).read_text(),'Current screening report uses supplementary figure identity')
    check(not figure['footnotes_present'] and figure['explanatory_annotations']=='separate figure legend','Legend-only annotation policy')
    for event,export,page_text in zip(events,figure['pages'],page_texts):
        c=event['candidate']
        check('Supplementary Figure 1' in page_text,c['event_id']+': supplementary page label')
        check(page_text.index(c['sample'])<page_text.index(symbol(c['gene_a'])),c['event_id']+': sample code above gene pair')
        check(not any(x in page_text for x in ['Review:','Source:','intronic','RefSeq','No direct coding','not a multiple','protein reading','paired-only','score 100','Frame offsets','Violet peptide']),c['event_id']+': annotations removed from figure')
        check(c['sample'] in legend and c['gene_pair'] in legend and event['representative_read'] in legend,c['event_id']+': sample-specific legend retained')
        for m in event['mate_only_reads']:check(m['template_id']+'/R'+m['read_end'] in legend,c['event_id']+': paired-only mate retained in legend')
    check(all(x in legend for x in ['CONTROL SAMPLE','single alignment pattern','repeated alignment pattern','protein reading frame','standard-code','not a probability','chr21:39,662,098']), 'Review flags, interpretation and coordinate annotations retained in legend')
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for key,url in attrs:
                if key in ['href','src'] and not url.startswith(('https:','http:','#')):check((ROOT/url).exists(),'HTML local link resolves: '+url)
    Links().feed((ROOT/'index.html').read_text())
    result={'status':'passed','validated_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'checks_passed':len(checks),'candidate_count':len(events),'split_templates':len(template_keys),'split_read_ends':split_count,'additional_paired_only_ends':mate_count,'six_frame_translations':len(translations),'atlas_pages':pages,'coding_exon_pair_candidates':sum(e['coding_exon_pair_possible'] for e in events),'validator_sha256':sha(Path(__file__)),'figure_manifest_sha256':sha(ROOT/'figure_manifest.json'),'checks':checks}
    write_json(ROOT/'validation.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='checks'},indent=2))
if __name__=='__main__':main()
