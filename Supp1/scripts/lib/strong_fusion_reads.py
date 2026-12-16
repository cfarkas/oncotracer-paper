#!/usr/bin/env python3
"""Recover strong-candidate reads without altering BAMs; annotate local DNA translations."""
from __future__ import annotations
import argparse,collections,csv,datetime as dt,hashlib,json,statistics,sys
from pathlib import Path
import pysam
from Bio.Data import CodonTable
SUPP1=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(SUPP1))
from fusion_analysis import segment,identity,digest,canonical_chrom
from supplementary_data import write_json
DNA_COMPLEMENT=str.maketrans('ACGTRYMKBDHVNacgtrymkbdhvn','TGCAYRKMVHDBNtgcayrkmvhdbn')

def reverse_complement(sequence):return sequence.translate(DNA_COMPLEMENT)[::-1]

def read_end(read):return '1' if read.is_read1 else '2' if read.is_read2 else '0'

def forward_sequence(read):
    """Return original sequencing orientation, including explicit missing hard clips."""
    sequence=read.get_forward_sequence()
    if sequence is None:raise ValueError('Missing BAM SEQ: '+read.query_name)
    qualities=list(read.get_forward_qualities()) if read.query_qualities is not None else [None]*len(sequence)
    cigar=read.cigartuples or []
    left=cigar[0][1] if cigar and cigar[0][0]==5 else 0
    right=cigar[-1][1] if cigar and cigar[-1][0]==5 else 0
    if read.is_reverse:left,right=right,left
    return 'N'*left+sequence.upper()+'N'*right,[None]*left+qualities+[None]*right

def normalized_split(evidence,sequence,qualities):
    a=segment(evidence['chrom_a'],int(evidence['alignment_start_a_1based'])-1,evidence['alignment_strand_a'],evidence['cigar_a'],int(evidence['mapq_a']))
    b=segment(evidence['chrom_b'],int(evidence['alignment_start_b_1based'])-1,evidence['alignment_strand_b'],evidence['cigar_b'],int(evidence['mapq_b']))
    if a.qlength!=len(sequence) or b.qlength!=len(sequence):raise ValueError('Sequence/CIGAR length mismatch')
    reverse=(a.qstart,a.qend)>(b.qstart,b.qend)
    length=len(sequence)
    if reverse:
        sequence=reverse_complement(sequence);qualities=qualities[::-1]
        qa=(length-a.qend,length-a.qstart);qb=(length-b.qend,length-b.qstart)
        sa='+' if a.strand=='-' else '-';sb='+' if b.strand=='-' else '-'
    else:qa=(a.qstart,a.qend);qb=(b.qstart,b.qend);sa=a.strand;sb=b.strand
    gap=qb[0]-qa[1]
    if gap!=int(evidence['query_gap_bases']):raise ValueError('Normalized junction gap differs from source evidence')
    return dict(sequence=sequence,qualities=qualities,display_reverse_complemented=reverse,a_query_start=qa[0],a_query_end=qa[1],b_query_start=qb[0],b_query_end=qb[1],display_strand_a=sa,display_strand_b=sb,query_gap=gap,junction_midpoint=(qa[1]+qb[0])//2,overlap_start=min(qa[1],qb[0]),overlap_end=max(qa[1],qb[0]))

def six_frames(sequence):
    # These translations describe possible local reading frames. RNA or protein evidence is needed to establish expression.
    table=CodonTable.unambiguous_dna_by_id[1];results=[]
    for strand,seq in [('+',sequence),('-',reverse_complement(sequence))]:
        for offset in range(3):
            codons=[seq[i:i+3] for i in range(offset,len(seq)-2,3)]
            aa=''.join(table.forward_table.get(c,'*' if c in table.stop_codons else 'X') for c in codons)
            results.append(dict(frame=strand+str(offset+1),offset=offset,strand=strand,codons=codons,amino_acids=aa))
    return results

def annotation_rows(path,genes):
    out=collections.defaultdict(list)
    for line in Path(path).open():
        fields=line.rstrip().split('\t');o=1 if fields[0].isdigit() else 0
        gene=fields[o+11]
        if gene not in genes:continue
        out[gene].append(dict(transcript=fields[o],gene=gene,chrom=canonical_chrom(fields[o+1]),strand=fields[o+2],tx_start=int(fields[o+3]),tx_end=int(fields[o+4]),cds_start=int(fields[o+5]),cds_end=int(fields[o+6]),exons=list(zip(map(int,fields[o+8].rstrip(',').split(',')),map(int,fields[o+9].rstrip(',').split(','))))))
    return out

def feature_at(transcript,position_1based):
    pos=position_1based-1
    if not transcript['tx_start']<=pos<transcript['tx_end']:return 'outside_transcript'
    if not any(a<=pos<b for a,b in transcript['exons']):return 'intron'
    if transcript['cds_start']==transcript['cds_end']:return 'noncoding_exon'
    return 'coding_exon' if transcript['cds_start']<=pos<transcript['cds_end'] else 'UTR'

def gene_context(candidate,evidence,annotations,side):
    gene=candidate['gene_'+side];chrom=candidate['chrom_'+side]
    positions=sorted({int(r['breakend_'+side+'_1based']) for r in evidence if r['evidence_type']=='split_read'})
    rows=[]
    for t in annotations[gene]:
        if t['chrom']!=chrom:continue
        features=sorted({feature_at(t,pos) for pos in positions})
        if features==['outside_transcript']:continue
        rows.append(dict(transcript=t['transcript'],strand=t['strand'],coding=t['cds_start']!=t['cds_end'],features=features))
    if not rows:raise ValueError('Missing transcript context: '+gene)
    features=sorted({f for r in rows for f in r['features']})
    return dict(gene=gene,chrom=chrom,positions=positions,features=features,transcript_count=len(rows),coding_transcript_count=sum(t['coding'] for t in rows),gene_strands=sorted({t['strand'] for t in rows}),transcripts=rows)

def merge_intervals(intervals):
    result=[]
    for lo,hi in sorted(intervals):
        if result and lo<=result[-1][1]:result[-1][1]=max(result[-1][1],hi)
        else:result.append([lo,hi])
    return result

def recover_reads(bam_path,evidence):
    required=set();windows=collections.defaultdict(list)
    for e in evidence:
        ends=['1','2'] if e['evidence_type']=='discordant_pair' else [e['read_end']]
        required.update((e['read_group'],e['read_name'],end) for end in ends)
        for side in 'ab':
            windows[e['chrom_'+side]].append((max(0,int(e['alignment_start_'+side+'_1based'])-501),int(e['alignment_end_'+side+'_1based'])+500))
    found={};secondary=[]
    with pysam.AlignmentFile(bam_path,'rb',threads=1) as bam:
        chroms={canonical_chrom(name):name for name in bam.references}
        def keep(read):
            key=(read.get_tag('RG') if read.has_tag('RG') else '',read.query_name,read_end(read))
            if key not in required:return
            if read.is_secondary or read.is_supplementary:
                secondary.append(read);return
            if key in found and found[key].to_string()!=read.to_string():raise ValueError('Multiple primary alignments for '+str(key))
            found[key]=read
        for chrom,intervals in windows.items():
            for lo,hi in merge_intervals(intervals):
                for read in bam.fetch(chroms[chrom],lo,hi):keep(read)
        # Rare complex SA records can have their primary mapping on a third locus.
        if required-set(found):
            for read in list(secondary):
                if not read.has_tag('SA'):continue
                for entry in read.get_tag('SA').rstrip(';').split(';'):
                    chrom,pos,*_=entry.split(',')
                    for other in bam.fetch(chrom,max(0,int(pos)-2),int(pos)+1):keep(other)
        missing=required-set(found)
        if missing:raise ValueError('Required primary reads not recovered: '+str(sorted(missing)))
        result={}
        for key,read in found.items():
            seq,qual=forward_sequence(read)
            result[key]=dict(read_group=key[0],read_name=key[1],read_end=key[2],forward_sequence=seq,forward_qualities=qual,flag=read.flag,cigar=read.cigarstring,chrom=read.reference_name,start_1based=read.reference_start+1,end_1based=read.reference_end,mapq=read.mapping_quality,sa=read.get_tag('SA') if read.has_tag('SA') else '',nm=read.get_tag('NM') if read.has_tag('NM') else None)
    return result

def write_csv(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def build(output,source,annotation):
    output.mkdir(parents=True,exist_ok=True)
    m=json.loads((source/'run_manifest.json').read_text())
    for name in ['strong_fusion_candidates.csv','candidate_read_evidence.csv','sample_status.csv']:
        if digest(source/name)!=m['outputs'][name]['sha256']:raise ValueError('Input checksum mismatch: '+name)
    candidates=list(csv.DictReader((source/'strong_fusion_candidates.csv').open()))
    if not candidates:raise ValueError('No strong candidates')
    ids={c['event_id'] for c in candidates}
    evidence=[r for r in csv.DictReader((source/'candidate_read_evidence.csv').open()) if r['event_id'] in ids]
    annotations=annotation_rows(annotation,{c[k] for c in candidates for k in ['gene_a','gene_b']})
    if digest(annotation)!=m['annotation_sha256']:raise ValueError('Gene annotation differs from the screen')
    by_bam=collections.defaultdict(list)
    for e in evidence:by_bam[e['bam']].append(e)
    found={};bam_sources=[]
    for bam,items in by_bam.items():
        before=identity(Path(bam));index=Path(bam+'.bai')
        if not index.is_file():index=Path(bam).with_suffix('.bai')
        found[bam]=recover_reads(bam,items)
        if identity(Path(bam))!=before:raise ValueError('BAM changed during extraction')
        bam_sources.append(dict(bam=before,index=identity(index),index_sha256=digest(index)))
    events=[];sequence_rows=[];annotation_export=[];translation_rows=[]
    for number,candidate in enumerate(candidates,1):
        own=[e for e in evidence if e['event_id']==candidate['event_id']]
        splits=[e for e in own if e['evidence_type']=='split_read']
        templates=sorted({(e['read_group'],e['read_name']) for e in splits})
        if len(templates)!=int(candidate['split_templates']):raise ValueError('Template count mismatch')
        template_ids={key:f'T{i+1:02d}' for i,key in enumerate(templates)}
        reads=[];seen=set()
        for e in splits:
            key=(e['read_group'],e['read_name'],e['read_end']);record=found[e['bam']][key]
            if record['flag']!=int(e['primary_read_flag']) or record['cigar']!=e['original_cigar'] or record['sa']!=e['sa_tag']:
                raise ValueError('Recovered read does not exactly match original split evidence: '+str(key))
            norm=normalized_split(e,record['forward_sequence'],record['forward_qualities'])
            tid=template_ids[key[:2]];label=tid+'/R'+key[2]
            row=dict(evidence_id=e['evidence_id'],template_id=tid,read_label=label,read_name=key[1],read_group=key[0],read_end=key[2],mapq_a=int(e['mapq_a']),mapq_b=int(e['mapq_b']),anchor_a=int(e['anchor_bases_a']),anchor_b=int(e['anchor_bases_b']),breakend_a=int(e['breakend_a_1based']),breakend_b=int(e['breakend_b_1based']),cigar_a=e['cigar_a'],cigar_b=e['cigar_b'],**norm)
            row['mean_base_quality']=statistics.mean(q for q in norm['qualities'] if q is not None)
            reads.append(row)
            seen.add(key)
        reads.sort(key=lambda r:(r['template_id'],r['read_end'],r['evidence_id']))
        for e in own:
            ends=['1','2'] if e['evidence_type']=='discordant_pair' else [e['read_end']]
            for end in ends:
                key=(e['read_group'],e['read_name'],end);r=found[e['bam']][key]
                marker=(candidate['event_id'],*key)
                if any(x.get('_key')==marker for x in sequence_rows):continue
                sequence_rows.append(dict(_key=marker,event_id=candidate['event_id'],library_id=candidate['library_id'],gene_pair=candidate['gene_pair'],template_id=template_ids[key[:2]],read_group=key[0],read_name=key[1],read_end=end,read_flag=r['flag'],primary_chrom=r['chrom'],primary_start_1based=r['start_1based'],primary_end_1based=r['end_1based'],primary_cigar=r['cigar'],primary_mapq=r['mapq'],forward_sequence=r['forward_sequence'],forward_qualities=','.join('NA' if q is None else str(q) for q in r['forward_qualities']),split_evidence_present=key in seen))
        # Select one observed read deterministically; never assemble a synthetic fusion.
        def quality(r):
            center=r['junction_midpoint'];covered=min(46,center)+min(47,len(r['sequence'])-center)
            return (-covered,-min(r['mapq_a'],r['mapq_b']),-r['mean_base_quality'],-min(r['anchor_a'],r['anchor_b']),r['read_label'])
        representative=min(reads,key=quality);center=representative['junction_midpoint']
        start=max(0,min(center-46,len(representative['sequence'])-93));end=min(len(representative['sequence']),start+93)
        dna=representative['sequence'][start:end];frames=six_frames(dna)
        contexts={s:gene_context(candidate,own,annotations,s) for s in 'ab'}
        for side,context in contexts.items():
            for tx in context['transcripts']:
                annotation_export.append(dict(dict(event_id=candidate['event_id'],gene=context['gene'],chrom=context['chrom'],breakends_1based=';'.join(map(str,context['positions'])),**tx),features=';'.join(tx['features'])))
        for frame in frames:translation_rows.append(dict(event_id=candidate['event_id'],gene_pair=candidate['gene_pair'],read_label=representative['read_label'],normalized_query_start_0based=start,normalized_query_end_0based=end,dna_window=dna,frame=frame['frame'],amino_acids=frame['amino_acids'],interpretation='six-frame translation of an observed genomic DNA window; not an inferred expressed fusion protein'))
        event=dict(number=number,candidate=candidate,reads=reads,contexts=contexts,representative_read=representative['read_label'],representative_evidence_id=representative['evidence_id'],translation_window=dict(sequence=dna,start_0based=start,end_0based=end,overlap_start=representative['overlap_start']-start,overlap_end=representative['overlap_end']-start,query_gap=representative['query_gap']),frames=frames,coding_exon_pair_possible=all('coding_exon' in contexts[s]['features'] for s in 'ab'),protein_interpretation=('Coding-exon annotations exist on both sides; transcript frame and splicing are not established' if all('coding_exon' in contexts[s]['features'] for s in 'ab') else 'No direct coding-exon-to-coding-exon junction; protein sequence and splicing are not established'),mate_only_reads=[{k:v for k,v in x.items() if k!='_key'} for x in sequence_rows if x['event_id']==candidate['event_id'] and not x['split_evidence_present']])
        events.append(event)
        print(candidate['library_id'],candidate['gene_pair'],len(templates),'templates,',len(reads),'split read ends, contexts',contexts['a']['features'],contexts['b']['features'],flush=True)
    for row in sequence_rows:row.pop('_key')
    write_csv(output/'supporting_reads.csv',sequence_rows);write_csv(output/'transcript_context.csv',annotation_export);write_csv(output/'six_frame_translation.csv',translation_rows)
    with (output/'supporting_reads.fasta').open('w') as f:
        for r in sequence_rows:f.write('>'+r['event_id']+'|'+r['template_id']+'/R'+r['read_end']+'|original_sequencing_orientation\n'+r['forward_sequence']+'\n')
    with (output/'junction_translations.fasta').open('w') as f:
        for r in translation_rows:f.write('>'+r['event_id']+'|'+r['read_label']+'|frame='+r['frame']+'|hypothetical_genomic_translation\n'+r['amino_acids']+'\n')
    content={'generated_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'source':str(source),'events':events,'method':{'display_orientation':'Alphabetical gene A to gene B; display direction only, not transcript order','read_rows':'Every split-read evidence record; paired-only mate sequences retained in CSV/FASTA','sequence_window':'Each row independently centered at the midpoint of its split-alignment overlap or gap; not a multiple-sequence alignment','translation':'All six frames of a 93-nt observed window from one deterministic high-quality read; standard genetic code 1; no splicing or fusion protein inferred','representative_selection':'Maximum window coverage, minimum partner MAPQ, mean base quality, minimum matching anchor, then read label','genome_build':'GRCh38/hg38','references':['https://samtools.github.io/hts-specs/SAMv1.pdf','https://genome.ucsc.edu/FAQ/FAQformat','https://www.ncbi.nlm.nih.gov/Taxonomy/Utils/wprintgc.cgi']}}
    write_json(output/'strong_fusion_reads.json',content)
    receipt={'status':'complete','generated_utc':content['generated_utc'],'candidate_count':len(events),'split_templates':sum(int(e['candidate']['split_templates']) for e in events),'split_read_evidence_rows':sum(len(e['reads']) for e in events),'recovered_read_end_records':len(sequence_rows),'input_manifest_sha256':digest(source/'run_manifest.json'),'strong_candidates_sha256':digest(source/'strong_fusion_candidates.csv'),'evidence_sha256':digest(source/'candidate_read_evidence.csv'),'annotation':str(annotation),'annotation_sha256':digest(annotation),'bam_sources':bam_sources,'script_sha256':digest(Path(__file__)),'outputs':{p.name:digest(p) for p in output.iterdir() if p.is_file() and p.name!='extraction_manifest.json'}}
    write_json(output/'extraction_manifest.json',receipt)
    print(json.dumps({k:receipt[k] for k in ['status','candidate_count','split_templates','split_read_evidence_rows','recovered_read_end_records']},indent=2))
    return receipt

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=SUPP1/'results/latest');p.add_argument('--output',type=Path,default=SUPP1/'strong_fusions/data');p.add_argument('--annotation',type=Path,default=Path('LocalDisk66e19dbc80814b23/annovar/humandb/hg38_refGene.txt'));a=p.parse_args();build(a.output,a.source.resolve(),a.annotation)
