#!/usr/bin/env python3
"""Targeted read recount and gene/function context for cancer VUS review candidates."""
import json,re,statistics,hashlib
from collections import defaultdict
import pysam
from common import *
FUNCTIONS={
'ABCB1':'ATP-dependent membrane transporter, including drug transport.',
'BUB1B':'Spindle checkpoint regulator involved in chromosome segregation.',
'CYSLTR2':'Cysteinyl-leukotriene receptor involved in inflammatory signaling.',
'ERCC3':'TFIIH DNA helicase involved in nucleotide-excision repair and transcription.',
'ETAA1':'ATR activation and replication-stress response.',
'FAT1':'Atypical cadherin involved in cell adhesion, growth regulation and signaling.',
'H1-3':'Linker histone involved in chromatin organization.',
'KAT7':'HBO1-complex histone acetyltransferase involved in replication-origin function.',
'KEAP1':'Regulation of NRF2 and the cellular response to oxidative stress.',
'PCM1':'Centriolar-satellite component involved in centrosomal protein organization.',
'RPS6KB2':'Serine/threonine kinase involved in ribosomal-protein and translation regulation.'}
AA_PROPERTIES={'Ala':'small nonpolar','Arg':'positively charged','Asn':'polar uncharged','Asp':'negatively charged','Cys':'thiol-containing','Gln':'polar uncharged','Glu':'negatively charged','Gly':'small/flexible','His':'ionizable','Ile':'hydrophobic','Leu':'hydrophobic','Lys':'positively charged','Met':'hydrophobic','Phe':'aromatic hydrophobic','Pro':'cyclic','Ser':'polar uncharged','Thr':'polar uncharged','Trp':'aromatic hydrophobic','Tyr':'aromatic/polar','Val':'hydrophobic'}

def main():
    rows=read(ROOT/'source_data/vus_priority_review.tsv')
    inventory={r['sample']:r for r in read(ROOT/'raw_data/variant_annotations/library_inventory.tsv') if r['collection']=='FFPE'}
    gene_data=json.loads((ROOT/'raw_data/references/ncbi_review_genes.json').read_text())['result']
    gene_info={gene_data[u]['name']:gene_data[u] for u in gene_data['uids']}
    refs={r['Hugo Symbol']:r for r in read(ROOT/'raw_data/references/oncokb_cancer_gene_list.tsv')}
    outputs=[];templates_out=[];sources={};alignments={}
    try:
        for row in rows:
            sample=row['sample'];path=ROOT/'raw_data/alignments'/f'{sample}.bam'
            if sample not in alignments:
                alignments[sample]=pysam.AlignmentFile(str(path),'rb')
                sources[sample]=dict(sample=sample,bam=str(path),bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns)
            bam=alignments[sample];chrom=row['chrom'] if row['chrom'] in bam.references else row['chrom'].removeprefix('chr');pos=int(row['pos'])
            assert len(row['ref'])==len(row['alt'])==1,'Current targeted review is for SNVs only'
            assert bam.get_reference_length(chrom)>pos
            observed=defaultdict(list)
            for aln in bam.fetch(chrom,pos-1,pos):
                if aln.is_unmapped or aln.is_secondary or aln.is_supplementary or aln.is_duplicate or aln.is_qcfail or aln.mapping_quality<20:continue
                qp=next((q for q,p in aln.get_aligned_pairs() if p==pos-1),None)
                if qp is None or aln.query_qualities is None or aln.query_qualities[qp]<20:continue
                observed[aln.query_name].append((aln.query_sequence[qp].upper(),int(aln.mapping_quality),int(aln.query_qualities[qp])))
            counts=defaultdict(int);conflicts=0
            for template,observations in observed.items():
                bases={x[0] for x in observations}
                if len(bases)!=1:conflicts+=1;continue
                base=next(iter(bases));status='REF' if base==row['ref'] else 'ALT' if base==row['alt'] else 'OTHER';counts[status]+=1
                templates_out.append(dict(sample=sample,variant_id=row['variant_id'],template_hash=hashlib.sha256(template.encode()).hexdigest()[:20],
                    base=base,allele=status,mapping_quality_min=min(x[1] for x in observations),base_quality_min=min(x[2] for x in observations),overlapping_reads_merged=len(observations)))
            depth=sum(counts.values());alt=counts['ALT'];ref=counts['REF'];other=counts['OTHER']
            read_status='No informative coverage' if depth==0 else 'No alternate template observed' if alt==0 else 'Limited alternate-template support' if depth<10 or alt<3 else 'Passes targeted template-count gate'
            gene=row['cancer_effect_genes'];preferred=row['clinvar_preferred_protein'];m=re.fullmatch(r'p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})',preferred)
            change=(AA_PROPERTIES.get(m[1],m[1])+' → '+AA_PROPERTIES.get(m[3],m[3])) if m else ''
            info=gene_info.get(gene,{})
            outputs.append(dict(**row,biological_function=FUNCTIONS.get(gene,info.get('description','')),
                amino_acid_property_change=change,variant_functional_effect='Unknown; sequence substitution does not establish gain or loss of function.',
                ncbi_gene_url='https://www.ncbi.nlm.nih.gov/gene/'+str(info.get('uid') or refs[gene]['Entrez Gene ID']) if gene in refs else '',
                bam_template_depth=depth,bam_ref_templates=ref,bam_alt_templates=alt,bam_other_templates=other,
                bam_conflicting_templates_excluded=conflicts,bam_alt_fraction=alt/depth if depth else '',bam_read_assessment=read_status,
                bam_validation_status='not_independently_validated',
                imputation_only_in_sources=int(row['observed_call_present']=='0')))
            print(sample,gene,preferred,'BAM templates',dict(counts),'assessment:',read_status,flush=True)
    finally:
        for bam in alignments.values():bam.close()
    write('source_data/vus_targeted_review.tsv',outputs)
    write('source_data/vus_targeted_read_templates.tsv',templates_out,fields=['sample','variant_id','template_hash','base','allele','mapping_quality_min','base_quality_min','overlapping_reads_merged'])
    write('raw_data/variant_effects/bam_review_sources.tsv',list(sources.values()))
    dump('provenance/targeted_review.json',dict(n_review_observations=len(outputs),n_unique_variants=len({r['variant_id'] for r in outputs}),
        n_with_alternate_templates=sum(r['bam_alt_templates']>0 for r in outputs),
        n_passing_template_gate=sum(r['bam_template_depth']>=10 and r['bam_alt_templates']>=3 for r in outputs),
        n_without_informative_coverage=sum(r['bam_template_depth']==0 for r in outputs),
        thresholds='MQ>=20 and BQ>=20; exclude duplicate, secondary, supplementary and QC-failed reads. Merge agreeing overlapping mates by query name; discard conflicting templates.',
        interpretation='A targeted recount of existing alignments, not an independent sequencing experiment or validated clinical assay. Zero coverage is not a reference genotype.',
        gene_function_source='NCBI Gene summaries, with short descriptive paraphrases. Variant-specific functional effect remains unknown.'))
if __name__=='__main__':main()
