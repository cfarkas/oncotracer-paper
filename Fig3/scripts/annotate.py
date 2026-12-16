#!/usr/bin/env python3
"""Cancer-oriented VUS annotation, exact-allele effects, and classification audit."""
import csv,gzip,json,re,urllib.parse,datetime
import xml.etree.ElementTree as ET
from collections import Counter,defaultdict
from pathlib import Path
import pysam
from common import *

EFFECTS=['Frameshift','Stop gained','Essential splice','Start / stop lost','In-frame indel','Missense','Splice region','Synonymous','Noncoding','Unspecified']
PROTEIN_EFFECTS=set(EFFECTS[:7])

def info_string(value):
    if value is None:return ''
    if isinstance(value,(tuple,list)):return '|'.join(str(v) for v in value)
    return str(value)

def effect_group(text):
    t=text.lower().replace(' ','_')
    if re.search(r'(?<!non)frameshift',t):return 'Frameshift','HIGH'
    if any(x in t for x in ['stop_gained','stopgain']):return 'Stop gained','HIGH'
    if 'splice_acceptor_variant' in t or 'splice_donor_variant' in t:return 'Essential splice','HIGH'
    if any(x in t for x in ['start_lost','stop_lost','stoploss']):return 'Start / stop lost','HIGH'
    if 'inframe' in t or 'nonframeshift' in t:return 'In-frame indel','MODERATE'
    if 'missense' in t or 'nonsynonymous' in t:return 'Missense','MODERATE'
    if any(x in t for x in ['splice_region','splice_donor_region','splice_acceptor_region','splice_donor_5th_base','splicing']):return 'Splice region','LOW_OR_UNSPECIFIED'
    if 'synonymous' in t or 'stop_retained' in t:return 'Synonymous','LOW'
    if any(x in t for x in ['intron','utr','upstream','downstream','intergenic','ncrna','non_coding','noncoding']):return 'Noncoding','MODIFIER'
    return 'Unspecified','UNKNOWN'

def extract_caller_effects(rows):
    inventory={r['sample']:r for r in read(ROOT/'raw_data/variant_annotations/library_inventory.tsv') if r['collection']=='FFPE'}
    out={};manifest=[]
    folder=ROOT/'raw_data/variant_effects';folder.mkdir(exist_ok=True)
    for sample in sorted({r['sample'] for r in rows}):
        targets={key(r) for r in rows if r['sample']==sample and r['cancer_list_genes']}
        source=Path(inventory[sample]['annotated_vcf']);snapshot=folder/f'{sample}.cancer_vus.vcf.gz'
        if not snapshot.exists():
            vf=pysam.VariantFile(str(source));seen=set()
            with pysam.VariantFile(str(snapshot),'wz',header=vf.header) as output:
                for k in sorted(targets):
                    chrom='chr'+k[0] if 'chr'+k[0] in vf.header.contigs else k[0]
                    for rec in vf.fetch(chrom,k[1]-1,k[1]):
                        if rec.pos!=k[1] or rec.ref!=k[2] or k[3] not in (rec.alts or []):continue
                        if len(rec.alts)!=1:continue
                        text=str(rec)
                        if text not in seen:output.write(rec);seen.add(text)
            vf.close()
        with pysam.VariantFile(str(snapshot)) as vf:
            for rec in vf:
                k=(rec.contig.removeprefix('chr'),rec.pos,rec.ref,rec.alts[0])
                fields={field:urllib.parse.unquote(info_string(rec.info.get(field))) for field in ['ANN_FUNC','ANN_GENE','ANN_EXONIC','ANN_AA','ANN_EFFECT','MC','CLNHGVS','ONC','ONCREVSTAT','ONCDN','SCI','SCIREVSTAT','SCIDN'] if field in rec.header.info}
                out[(sample,k)]=fields
        manifest.append(dict(sample=sample,source=str(source),source_bytes=source.stat().st_size,source_mtime_ns=source.stat().st_mtime_ns,
            local=str(snapshot),sha256=digest(snapshot),scope='Unmodified exact-biallelic source VCF records for cancer-list VUS; original header retained.'))
        print(sample,'cancer-list targets',len(targets),'VCF effects',sum(s==sample for s,k in out),flush=True)
    write('raw_data/variant_effects/manifest.tsv',manifest)
    return out

def current_clinvar(rows):
    source=PAPER/'Supp2/inputs/references/clinvar_20261108.vcf.gz'
    snapshot=ROOT/'raw_data/references/clinvar_20261108_vus_excerpt.vcf.gz'
    targets={key(r) for r in rows};allele_targets={int(r['clinvar_allele_id']) for r in rows if r['clinvar_allele_id'].isdigit()}
    id_pattern=re.compile(r'(?:^|;)ALLELEID=([0-9]+)(?:;|$)')
    if not snapshot.exists():
        selected=0
        with gzip.open(source,'rt') as inp,gzip.open(snapshot,'wt') as out:
            for line in inp:
                if line.startswith('#'):out.write(line);continue
                values=line.rstrip().split('\t');k=(values[0].removeprefix('chr'),int(values[1]),values[3],values[4])
                match=id_pattern.search(values[7]);allele=int(match[1]) if match else None
                if k in targets or allele in allele_targets:out.write(line);selected+=1
        print('Current ClinVar excerpt records:',selected,flush=True)
    exact={};by_id={};filedate=''
    with gzip.open(snapshot,'rt') as inp:
        for line in inp:
            if line.startswith('##fileDate='):filedate=line.strip().split('=',1)[1]
            if line.startswith('#'):continue
            v=line.rstrip().split('\t')
            if ',' in v[4]:continue
            fields={}
            for token in v[7].split(';'):
                if '=' in token:
                    k,value=token.split('=',1);fields[k]=urllib.parse.unquote(value)
            fields['variation_id']=v[2];fields['reference_key']=(v[0].removeprefix('chr'),int(v[1]),v[3],v[4])
            exact[fields['reference_key']]=fields
            if fields.get('ALLELEID','').isdigit():by_id[int(fields['ALLELEID'])]=fields
    dump('raw_data/references/clinvar_excerpt_source.json',dict(source=str(source),source_sha256=digest(source),local_sha256=digest(snapshot),file_date=filedate,
        source_url='https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/',scope='Unmodified VCF header and records matching source VUS by exact GRCh38 allele or unique ClinVar AlleleID. Used for classification audit, effects and population frequencies.'))
    return exact,by_id,filedate


def mechanism(row):
    role=row['cancer_roles'];effect=row['effect_group']
    if effect in ['Frameshift','Stop gained','Essential splice']:
        if 'TSG' in role:return 'Potential transcript/protein disruption in a tumor-suppressor gene; loss of function and disease relevance require transcript and experimental review.'
        if 'ONCOGENE' in role:return 'Predicted disruption is not evidence of oncogene activation; gene-specific mechanism must be evaluated.'
        return 'Potential transcript/protein disruption; cancer mechanism is unresolved.'
    if effect=='Missense':return 'Amino-acid substitution; direction and magnitude of functional effect are unknown. Neither oncogene activation nor tumor-suppressor loss is established.'
    if effect=='Splice region':return 'Possible splicing effect; transcript/RNA evidence is unavailable.'
    if effect=='Synonymous':return 'No encoded amino-acid change in the annotated transcript; splicing or regulatory effects are not established.'
    if effect=='Noncoding':return 'Noncoding/regulatory consequence; cancer-specific functional effect is not established.'
    if effect=='In-frame indel':return 'In-frame protein length/sequence change; functional effect is unresolved.'
    return 'Sequence annotation does not establish a cancer-specific functional effect.'


def main():
    rows=read(ROOT/'source_data/vus_observations.tsv')
    caller=extract_caller_effects(rows);exact,by_id,date=current_clinvar(rows)
    gene_reference=read(ROOT/'raw_data/references/oncokb_cancer_gene_list.tsv')
    approved={r['Hugo Symbol'] for r in gene_reference};alias_map=defaultdict(set)
    for gr in gene_reference:
        for alias in gr['Gene Aliases'].split(', '):
            if alias:alias_map[alias].add(gr['Hugo Symbol'])
    def canonical(g):return g if g in approved else next(iter(alias_map[g])) if len(alias_map[g])==1 else g
    preferred={}
    xml_path=ROOT/'raw_data/references/clinvar_review_variants.xml'
    if xml_path.exists():
        for entry in ET.parse(xml_path).getroot().findall('VariationArchive'):
            name=entry.attrib.get('VariationName','');m=re.search(r'(N[MR]_\d+\.\d+)\(([^)]+)\):(c\.[^ ]+)(?: \(?(p\.[^)]+)\)?)?',name)
            if not m:continue
            preferred[entry.attrib['VariationID']]=dict(preferred_name=name,transcript=m[1],gene=canonical(m[2]),cdna=m[3],protein=m[4] or '',
                all_protein_changes=';'.join(sorted({x.text for x in entry.findall('.//ProteinChange') if x.text})))
    with gzip.open(ROOT/'source_data/vus_raw_union.json.gz','rt') as f:raw={(x['sample'],tuple(x['key'])):x for x in json.load(f)}
    annotated=[]
    for row in rows:
        k=key(row);a=caller.get((row['sample'],k),{});r=exact.get(k)
        basis='exact_GRCh38_allele' if r else ''
        if not r and row['clinvar_allele_id'].isdigit():
            r=by_id.get(int(row['clinvar_allele_id']));basis='ClinVar_AlleleID' if r else ''
        r=r or {};old=raw[(row['sample'],k)];oldinfo=json.loads(old['imputed'].get('clinvar_info_json','{}'))
        newest=r.get('CLNSIG','');has_current_vus='uncertain_significance'==newest.lower().replace(' ','_')
        consequence=';'.join(sorted({row['source_consequence'],a.get('ANN_EXONIC',''),a.get('ANN_FUNC',''),a.get('MC',''),r.get('MC','')}-{''}))
        group,impact=effect_group(consequence)
        af_values=[];af_source=[]
        for key_af in ['AF_ESP','AF_EXAC','AF_TGP']:
            value=r.get(key_af,oldinfo.get(key_af))
            if value is None:continue
            for part in re.split(r'[,|]',str(value)):
                num=number(part)
                if num is not None and 0<=num<=1:af_values.append(num);af_source.append(key_af)
        af=max(af_values) if af_values else None
        frequency='Common (>=1%)' if af is not None and af>=.01 else 'Low frequency (<1%)' if af is not None else 'Unavailable'
        aa=a.get('ANN_AA','');protein=sorted(set(re.findall(r'p\.[^,:;|\s]+',aa)))
        transcript=sorted(set(re.findall(r'N[MR]_\d+(?:\.\d+)?',aa)))
        cdna=sorted(set(re.findall(r'c\.[^,:;|\s]+',aa)))
        pref=preferred.get(r.get('variation_id',''),{})
        aa_genes={canonical(g) for g in re.findall(r'(?:^|[,;|])([A-Za-z0-9_.-]+):N[MR]_\d+',aa)}
        source_genes=set(row['genes'].split(';'))- {''}
        molecular_genes={pref['gene']} if pref else aa_genes
        assignment='ClinVar_preferred_transcript' if pref else 'source_transcript_annotation' if aa_genes else ''
        if not molecular_genes and len(source_genes)==1:
            molecular_genes=source_genes;assignment='single_gene_source_annotation'
        cancer_effect_genes=molecular_genes & set(row['core_cancer_genes'].split(';'))
        overlap_warning=('Effect belongs to another gene; cancer-gene mapping is positional overlap.' if molecular_genes and row['core_cancer_genes'] and not cancer_effect_genes else
            'Transcript-to-cancer-gene assignment unresolved.' if row['core_cancer_genes'] and not molecular_genes else '')
        if pref:
            protein=sorted(set(protein)|{pref['protein']}-{''});transcript=sorted(set(transcript)|{pref['transcript']});cdna=sorted(set(cdna)|{pref['cdna']})
        support=row['evidence_status']!='Limited / ambiguous' 
        core=bool(row['core_cancer_genes']);classification_update='still_VUS' if has_current_vus else 'not_found' if not newest else 'classification_changed'
        focus=core and bool(cancer_effect_genes) and support and group in PROTEIN_EFFECTS and frequency!='Common (>=1%)' and classification_update in ['still_VUS','not_found']
        clinical_condition=r.get('CLNDN') or row['source_condition']
        priority=('Supported protein/splice candidate for research review' if focus else
                  'Gene assignment: review overlap before cancer attribution' if overlap_warning else
                  'Classification changed: review updated assertion' if classification_update=='classification_changed' else
                  'Limited genotype support: verify allele first' if not support else
                  'Common allele: review disease/context compatibility' if frequency=='Common (>=1%)' else 'Other supported candidate')
        result=dict(**row,annotation_consequences=consequence,effect_group=group,sequence_impact_category=impact,
            cancer_effect_group='Other gene / unresolved' if overlap_warning else group,
            imputed_GT=old['imputed'].get('GT') or old['observed'].get('imputed_GT',''),
            imputed_genotype=old['imputed'].get('genotype',''),
            imputed_DS=old['imputed'].get('DS') or old['observed'].get('imputed_DS',''),
            germline_GT=old['observed'].get('germline_GT',''),somatic_GT=old['observed'].get('somatic_GT',''),
            transcript_ids=';'.join(transcript),cdna_annotations=';'.join(cdna),protein_annotations=';'.join(protein),full_transcript_annotation=aa,
            molecular_effect_genes=';'.join(sorted(molecular_genes)),cancer_effect_genes=';'.join(sorted(cancer_effect_genes)),
            effect_gene_assignment=assignment,gene_overlap_warning=overlap_warning,
            clinvar_preferred_name=pref.get('preferred_name',''),clinvar_preferred_protein=pref.get('protein',''),
            genomic_HGVS=r.get('CLNHGVS') or a.get('CLNHGVS',''),effect_annotation_genes=a.get('ANN_GENE',''),
            latest_clinvar_date=date,latest_clinvar_classification=newest,classification_update=classification_update,latest_match_basis=basis,
            latest_review_status=r.get('CLNREVSTAT',''),latest_conditions=clinical_condition,
            somatic_oncogenicity_assertion=r.get('ONC') or a.get('ONC',''),somatic_oncogenicity_review=r.get('ONCREVSTAT') or a.get('ONCREVSTAT',''),
            somatic_clinical_impact_assertion=r.get('SCI') or a.get('SCI',''),
            population_AF_max=af if af is not None else '',population_AF_sources=';'.join(sorted(set(af_source))),population_frequency_flag=frequency,
            condition_mentions_hematologic_cancer=int(bool(re.search(r'lymphom|leukem|myelodys|myeloprolifer',clinical_condition,re.I))),
            research_review_candidate=int(focus),review_priority=priority,
            clinvar_url='https://www.ncbi.nlm.nih.gov/clinvar/variation/'+r['variation_id']+'/' if r.get('variation_id','').isdigit() else 'https://www.ncbi.nlm.nih.gov/clinvar/?term='+row['clinvar_allele_id']+'%5BAlleleID%5D')
        result['mechanistic_interpretation']=(overlap_warning+' Annotated molecular-effect gene(s): '+result['molecular_effect_genes']) if overlap_warning else mechanism(result)
        annotated.append(result)
    write('source_data/vus_characterization_all.tsv',annotated)
    cancer=[r for r in annotated if r['cancer_list_genes']];core=[r for r in cancer if r['core_cancer_genes']]
    write('source_data/vus_cancer_characterization.tsv',cancer)
    priority=sorted([r for r in core if r['research_review_candidate']],key=lambda r:(r['evidence_status']!='Caller-supported',not bool(r['hematologic_panel_genes']),r['population_frequency_flag']=='Unavailable',EFFECTS.index(r['effect_group']),-int(r['source_review_stars']),r['core_cancer_genes'],r['variant_id'],r['sample']))
    write('source_data/vus_priority_review.tsv',priority,fields=list(annotated[0]))
    updates=[r for r in annotated if r['classification_update']=='classification_changed']
    write('source_data/vus_classification_updates.tsv',updates,fields=list(annotated[0]))
    allele_groups=defaultdict(list);gene_groups=defaultdict(list)
    for r in core:
        allele_groups[r['variant_id']].append(r)
        for g in r['core_cancer_genes'].split(';'):gene_groups[g].append(r)
    unique=[]
    for variant,rr in allele_groups.items():
        best=sorted(rr,key=lambda r:(r['evidence_status']!='Caller-supported',r['evidence_status']=='Limited / ambiguous'))[0]
        unique.append(dict(variant_id=variant,genes=best['core_cancer_genes'],protein_annotations=best['protein_annotations'],effect_group=best['effect_group'],
            samples=';'.join(sorted(r['sample'] for r in rr)),n_cases=len(rr),n_supported_cases=sum(r['evidence_status']!='Limited / ambiguous' for r in rr),
            n_caller_supported=sum(r['evidence_status']=='Caller-supported' for r in rr),research_review_candidate=int(any(r['research_review_candidate'] for r in rr)),
            molecular_effect_genes=best['molecular_effect_genes'],cancer_effect_genes=best['cancer_effect_genes'],gene_overlap_warning=best['gene_overlap_warning'],clinvar_preferred_protein=best['clinvar_preferred_protein'],
            population_AF_max=best['population_AF_max'],population_frequency_flag=best['population_frequency_flag'],latest_classification=best['latest_clinvar_classification'],
            cancer_roles=best['cancer_roles'],clinvar_url=best['clinvar_url']))
    unique.sort(key=lambda r:(-r['research_review_candidate'],-r['n_supported_cases'],-r['n_cases'],r['genes'],r['variant_id']))
    write('source_data/vus_unique_cancer_variants.tsv',unique)
    gene_summary=[]
    for g,rr in gene_groups.items():
        gene_summary.append(dict(gene=g,n_observations=len(rr),n_unique_variants=len({r['variant_id'] for r in rr}),n_cases=len({r['sample'] for r in rr}),
            n_supported_observations=sum(r['evidence_status']!='Limited / ambiguous' for r in rr),n_caller_supported=sum(r['evidence_status']=='Caller-supported' for r in rr),
            n_review_candidates=sum(r['research_review_candidate'] for r in rr),n_review_variants=len({r['variant_id'] for r in rr if r['research_review_candidate']}),
            n_hematologic_panel_observations=sum(g in r['hematologic_panel_genes'].split(';') for r in rr),
            cancer_roles=';'.join(sorted({x for r in rr for x in r['cancer_roles'].split(';') if x.startswith(g+':')}))))
    gene_summary.sort(key=lambda r:(-r['n_review_candidates'],-r['n_supported_observations'],-r['n_cases'],-r['n_unique_variants'],r['gene']))
    write('source_data/vus_cancer_gene_summary.tsv',gene_summary)
    effect_rows=[]
    for effect in EFFECTS+['Other gene / unresolved']:
        for status in ['Caller-supported','Imputation-supported only','Limited / ambiguous']:
            rr=[r for r in core if r['cancer_effect_group']==effect and r['evidence_status']==status]
            effect_rows.append(dict(effect_group=effect,evidence_status=status,n_observations=len(rr),n_unique_variants=len({r['variant_id'] for r in rr})))
    write('source_data/vus_cancer_effect_summary.tsv',effect_rows)
    summary=dict(n_vus_observations=len(annotated),n_unique_vus=len({r['variant_id'] for r in annotated}),n_cancer_list_observations=len(cancer),
        n_core_cancer_observations=len(core),n_unique_core_cancer_variants=len(unique),n_core_cancer_genes=len(gene_summary),
        core_cancer_evidence=dict(Counter(r['evidence_status'] for r in core)),core_cancer_effects=dict(Counter(r['effect_group'] for r in core)),
        core_cancer_attributed_effects=dict(Counter(r['cancer_effect_group'] for r in core)),
        n_core_overlap_or_unresolved_observations=sum(bool(r['gene_overlap_warning']) for r in core),
        n_priority_observations=len(priority),n_priority_unique_variants=len({r['variant_id'] for r in priority}),
        n_classification_update_observations=len(updates),n_classification_update_alleles=len({r['variant_id'] for r in updates}),
        latest_clinvar_date=date,source_classification_retained_for_counts=True,
        interpretation='VUS counts describe source-snapshot candidates, not established cancer drivers. Sequence effects and cancer-gene membership do not reclassify pathogenicity or establish germline/somatic origin.')
    dump('provenance/vus_characterization.json',summary)
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
