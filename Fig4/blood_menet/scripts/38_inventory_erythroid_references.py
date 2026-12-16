#!/usr/bin/env python3
"""Assemble the manually reviewed erythroid source and independence inventory."""
import argparse,json
from pathlib import Path
import pandas as pd
from refined_common import ROOT,write_json,stamp,now
DEFAULT=ROOT/'blood_menet/reference_correction_20261124'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=DEFAULT)
    ap.add_argument('--download-manifest',type=Path,help='Receipt from a custom download destination')
    a=ap.parse_args();root=a.output;out=root/'reference_search';out.mkdir(parents=True,exist_ok=True)
    rows=[
      ['GSE186458',3,3,'3 adult donors','Fresh adult bone-marrow erythrocyte progenitors','WGBS',
       'Current fitting reference','One existing study; Z000000RF/RH/RK; GSM5652274-76. Reanalyses GSM7668711-13 are duplicates.',
       'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE186458'],
      ['GSE56491',24,12,'12 adult marrow donors and 12 fetal-liver donors','Cultured CD34-derived erythroblasts','450k array',
       'Priority additional adult reference; preprocessing required','Separate PMID 25606059; retain adult/fetal labels and donor groups. Not yet fitted.',
       'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE56491'],
      ['GSE128267',21,0,'3 replicate sets across maturation; donor independence unresolved','Cultured cord-blood erythroid maturation stages; also 3 HSPC controls','ERRBS',
       'Stage-aware supplementary reference','PMID 31509757; group stages within replicate set. GSE128269 superseries adds no new methylomes.',
       'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE128267'],
      ['GSE84998',2,None,'2 sisters from one family, FNY01','Cultured peripheral-blood basophilic erythroblasts; >97% CD71/CD235a positive','WGBS',
       'Additional sequencing reference; family held together','PMID 30061308; GSM2255727/28, SAMN05464627/26. Not two independent families; GSE85000 is a superseries.',
       'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE84998'],
      ['GSE107024',1,None,'Donor count/age not resolved','Sorted cultured CD36+ CD71+ CD235ahi erythroid progenitor','WGBS',
       'Additional single-profile candidate','GSM2803654; SAMN07736570; no matching current BioSample. Treat as one unresolved donor group.',
       'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE107024'],
      ['BLUEPRINT_erythroblast',2,0,'2 cord-blood donor IDs: S002R5 and S002S3','Cultured cord-blood erythroblasts','WGBS signal plus coverage BigWig',
       'Additional neonatal sequencing reference','One ERP002159 cohort. ERS433774/ERS358627; same samples across release aliases. Public processed data only.',
       'https://projects.ensembl.org/blueprint/'],
      ['Bakulski_CordBlood',4,0,'4 nRBC profiles within a 17-birth cohort','Magnetically sorted neonatal nucleated red blood cells','450k array',
       'Additional neonatal reference; raw object requires normalization','Published table reports 4 nRBCs, not 89 or 104 erythroid donors. Combined cord panels reuse these profiles.',
       'https://pmc.ncbi.nlm.nih.gov/articles/PMC4889293/'],
      ['GSE82084',9,0,'5 term and 4 preterm nRBC profiles from a 10-birth cohort','FACS-purified term/preterm nucleated red blood cells','450k array',
       'Additional neonatal validation candidate','PMID 28428831. No shared GSM or reported TS/PS specimen IDs with GSE68456; same laboratory, biological relatedness not genetically tested.',
       'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE82084'],
      ['GSE68456',7,0,'7 stringent-FACS donor identifiers','FACS-purified neonatal nucleated red blood cells','450k array',
       'Keep validation-only; already exposed in current challenge','PMID 26366232; 47 stringent profiles available, 7 nRBC; 15 standard-FACS profiles excluded. Never count all 62 as erythroid.',
       'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE68456'],
      ['GSE44054',None,None,'12 stage profiles: 2 experimental series at 6 stages, including 2 day-0 HSPC controls','Adult peripheral-blood CD34-derived erythropoiesis','HELP restriction-enzyme ratios',
       'Orthogonal marker evidence only; not direct beta-fraction fitting','PMID 23306203; do not count all 12 profiles as purified erythroid references. Relative assay scales are not bisulfite methylation fractions. Independent donor count unresolved.',
       'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE44054']]
    cols=['source','reported_erythroid_profiles','confirmed_adult_erythroid_profiles','donor_or_replicate_structure','biological_context','assay','proposed_role','independence_and_reuse_notes','primary_source']
    table=pd.DataFrame(rows,columns=cols)
    manifest_path=a.download_manifest or root/'raw_data/erythroid_download_manifest.json'
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {'files':[]}
    for i,r in table.iterrows():
        files=[v for v in manifest['files'] if v['accession']==r.source]
        table.loc[i,'verified_download_files']=sum(v['status'] in {'downloaded','verified_existing','verified_existing_transfer'} for v in files)
        table.loc[i,'failed_download_files']=sum(v['status']=='failed' for v in files)
        table.loc[i,'verified_download_bytes']=sum(v.get('file',{}).get('bytes',0) for v in files)
        table.loc[i,'training_admitted']=r.source=='GSE186458'
        table.loc[i,'genetic_donor_deduplication_performed']=False
    table.to_csv(out/'curated_erythroid_reference_inventory.csv',index=False)
    table.to_csv(out/'curated_erythroid_reference_inventory.tsv',sep='\t',index=False)
    excluded=[
      ['GSE206818','New data are platelet DNA; erythroid reference reused from GSE186458.'],
      ['GSE149572','Whole adult/cord blood mixtures, not purified erythroid references.'],
      ['GSE127824','24 whole cord-blood mixtures with matched FACS counts; useful future validation candidate, not purified erythroid training profiles.'],
      ['GSE271697','Placental panel reuses Bakulski and de Goede nRBCs; not a new erythroid cohort.'],
      ['GSE85000','Superseries of GSE84998 and RNA-seq; no extra methylation individuals.'],
      ['GSE128269','Superseries of GSE128267 plus ATAC/RNA; no extra methylation individuals.'],
      ['GSM7668711;GSM7668712;GSM7668713','Reanalyses of current GSM5652274-76, not independent donors.'],
      ['BLUEPRINT older genome builds/releases','Release aliases of the same donor/sample IDs; do not count as new cohorts.'],
      ['FlowSorted.CordBloodCombined.450k','Merged reference reuses Bakulski/de Goede and other datasets; retain original study identity.'],
      ['GSE75095;GSE60922','Same publication PMID 27476965; iPSC/ESC-derived erythroblasts, not primary healthy adult marrow. Separate reprogramming challenge only.'],
      ['GSE55109','Expression/iPSC starting populations; not a purified primary erythroid DNA-methylation reference.'],
      ['GSE148012;GSE194340;GSE194344;GSE316022','TF-1/HUDEP/epigenetic perturbation or targeted promoter experiments; exclude from unperturbed healthy reference by default.']]
    pd.DataFrame(excluded,columns=['source','exclusion_or_grouping_reason']).to_csv(out/'excluded_or_duplicate_sources.csv',index=False)
    write_json(out/'curation.json',dict(updated_at=now(),script=stamp(__file__),inventory=stamp(out/'curated_erythroid_reference_inventory.csv'),
        download_manifest=stamp(manifest_path) if manifest_path.exists() else None,
        current_fitting_studies=1,additional_CpG_reference_candidate_sources=7,
        additional_reported_erythroid_profiles=63,confirmed_additional_adult_erythroid_profiles=12,
        additional_profiles_admitted_to_training=0,orthogonal_HELP_source=1,
        validation_only_neonatal_source=1,
        caution='Different GEO accessions are not proof of independent biological donors. Recorded IDs/publications were reviewed; DNA genotype deduplication is pending.'))
    print(table[['source','reported_erythroid_profiles','verified_download_files','proposed_role']].to_string(index=False))

if __name__=='__main__':main()
