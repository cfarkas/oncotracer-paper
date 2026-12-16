#!/usr/bin/env python3
"""Export one audited recalculated eligible model result per included ONT library."""
from pathlib import Path
import json
from paper_data import PAPER,DATA,PROV,read_table,table,write_json,stamp,sha
from model_scope import model_eligible

def main():
    meta={r['library_id']:r for r in read_table(DATA/'library_metadata.tsv') if r['collection']=='ONT'}
    marlin={r['library_id']:r for r in read_table(DATA/'marlin_cpg_correction.tsv')}
    sturgeon={r['library_id']:r for r in read_table(DATA/'sturgeon_score_recalculation.tsv')}
    from paper_data import paper_cohort
    native={'ONT:'+s for s in paper_cohort.completed(PAPER)}
    output=[]
    for r in read_table(DATA/'methylation_status.tsv'):
        key=r['library_id'];model=r['model']
        if not model_eligible(meta[key],model):continue
        if key in native:
            output.append(dict(library_id=key,model=model,top_class=r['top_class'],top_score=r['top_score'],covered_probes=r['covered_probes'],
                        status=r['status'],processing='OncoTracer 6.3 tissue-routed pooled SUP CpG calls',clinical_annotation=meta[key]['clinical_diagnosis'],
                        interpretation='Native clinical library classification score.'))
            continue
        if r['status']!='completed':raise ValueError('Missing recalculated eligible result: '+key)
        proof=marlin[key] if model=='MARLIN' else sturgeon[key]
        expected_score=proof['corrected_score'] if model=='MARLIN' else proof['top_score']
        expected_n=proof['corrected_covered_probes'] if model=='MARLIN' else proof['covered_probes']
        if abs(float(r['top_score'])-float(expected_score))>1e-7 or r['covered_probes']!=expected_n:raise ValueError('Recalculated score not reflected in figure inputs')
        output.append(dict(library_id=key,model=model,top_class=r['top_class'],top_score=r['top_score'],covered_probes=r['covered_probes'],status='recalculated',processing='native_unique_probe_strand_aggregation' if model=='MARLIN' else 'reference_CpG_only_5mC_plus_5hmC',clinical_annotation=meta[key]['clinical_diagnosis'],interpretation='Model score; does not establish diagnosis or genotype'))
    if {r['library_id'] for r in output}!=set(meta) or len(output)!=len(meta):raise ValueError('Expected one eligible recalculated result per included ONT library')
    table(DATA/'ont_score_recalculation.tsv',output)
    write_json(PROV/'ont_score_recalculation.json',dict(status='complete',included_ONT_libraries=len(meta),recalculated_MARLIN=sum(r['model']=='MARLIN' for r in output),recalculated_Sturgeon=sum(r['model']=='Sturgeon' for r in output),script=stamp(Path(__file__)),inputs=[stamp(DATA/f) for f in ['methylation_status.tsv','marlin_cpg_correction.tsv','sturgeon_score_recalculation.tsv']],output=stamp(DATA/'ont_score_recalculation.tsv')))
    print('Recalculated eligible model scores:',len(output),'ONT libraries')
if __name__=='__main__':main()
