"""Separate technical support, uncertainty and reference sensitivity from biology."""
import collections
import numpy as np
from common import *

def main():
    inventory=read_tsv(ROOT/'source_data/library_inventory.tsv');qcs={(r['sample'],r['atlas']):r for r in read_tsv(ROOT/'source_data/model_qc.tsv')}
    fraction_rows=read_tsv(ROOT/'source_data/fractions_all_models.tsv');fractions={(r['sample'],r['atlas'],r['cell_type']):r for r in fraction_rows}
    intervals={(r['sample'],r['cell_type']):r for r in read_tsv(ROOT/'source_data/bootstrap_intervals.tsv')}
    sensitivity=read_tsv(ROOT/'source_data/parameter_sensitivity.tsv');summaries=[];display=[];comparisons=[]
    for sample in inventory:
        sid=sample['sample'];name=primary(sample);q=qcs[sid,name];_,cells,_=atlas(name)
        fit=load_json(ROOT/'cache'/sid/'fits.json')['models'][name];w=np.array(fit['fractions']) if fit else None
        widest=max((float(r['width']) for (s,c),r in intervals.items() if s==sid),default=None)
        param_change=max((float(r['absolute_change']) for r in sensitivity if r['sample']==sid),default=None)
        nnls_change=float(max(abs(w-np.array(fit['nnls'])))) if fit else None
        ref_change=None;nonblood=None;ref_tv=None
        if fit and sample['domain']!='unresolved':
            alt='brain_lee' if sample['domain']=='CNS' else 'pan39';other=load_json(ROOT/'cache'/sid/'fits.json')['models'][alt]
            other_cells=atlas(alt)[1]
            if other:
                ow={c:other['fractions'][i] for i,c in enumerate(other_cells)}
                delta=[abs(w[i]-ow[c]) for i,c in enumerate(cells)];ref_change=float(max(delta));nonblood=0 if sample['domain']=='CNS' else float(sum(v for c,v in ow.items() if c not in BLOOD));ref_tv=.5*(sum(delta)+nonblood)
                for i,c in enumerate(cells):comparisons.append(dict(sample=sid,primary_atlas=name,secondary_atlas=alt,cell_type=c,primary_fraction=w[i],secondary_fraction=ow[c],absolute_difference=delta[i]))
        flags=[]
        if sample['domain']=='unresolved':flags.append('clinical_domain_unresolved')
        if q['technical_minimum_met']!='True':flags.append('insufficient_data')
        if q['identifiable']!='True':flags.append('reference_not_identifiable')
        if widest is not None and widest>POLICY['max_interval_width']:flags.append('wide_bootstrap_interval')
        if param_change is not None and param_change>POLICY['max_sensitivity_shift']:flags.append('parameter_sensitive')
        if ref_change is not None and ref_change>POLICY['max_sensitivity_shift']:flags.append('reference_sensitive')
        if nnls_change is not None and nnls_change>POLICY['max_sensitivity_shift']:flags.append('method_sensitive')
        if nonblood is not None and nonblood>POLICY['max_sensitivity_shift']:flags.append('pan_atlas_nonblood_projection')
        status='not_interpretable' if any(f in flags for f in ['clinical_domain_unresolved','insufficient_data','reference_not_identifiable']) else 'sensitive' if flags else 'technically_stable'
        row=dict(library_id=sample['library_id'],sample=sid,domain=sample['domain'],analysis_role=sample['analysis_role'],atlas=name,
            informative_reads=q['informative_reads'],covered_markers=q['covered_markers'],confident_CpG_calls=q['confident_CpG_calls'],status=status,flags=';'.join(flags),
            largest_reference_component='' if w is None else cells[int(np.argmax(w))],largest_component_fraction='' if w is None else float(w.max()),
            maximum_CI_width='' if widest is None else widest,maximum_parameter_shift='' if param_change is None else param_change,
            maximum_reference_shift='' if ref_change is None else ref_change,reference_total_variation='' if ref_tv is None else ref_tv,
            maximum_NNLS_shift='' if nnls_change is None else nnls_change,pan_atlas_nonblood_fraction='' if nonblood is None else nonblood,
            weighted_RMSE=q['weighted_RMSE'],interpretation=POLICY['interpretation'])
        summaries.append(row)
        for i,c in enumerate(cells):
            ci=intervals.get((sid,c),{})
            display.append(dict(library_id=sample['library_id'],sample=sid,domain=sample['domain'],atlas=name,cell_type=c,
                fraction='' if w is None else float(w[i]),lower95=ci.get('lower95',''),upper95=ci.get('upper95',''),
                status=status,display_composition=status!='not_interpretable',flags=row['flags'],interpretation=POLICY['interpretation']))
    write_tsv(ROOT/'source_data/sample_summary.tsv',summaries);write_tsv(ROOT/'source_data/figure_composition.tsv',display);write_tsv(ROOT/'source_data/reference_sensitivity.tsv',comparisons)
    write_json(ROOT/'provenance/summary.json',dict(completed_at=now(),script=stamp(__file__),status_counts=dict(collections.Counter(r['status'] for r in summaries)),
        figure='Figure 4',disease_labels_used_to_fit=False,classification_scores_used_as_fractions=False,tumor_purity_estimated=False,
        blast_percentages_estimated=False,independent_biological_validation=False,technical_thresholds='Predeclared exploratory thresholds, not clinically validated'))
    print('Summary:',dict(collections.Counter(r['status'] for r in summaries)),flush=True)
if __name__=='__main__':main()
