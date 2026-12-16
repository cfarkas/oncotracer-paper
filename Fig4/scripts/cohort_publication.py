"""Publish projections chosen from matched benchmarks and retain the frozen blood comparator."""
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from common import ROOT, PAPER, load_json, read_tsv, sha, stamp, write_json, write_tsv
from blood_strategy_publication import RUN, DENOMINATOR, frozen_incumbent

BENCH = ROOT/'read_attention'
DATA = BENCH/'source_data'
BRAIN = ROOT/'cns_fine/source_data'
KIND = 'cohort_method_selection'
LABELS = {'encoder_BRM_consensus':'50:50 consensus','encoder_decoder':'Supervised encoder–decoder',
          'BRM':'Bayesian read mixture','BRM_NN_hybrid':'Bayesian + neural correction',
          'encoder_decoder_targeted':'Targeted encoder–decoder','bulk_vae':'Bulk VAE','adult_bulk_vae':'Adult-reference VAE',
          'upstream_methylvi':'MethylVI + readout','NNLS_reproducible':'Reproducible-marker NNLS',
          'encoder_decoder_selected_NNLS':'Encoder-gated NNLS','NNLS_platform_offset':'Platform-adjusted NNLS',
          'NNLS_same_pool':'Matched-reference NNLS','NNLS_incumbent':'Original NNLS',
          'QP_simplex':'Depth-weighted simplex QP','NNLS_depth':'Depth-weighted NNLS','NNLS_uniform':'Uniform-weight NNLS'}
sys.path.insert(0,str(BENCH))
import reference_refit
from blood_ensembles import LABELS as ENSEMBLE_LABELS
LABELS.update(ENSEMBLE_LABELS)
COMPONENT_COLUMNS = {'encoder_decoder':'encoder_fraction','BRM':'bayesian_fraction',
                     'NNLS_reproducible':'marker_nnls_fraction','adult_bulk_vae':'adult_vae_fraction'}


def weight_description(decision):
    terms = [f"{100*w:.1f}% {LABELS[m]}" for m,w in decision['selected_blood_weights'].items() if w>0]
    return 'For each cell type, the selected estimate combines ' + ' and '.join(terms) + '.'


CNS_PARENT = dict(Astro='Glial',Oligo='Glial',OPC='Glial',Inh='Neuronal',Exc='Neuronal',Micro='Microglial',Endo='Vascular')


def application_folder():
    return PAPER/'run_settings/ont_nov2026_pool/state/blood_application'


def comparison_rows(current,previous):
    missing={(r['sample'],r['cell_type']) for r in current}-set(previous)
    if not missing:return previous
    path=application_folder()/'original_nnls_application.tsv'
    record=load_json(application_folder()/'applied.json')
    source=next(x for x in record['outputs'] if x['path']==str(path))
    if source['sha256']!=sha(path):raise ValueError('Clinical NNLS application differs from its receipt')
    extra={(r['sample'],r['cell_type']):r for r in read_tsv(path)}
    if set(extra)!=missing:raise ValueError('Pooled blood NNLS comparator and sample registry differ')
    return {**previous,**extra}


def prepare():
    decision=load_json(DATA/'decision.json')
    adopted=decision['blood']
    label=LABELS[adopted]
    if adopted in ENSEMBLE_LABELS:
        label='Equal-weight consensus' if adopted=='balanced_consensus' else 'Weighted consensus'
    record, previous, palette=frozen_incumbent()
    selected=read_tsv(DATA/'blood_clinical_consensus.tsv')
    archived_keys=set(previous)
    previous=comparison_rows(selected,previous)
    if {(r['sample'],r['cell_type']) for r in selected}!=set(previous) or len(selected)!=len(previous):
        raise ValueError('Clinical consensus and archived comparator do not cover the same libraries and states')
    colors={r['cell_type']:r for r in palette}
    inputs=load_json(reference_refit.result_path(RUN/'provenance/inputs.json'))
    # The measured matrix was copied from the refined native extraction. Bind both copies and
    # the specimen registry to the same selected modBAMs, including the two recalled blood libraries.
    prior=ROOT/'blood_menet/refined_20261121'
    patient_receipt=load_json(prior/'provenance/patient_reads.json')
    patient_origin=next(i for i in patient_receipt['outputs'] if Path(i['path']).name=='patients.npz')
    registry_origin=next(i for i in patient_receipt['inputs'] if Path(i['path']).name=='patient_inventory.tsv')
    if patient_origin['sha256']!=inputs['patients']['sha256'] or sha(registry_origin['path'])!=registry_origin['sha256']:
        raise ValueError('Measured blood matrix does not match its native extraction receipt')
    registry={r['sample']:r['analysis_modbam'] for r in read_tsv(registry_origin['path'])}
    routes={r['sample']:r['analysis_modbam'] for r in read_tsv(DATA/'cohort_assignments.tsv') if r['atlas']=='Blood17'}
    if any(routes.get(s)!=bam for s,bam in registry.items()):raise ValueError('Archived blood predictions use different clinical callsets')
    new=set(routes)-set(registry)
    archive=reference_refit.result_path(RUN/'predictions/final__clinical__measured.npz')
    with np.load(inputs['patients']['path']) as z, np.load(archive) as pred:
        samples=z['samples'].astype(str)
        observed={s:((n>0).sum(),n.sum()) for s,n in zip(samples,z['sites'])}
        brm_regions=dict(zip(samples[pred['mask']],pred['regions_BRM']))
    if new:
        path=application_folder()/'predictions.npz'
        with np.load(path) as z:
            if set(z['samples'])!=new:raise ValueError('Incorrect applied blood cohort')
            for sid,regions,sites,b in zip(z['samples'],z['observed_regions'],z['observed_cpgs'],z['brm_regions']):
                observed[sid]=(regions,sites);brm_regions[sid]=b
    output=ROOT/'source_data/blood_model_update'
    rows=[];fits=[]
    for r in selected:
        sid,c=r['sample'],r['cell_type']
        if adopted!=r['method']:raise ValueError('Clinical method differs from the cohort decision')
        old=previous[sid,c];frac=float(r['selected_fraction'])
        if not np.isfinite(frac):raise ValueError('Unassessable selected blood projection '+sid)
        rows.append(dict(**r,broad_lineage=colors[c]['broad_lineage'],training_parent=old['training_parent'],
                         nnls_fraction=frac,nnls_reference_fit_min=frac,nnls_reference_fit_max=frac,
                         comparison_source_table=str((application_folder()/'original_nnls_application.tsv').relative_to(PAPER)) if (sid,c) not in archived_keys else str((RUN/'publication/incumbent/patient_projections.tsv').relative_to(PAPER)),
                         comparison_fraction=old['nnls_fraction'],comparison_fit_min=old['nnls_reference_fit_min'],
                         comparison_fit_max=old['nnls_reference_fit_max'],comparison_observed_regions_min=old['observed_regions_min'],
                         comparison_observed_CpGs_min=old['observed_CpGs_min'],observed_regions_min=int(observed[sid][0]),
                         observed_CpGs_min=int(observed[sid][1]),bayesian_observed_regions=int(brm_regions[sid]),
                         coverage_scope='observed clinical input before method-specific feature selection',
                         nnls_supported=False,comparison_supported=old['nnls_supported'],denominator=DENOMINATOR,
                         bar_method=adopted,status='development benchmark selection; clinical fractions unvalidated'))
        fits.append(dict(sample=sid,cell_type=c,reference_seed='final_partition',fraction=frac,method=adopted))
    for name,table in [('patient_projections.tsv',rows),('nnls_per_reference_fit.tsv',fits),('cell_palette.tsv',palette)]:
        file=output/name
        write_tsv(file.with_suffix('.tmp'),table)
        file.with_suffix('.tmp').replace(file)
    scoring=[r for r in read_tsv(DATA/'performance.tsv') if r['panel']=='Blood · 17 states' and r['partition']=='outer_pooled']
    med={r['method']:float(r['median_TV_pp']) for r in scoring}
    prev_path=RUN/'publication/incumbent'
    assessment=stamp(DATA/'decision.json')
    write_json(ROOT/'provenance/active_blood_model.json',dict(kind=KIND,experiment=str(BENCH),decision=assessment))
    write_json(ROOT/'provenance/blood_model_display.json',dict(kind=KIND,script=stamp(__file__),experiment=str(BENCH),
        historical_run=str(RUN),adopted_method=adopted,display_method=adopted,bar_label=label,parent_label=label+' parent total',
        status='benchmark_selected',clinical_cell_percentages_validated=False,trained_model_accuracy_gate_passed=True,
        automatic_acceptance_overridden=False,reference_label='Blood17',reference_fits=1,samples=len(routes),cell_types=len(colors),
        comparison_method='previous_Figure4_NNLS',comparison_export_method='previous_Figure4_NNLS',comparison_label='Original NNLS' if new else 'Previous NNLS',
        comparison_reference=load_json(prev_path/'blood_model_display.json').get('reference_label','blood_17states_7studies'),
        comparison_source=(prev_path/'patient_projections.tsv').relative_to(PAPER).as_posix(),
        comparison_status='previous NNLS estimate; clinical fractions unvalidated',
        bar_range_type='fixed final estimate; intervals unavailable',
        comparison_range_type='range over historical NNLS reference fits',
        panel_c_description=label+' fractions across 17 normal reference states, with previous NNLS points',
        no_nanomix_gating=True,intervals_displayed=False,static_median_TV_pp=med['NNLS_incumbent'],
        neural_median_TV_pp=med[adopted],acceptance_decision=assessment,model_assessment=stamp(DATA/'performance.tsv'),
        baseline_implementation=stamp(RUN.parent/'scripts/core.py'),report_path=str(PAPER/'Supp3/Supplementary_Figure_3.pdf'),
        inputs=[inputs['patients'],inputs['references']],models=[stamp(archive),stamp(reference_refit.result_path(RUN/'models/final/encoder_decoder.pt')),
        stamp(RUN/'models/final/tuning.json')],evidence=[stamp(DATA/'blood_clinical_consensus.tsv'),stamp(DATA/'cohort_assignments.tsv'),
        stamp(BENCH/'cohort_policy.json'),stamp(BENCH/'ensemble_protocol.json'),stamp(BENCH/'blood_ensembles.py'),
        stamp(BENCH/'calibrate_blood.py'),stamp(DATA/'blood_ensemble_weights.tsv'),stamp(DATA/'blood_ensemble_scores.tsv'),
        stamp(reference_refit.calibration_dir(BENCH/'predictions/ensemble_calibration')/'final.json'),stamp(BRAIN/'nnls_selection.json'),stamp(prior/'provenance/patient_reads.json'),registry_origin,stamp(BENCH/'score.py'),stamp(reference_refit.__file__),*[stamp(f) for f in reference_refit.evidence()],*([stamp(application_folder()/'applied.json')] if new else []),*record['copies']],
        outputs=[stamp(output/f) for f in ('patient_projections.tsv','cell_palette.tsv','nnls_per_reference_fit.tsv')]))
    return True


def compositions(blood_rows,decision):
    native=[]
    for r in blood_rows:
        native.append(dict(sample=r['sample'],domain='blood',cell_type=r['cell_type'],lineage=r['broad_lineage'],
                           fraction=float(r['selected_fraction']),method=r['method'],atlas='Blood17'))
    for r in read_tsv(BRAIN/'tian_projections.tsv'):
        if r['assessable']=='True':
            native.append(dict(sample=r['sample'],domain='CNS',cell_type=r['subtype'],lineage=CNS_PARENT[r['subtype']],
                               fraction=float(r['fraction']),method=r['method'],atlas='Tian7'))
    sums=defaultdict(float)
    for r in native:
        if r['method']!=decision[r['domain']]:raise ValueError('Method does not match the cohort decision')
        sums[(r['sample'],r['domain'],r['lineage'],r['atlas'],r['method'])]+=r['fraction']
    broad=[dict(sample=s,domain=d,lineage=l,atlas=a,method=m,fraction=v) for (s,d,l,a,m),v in sums.items()]
    return broad,native


def validate_display(display,rows):
    decision=load_json(DATA/'decision.json')
    src={(r['sample'],r['cell_type']):r for r in read_tsv(DATA/'blood_clinical_consensus.tsv')}
    _,old,_=frozen_incumbent()
    old=comparison_rows(src.values(),old)
    weights=decision['blood_consensus_weights']
    if display['adopted_method']!=decision['blood'] or set(rows)!=set(src) or set(src)!=set(old):return False
    for k,r in rows.items():
        avg=weights['encoder_decoder']*float(src[k]['encoder_fraction'])+weights['BRM']*float(src[k]['bayesian_fraction'])
        chosen=decision['selected_blood_weights']
        if set(chosen)<=set(COMPONENT_COLUMNS):
            value=sum(w*float(src[k][COMPONENT_COLUMNS[m]]) for m,w in chosen.items())
            if not np.isclose(value,float(r['selected_fraction']),rtol=0,atol=2.e-11):return False
        if not (np.isclose(float(r['consensus_fraction']),avg,rtol=0,atol=2e-11) and
                np.isclose(float(r['selected_fraction']),float(src[k]['selected_fraction']),atol=1e-12) and
                np.isclose(float(r['comparison_fraction']),float(old[k]['nnls_fraction']),atol=1e-12)):return False
    return sha(DATA/'decision.json')==display['acceptance_decision']['sha256']

def figure_current():
    """Checks for shared data changes before rebuilding just the supplement."""
    paths=[ROOT/'provenance/rendering.json',ROOT/'provenance/blood_model_display.json',ROOT/'provenance/validation.json']
    if not all(file.is_file() for file in paths):return False
    render,display,validated=map(load_json,paths)
    if (validated.get('status')!='passed' or display.get('kind')!=KIND
        or render.get('cohort_selection')!=load_json(DATA/'decision.json')):return False
    frozen=[render['script'],render['blood_update'],render['cns_subtype_analysis'],*render['composition_sources'],
            *render['heldout_method_comparison'],*render['outputs'],display['script'],display['acceptance_decision'],
            display['model_assessment'],*display['evidence']]
    return all(Path(s['path']).is_file() and sha(s['path'])==s['sha256'] for s in frozen)


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--figure-current']:sys.exit(0 if figure_current() else 1)
    prepare()
