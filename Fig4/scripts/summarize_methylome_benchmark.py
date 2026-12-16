"""Summarize identical-evidence method comparisons without subtype voting.

No patient diagnosis is a target or training label. Simulations measure recovery
under an assumed normal atlas, not clinical or malignant-cell accuracy.
"""
import collections, re
import numpy as np
from benchmark_common import *
from benchmark_models import METHODS
from single_cell_integration import combined_atlases,extend_partitions
POLICY = load_json(BENCH / 'inputs/policy.json')
DEPENDENCIES = load_json(BENCH / 'inputs/reference_dependencies.json')


def tv(a, b):
    return np.abs(np.asarray(a) - np.asarray(b)).sum(axis=-1) / 2


def finite_rows(a):
    return np.isfinite(a).all(axis=-1)


def summarize_job(atlas, sample):
    directory = BENCH / 'cache' / sample['sample'] / atlas['id']
    receipt = load_json(directory / 'fits.json')
    for key in ['output', 'counts', 'scenario_metadata']:
        if sha(receipt[key]['path']) != receipt[key]['sha256']:
            raise ValueError('Changed benchmark output: ' + receipt[key]['path'])
    z = np.load(directory / 'predictions.npz')
    P = z['fractions'].copy(); names = list(z['methods']); cells = list(z['cell_types'])
    warning_counts = collections.Counter()
    # Native rlm can return coefficients despite an explicit nonconvergence
    # warning. Preserve raw predictions, but exclude those fits from inference.
    for row in read_tsv(directory / 'R_predictions.tsv'):
        if row['warnings'] and re.search(r'(failed to converge|did not converge|non.?convergen)', row['warnings'], re.I):
            P[names.index(row['method']), int(row['scenario_index'])] = np.nan
            warning_counts[row['method']] += 1
    counts = np.load(directory / 'scenario_counts.npz')
    M, N, truth, folds = [counts[k] for k in ['methylated', 'total', 'truth', 'fold_ids']]
    scenarios = read_tsv(directory / 'scenarios.tsv')
    ix = {kind: np.array([i for i, r in enumerate(scenarios) if r['scenario'] == kind], dtype=int)
          for kind in {r['scenario'] for r in scenarios}}
    markers = read_tsv(atlas['path'])
    A = np.array([[float(r[c]) for c in cells] for r in markers])
    rows, fractions, simulations, models = [], [], [], []
    for j, method in enumerate(names):
        pred = P[j]; full = pred[0]; failed = []
        boot = pred[ix.get('read_bootstrap', [])]; boot = boot[finite_rows(boot)]
        half = pred[ix.get('half_reads', [])]; half = half[finite_rows(half)]
        sim = pred[ix.get('within_reference_simulation', [])]
        good_sim = finite_rows(sim)
        if not receipt['qc']['evidence_gate_passed']: failed.append('insufficient_evidence')
        if not np.isfinite(full).all(): failed.append('full_fit_failed')
        uniform_default = method == 'MethylResolver_LTS075' and np.isfinite(full).all() and np.ptp(full) < 1e-8
        # The native implementation substitutes 1/K when all coefficients are
        # nonpositive. An exact uniform vector cannot distinguish that fallback
        # from an equal mixture, so it supplies no subtype-resolution evidence.
        if uniform_default: failed.append('uninformative_native_uniform_output')
        if len(boot) < .95 * POLICY['bootstrap_replicates']: failed.append('insufficient_bootstrap_fits')
        if len(half) < .95 * POLICY['half_read_replicates']: failed.append('insufficient_half_read_fits')
        if good_sim.sum() < .95 * POLICY['synthetic_recovery_replicates']: failed.append('insufficient_simulation_fits')
        lower, upper = np.quantile(boot, [.025, .975], axis=0) if len(boot) else (np.full(len(cells), np.nan),) * 2
        width = float(np.max(upper - lower)) if len(boot) else None
        half_tv = float(np.median(tv(half, full))) if len(half) and np.isfinite(full).all() else None
        error = np.abs(sim[good_sim] - truth[good_sim]) if len(sim) else np.empty((0, len(cells)))
        p90 = float(np.quantile(error.max(axis=1), .9)) if len(error) else None
        if width is not None and width > POLICY['max_marginal_interval_width']: failed.append('wide_intervals')
        if half_tv is not None and half_tv > POLICY['max_half_read_TV']: failed.append('half_read_instability')
        if p90 is not None and p90 > POLICY['max_simulated_p90_absolute_error']: failed.append('poor_within_reference_recovery')
        confidence = pred[[1, 2]]
        confidence_tv = float(tv(confidence, full).max()) if np.isfinite(confidence).all() and np.isfinite(full).all() else None
        hold_loss, equal_loss, nheld = 0., 0., 0.
        heldout_folds = 0
        for index in ix.get('marker_holdout', []):
            held = (folds == int(scenarios[index]['holdout_fold'])) & (N[0] > 0)
            if not held.any() or not finite_rows(pred[index]): continue
            heldout_folds += 1
            nn, mm = N[0, held], M[0, held]
            probability = np.clip(A[held] @ pred[index], 1e-9, 1-1e-9)
            baseline = np.clip(A[held].mean(axis=1), 1e-9, 1-1e-9)
            hold_loss += float(-(mm*np.log(probability) + (nn-mm)*np.log1p(-probability)).sum())
            equal_loss += float(-(mm*np.log(baseline) + (nn-mm)*np.log1p(-baseline)).sum())
            nheld += nn.sum()
        base = dict(sample=sample['sample'], domain=sample['domain'], atlas=atlas['id'], reference_family=atlas['source_family'],
                    method=method, method_family=METHODS[method],
                    reference_dependency_group=DEPENDENCIES['groups'].get(atlas['source_family'],atlas['source_family']))
        row = dict(**base, **receipt['qc'], full_fit_completed=bool(np.isfinite(full).all()), valid_bootstraps=len(boot),
                   valid_half_reads=len(half), valid_simulations=int(good_sim.sum()), nonconverged_native_fits=warning_counts[method], native_uniform_full_output=bool(uniform_default), maximum_CI_width=width,
                   half_read_median_TV=half_tv, confidence_maximum_TV=confidence_tv,
                   simulation_mean_absolute_error=float(error.mean()) if len(error) else None,
                   simulation_p90_maximum_absolute_error=p90,
                   valid_heldout_folds=heldout_folds, heldout_calls=int(nheld), heldout_cross_entropy=hold_loss/nheld if nheld else None,
                   heldout_equal_reference_cross_entropy=equal_loss/nheld if nheld else None,
                   heldout_loss_improvement=(equal_loss-hold_loss)/nheld if nheld else None,
                   technical_gate_passed=not failed, gate_failures=';'.join(failed))
        rows.append(row)
        for c, name in enumerate(cells):
            fractions.append(dict(**base, cell_type=name, fraction=full[c] if np.isfinite(full[c]) else '',
                                  lower95=lower[c] if np.isfinite(lower[c]) else '', upper95=upper[c] if np.isfinite(upper[c]) else '',
                                  technical_gate_passed=not failed))
        for r, si in enumerate(np.flatnonzero(good_sim)):
            absent = truth[si] == 0
            simulations.append(dict(**base, replicate=int(si), mean_absolute_error=float(error[r].mean()),
                                    maximum_absolute_error=float(error[r].max()),
                                    absent_type_false_positive=float(sim[si, absent].max()) if absent.any() else ''))
        models.append(dict(base, full=full, bootstrap=boot, half=half, cells=cells, observed=N[0] > 0, A=A,
                           technical_gate_passed=not failed, gate_failures=failed))
    return rows, fractions, simulations, models


LINEAGES = {
    'blood': {'B': ['B-cell'], 'T': ['T-cell'], 'NK': ['NK-cell'],
              'Myeloid': ['monocyte', 'granulocyte'], 'Erythroid': ['erythrocyte_progenitor']},
    'CNS': {'Glial': ['Astro', 'Oligo', 'OPC'], 'Neuronal': ['Inh', 'Exc'],
            'Microglial': ['Micro'], 'Vascular': ['Endo']}}
# Each mapping must supply every child of the declared partition. Missing
# reference states are never translated into zero abundance.
PARTITIONS = {
 'T_CD4_CD8': dict(domain='blood', parent='T', labels=['CD4 T', 'CD8 T'], maps={
  'epidish_cent12CT': [['CD4Tnv','CD4Tmem','Treg'], ['CD8Tnv','CD8Tmem']],
  'epidish_cent12CT450k': [['CD4Tnv','CD4Tmem','Treg'], ['CD8Tnv','CD8Tmem']],
  'epidish_centBloodSub': [['CD4T'],['CD8T']], 'epidish_centDHSbloodDMC': [['CD4T'],['CD8T']],
  'moss2018_blood7': [['CD4T-cells_EPIC'],['CD8T-cells_EPIC']],
  'moss2018_selected': [['CD4T-cells_EPIC'],['CD8T-cells_EPIC']]}),
 'T_regulatory': dict(domain='blood', parent='T', labels=['Regulatory T', 'Other T'], maps={
  'epidish_cent12CT': [['Treg'],['CD4Tnv','CD4Tmem','CD8Tnv','CD8Tmem']],
  'epidish_cent12CT450k': [['Treg'],['CD4Tnv','CD4Tmem','CD8Tnv','CD8Tmem']],
  'methylresolver_immune11': [['Treg'],['Tnaive','Tmem','CD8']]}),
 'B_naive_memory': dict(domain='blood', parent='B', labels=['Naive B','Memory B'], maps={
  'epidish_cent12CT': [['Bnv'],['Bmem']], 'epidish_cent12CT450k': [['Bnv'],['Bmem']]}),
 'Myeloid_monocyte_granulocyte': dict(domain='blood', parent='Myeloid', labels=['Monocyte-like','Granulocyte-like'], maps={
  'blood6': [['monocyte'],['granulocyte']],
  'epidish_cent12CT': [['Mono'],['Baso','Eos','Neu']],
  'epidish_cent12CT450k': [['Mono'],['Baso','Eos','Neu']],
  'epidish_centBloodSub': [['Mono'],['Neutro','Eosino']],
  'epidish_centDHSbloodDMC': [['Mono'],['Neutro','Eosino']],
  'moss2018_blood7': [['Monocytes_EPIC'],['Neutrophils_EPIC']],
  'moss2018_selected': [['Monocytes_EPIC'],['Neutrophils_EPIC']]}),
 'Glial_types': dict(domain='CNS', parent='Glial', labels=['Astrocyte-like','Oligodendrocyte-like','OPC-like'], maps={
  'brain_tian': [['Astro'],['Oligo'],['OPC']], 'brain_lee': [['Astro'],['Oligo'],['OPC']]}),
 'Neuronal_types': dict(domain='CNS', parent='Neuronal', labels=['Inhibitory neuron-like','Excitatory neuron-like'], maps={
  'brain_tian': [['Inh'],['Exc']], 'brain_lee': [['Inh'],['Exc']],
  'hibed_Library_Layer2C': [['GABA'],['GLU']]})}


# Retain every explicit candidate taxonomy; statistical refinement is separate.
PARTITIONS.update({
 'T_maturation_states': dict(domain='blood', parent='T', labels=['Naive CD4 T','Memory CD4 T','Regulatory T','Naive CD8 T','Memory CD8 T'], maps={
  name: [['CD4Tnv'],['CD4Tmem'],['Treg'],['CD8Tnv'],['CD8Tmem']]
  for name in ['epidish_cent12CT','epidish_cent12CT450k']}),
 'Myeloid_mononuclear_states': dict(domain='blood', parent='Myeloid', labels=['Monocyte-like','Dendritic-like','Macrophage-like','Granulocyte-like'], maps={
  'methylresolver_immune11': [['Mon'],['Dendritic'],['Macro'],['Neu','Eos']]}),
 'Myeloid_granulocyte_states': dict(domain='blood', parent='Myeloid', labels=['Monocyte-like','Neutrophil-like','Eosinophil-like','Basophil-like'], maps={
  name: [['Mono'],['Neu'],['Eos'],['Baso']] for name in ['epidish_cent12CT','epidish_cent12CT450k']})})


PARTITIONS=extend_partitions(PARTITIONS)

def conditional_candidate(model, mapping):
    groups = [[model['cells'].index(c) for c in g] for g in mapping]
    def aggregate(p): return np.stack([p[..., ix].sum(axis=-1) for ix in groups], axis=-1)
    full = aggregate(model['full']); total = full.sum()
    failures = list(model['gate_failures'])
    if not np.isfinite(total) or total < POLICY['min_parent_fraction']:
        failures.append('weak_parent_in_reference')
        return None, failures, None, None
    ratio = full / total
    boot = aggregate(model['bootstrap']); half = aggregate(model['half'])
    boot = boot[boot.sum(axis=-1) >= POLICY['min_parent_fraction']]
    half = half[half.sum(axis=-1) >= POLICY['min_parent_fraction']]
    width = None; half_tv = None
    if len(boot) < .95 * POLICY['bootstrap_replicates']: failures.append('unstable_conditional_parent')
    else:
        boot /= boot.sum(axis=-1, keepdims=True)
        width = float(np.ptp(np.quantile(boot, [.025,.975], axis=0), axis=0).max())
        if width > POLICY['max_marginal_interval_width']: failures.append('wide_conditional_intervals')
    if len(half) < .95 * POLICY['half_read_replicates']: failures.append('unstable_half_read_parent')
    else:
        half /= half.sum(axis=-1, keepdims=True); half_tv = float(np.median(tv(half, ratio)))
        if half_tv > POLICY['max_half_read_TV']: failures.append('conditional_half_read_instability')
    # Every cross-child reference contrast needs enough measured markers;
    # one well-separated member cannot hide an indistinguishable sibling.
    observed = model['A'][model['observed']]
    contrasts = [int((np.abs(observed[:, a]-observed[:, b]) >= POLICY['min_beta_contrast']).sum())
                 for i, g in enumerate(groups) for h in groups[i+1:] for a in g for b in h]
    minimum = min(contrasts, default=0)
    if minimum < POLICY['min_discriminating_markers_per_child']: failures.append('insufficient_discriminating_markers')
    return ratio, sorted(set(failures)), width, minimum


def export_lineages_and_candidates(samples, all_models):
    """Original Nanomix totals and separate method diagnostics; no pooled labels."""
    baseline = read_tsv(ROOT / 'source_data/figure_composition.tsv')
    summaries = {r['sample']: r for r in read_tsv(ROOT / 'source_data/sample_summary.tsv')}
    lineages, candidates, display = [], [], []
    for sample in samples:
        sid, domain = sample['sample'], sample['domain']
        values = {r['cell_type']: float(r['fraction']) for r in baseline if r['sample'] == sid}
        primary = summaries[sid]; available = primary['status'] != 'not_interpretable'
        if available:
            z = np.load(ROOT / 'cache' / sid / 'bootstrap.npz'); names = list(z['cell_types']); draws = z['fractions']
        for parent, native_cells in LINEAGES[domain].items():
            mass = sum(values[c] for c in native_cells)
            lo, hi = np.quantile(draws[:, [names.index(c) for c in native_cells]].sum(axis=1), [.025, .975]) if available else ('', '')
            lineages.append(dict(sample=sid, domain=domain, lineage=parent, fraction=mass if available else '', lower95=lo, upper95=hi, display=available, original_status=primary['status'], original_flags=primary['flags'], method='Nanomix_LLSE', atlas=primary['atlas']))
            display.append(dict(sample=sid, domain=domain, parent=parent, cell_type=parent+' (unresolved subtype)', fraction=mass if available else '', resolution='lineage_only', partition='', reference_studies=0, display=available, primary_status=primary['status']))
        for partition, spec in PARTITIONS.items():
            if spec['domain'] != domain: continue
            for model in all_models[sid]:
                if model['atlas'] not in spec['maps']: continue
                ratio, failed, width, markers = conditional_candidate(model, spec['maps'][model['atlas']])
                meta = {k: model[k] for k in ['sample','domain','atlas','reference_family','reference_dependency_group','method','method_family']}
                candidates.append(dict(**meta, partition=partition, parent=spec['parent'], candidate_passed=not failed, failures=';'.join(failed), conditional_interval_width=width, minimum_discriminating_markers=markers, conditional_ratios=';'.join(f'{v:.9g}' for v in ratio) if ratio is not None else '', accepted_cell_type=False))
    return lineages, candidates, display


def main():
    samples = read_tsv(ROOT / 'source_data/library_inventory.tsv'); atlases = combined_atlases()
    all_rows, all_fractions, all_simulations = [], [], []
    models = collections.defaultdict(list); receipts = []
    for sample in samples:
        for atlas in atlases:
            if atlas['domain'] not in (sample['domain'], 'pan_tissue'): continue
            rows, fractions, simulations, mm = summarize_job(atlas, sample)
            all_rows.extend(rows); all_fractions.extend(fractions); all_simulations.extend(simulations); models[sample['sample']].extend(mm)
            receipts.append(stamp(BENCH / 'cache' / sample['sample'] / atlas['id'] / 'fits.json'))
    write_tsv(BENCH / 'source_data/method_reference_assessment.tsv', all_rows)
    write_tsv(BENCH / 'source_data/all_fractions.tsv', all_fractions)
    write_tsv(BENCH / 'source_data/within_reference_recovery.tsv', all_simulations)
    lineage, candidates, display = export_lineages_and_candidates(samples, models)
    for filename, rows in [('nanomix_lineages.tsv',lineage), ('candidate_partitions.tsv',candidates), ('reportable_cell_types.tsv',display)]:
        write_tsv(BENCH / 'source_data' / filename, rows)
    # Fair method summary: the same eligible sample/reference jobs must have
    # valid metrics for every estimator. These are not pooled CpG pseudo-replicates.
    jobs = collections.defaultdict(list)
    for r in all_rows: jobs[r['sample'],r['atlas']].append(r)
    common = {key for key, rs in jobs.items() if len(rs)==len(METHODS) and all(
        r['evidence_gate_passed'] and r['full_fit_completed'] and r['valid_simulations']>=38 and
        r['half_read_median_TV'] is not None and r['heldout_loss_improvement'] is not None and r['valid_heldout_folds']==POLICY['marker_holdout_folds'] for r in rs)}
    method_summary = []
    for method, family in METHODS.items():
        rs = [r for r in all_rows if r['method']==method]; matched = [r for r in rs if (r['sample'],r['atlas']) in common]
        def median(key): return float(np.median([r[key] for r in matched])) if matched else None
        method_summary.append(dict(method=method,method_family=family,attempted_jobs=len(rs),
             completed_full_fits=sum(r['full_fit_completed'] for r in rs),native_uniform_full_outputs=sum(r['native_uniform_full_output'] for r in rs),technical_gate_passes=sum(r['technical_gate_passed'] for r in rs),
             matched_comparison_jobs=len(matched),median_simulation_MAE=median('simulation_mean_absolute_error'),
             median_simulation_p90_maximum_error=median('simulation_p90_maximum_absolute_error'),
             median_half_read_TV=median('half_read_median_TV'),median_heldout_loss_improvement=median('heldout_loss_improvement')))
    write_tsv(BENCH / 'source_data/method_summary.tsv', method_summary)
    write_json(BENCH / 'provenance/summary.json',dict(completed_at=now(),script=stamp(__file__),policy=POLICY,
         receipts=receipts,single_cell_manifests=[stamp(p) for p in [ROOT/'single_cell/inputs/atlas_manifest.json',ROOT/'scripts/single_cell_integration.py'] if p.exists()],reference_manifest=stamp(BENCH/'inputs/atlas_manifest.json'),reference_dependencies=stamp(BENCH/'inputs/reference_dependencies.json'),R_versions=stamp(BENCH/'inputs/R_package_versions.tsv'),method_registry=stamp(BENCH/'inputs/method_registry.json'),
         original_baseline=stamp(ROOT/'source_data/figure_composition.tsv'),
         methods=len(METHODS),reference_panels=len(atlases),sample_reference_jobs=len(jobs),
         numerical_full_fits=sum(r['full_fit_completed'] for r in all_rows),
         matched_method_comparison_jobs=len(common),voting_enabled=False, accepted_subtype_labels=0,
         refinement_stage='joint_model with patient/chromosome validation and external calibration',
         biological_accuracy_validated=False,patient_label_training=False,
         outputs=[stamp(p) for p in sorted((BENCH/'source_data').glob('*.tsv'))]))
    print('Summarized',len(jobs),'sample/reference jobs and',len(METHODS),'estimators;',len(candidates),'separate candidate diagnostics; voting disabled',flush=True)
if __name__ == '__main__': main()
