"""Supervised denoising feature selection followed by measured-data NNLS.

The decoder is a training aid. Its reconstructed values NEVER enter NNLS.
Hard-concrete feature gates follow Louizos et al., ICLR 2018, arXiv:1712.01312.
"""
import gc
import hashlib
import html
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import menet_model_experiment as previous
from refined_common import ROOT, FINE_PARENT, load_npz, stamp, verify, write_json, write_tsv, read_tsv, now

KIND = 'supervised_autoencoder_selected_nnls_v1'
METHODS = ['AE_selected_NNLS', 'same_pool_NNLS', 'incumbent_NNLS']
POLICY = {
    'version': 1,
    'comparators': METHODS[1:],
    'error': 'Total variation; unassessable attempts count as error 1 (100 percentage points)',
    'win': 'Lower overall mean AND median error, and lower mean error in EACH of three outer folds, against BOTH controls',
    'false_assignments': 'Macro absent-class FPR at >5% allocation must not increase on paired assessable cases',
    'coverage': 'Do not lose any assessable baseline attempt; all clinical projections must be assessable',
    'support': 'User-specified positive-mixture MAE and absent-class FPR thresholds label per-class support; require >=30 positive cases from >=2 folds and >=30 absent cases; do not replace relative win gates',
    'scope': 'Developmental reference-mixture improvement, not independent clinical validation',
}


class FeatureAutoencoder(nn.Module):
    def __init__(self, regions, classes, hidden=128, latent=32):
        super().__init__()
        self.log_alpha = nn.Parameter(torch.zeros(regions))
        self.encoder = nn.Sequential(nn.Linear(3*regions, hidden), nn.LayerNorm(hidden), nn.GELU(),
                                     nn.Linear(hidden, latent), nn.GELU())
        self.decoder = nn.Sequential(nn.Linear(latent, hidden), nn.GELU(), nn.Linear(hidden, regions), nn.Sigmoid())
        self.composition = nn.Linear(latent, classes)

    def gate_probability(self):
        return torch.sigmoid(self.log_alpha - (2/3)*math.log(.1/1.1))

    def gates(self):
        if self.training:
            u = torch.rand_like(self.log_alpha).clamp(1e-6, 1-1e-6)
            z = torch.sigmoid((torch.log(u)-torch.log1p(-u)+self.log_alpha)/(2/3))
        else:
            z = torch.sigmoid(self.log_alpha)
        return (1.2*z-.1).clamp(0, 1)

    def forward(self, x, counts):
        present = counts > 0
        # A missing placeholder must not influence the latent code.
        values = torch.where(present, x-.5, 0.)
        gate = self.gates()
        inputs = torch.cat([values*gate, present.to(x.dtype)*gate,
                            torch.log1p(counts.clamp(0, 20))/math.log(21)*gate], 1)
        latent = self.encoder(inputs)
        return torch.softmax(self.composition(latent), 1), self.decoder(latent)


class DenoisingSimulator(previous.SparseSimulator):
    def draw(self, n, sample=None):
        weights = previous.API.mixture_weights(self.rng, n, self.available, len(self.classes))
        w = torch.as_tensor(weights, device=self.device)
        beta = torch.zeros((n, len(self.ix)), device=self.device)
        valid = torch.ones_like(beta, dtype=torch.bool)
        for k in self.available:
            ids, probability = self.pools[k]
            chosen = self.rng.choice(ids, (n, 3), p=probability)
            observed = self.validt[chosen]
            count = observed.sum(1)
            beta += w[:, k, None]*(self.Bt[chosen].sum(1)/count.clamp_min(1))
            valid &= count > 0  # independent of which mixture labels are nonzero
        pi = self.rng.integers(len(self.n), size=n) if sample is None else np.full(n, sample)
        target_counts = self.nt[pi].clone()
        target_counts[~valid] = 0
        retention = .35+.65*torch.rand((n, 1), generator=self.generator, device=self.device)
        counts = torch.binomial(target_counts, retention.expand_as(target_counts), generator=self.generator)
        keep = torch.rand(counts.shape, generator=self.generator, device=self.device) > .15
        counts *= keep
        methylated = torch.binomial(counts, beta.clamp(0, 1), generator=self.generator)
        x = torch.where(counts > 0, methylated/counts.clamp_min(1), self.it)
        return x, w, counts, beta, target_counts


def loss_terms(model, x, truth, counts, target, target_counts, reconstruction_weight, sparsity_weight):
    prediction, reconstruction = model(x, counts)
    supervised = -(truth*prediction.clamp_min(1e-8).log()).sum(1).mean()
    mask = target_counts > 0
    denoising = ((reconstruction-target).square()*mask).sum()/mask.sum().clamp_min(1)
    sparse = model.gate_probability().mean()
    return supervised+reconstruction_weight*denoising+sparsity_weight*sparse, supervised, denoising


def fit_selector(args, ref, patient, classes, groups, features, name, seed, validation=None, epochs=None):
    folder = args.output/'models'/name
    folder.mkdir(parents=True, exist_ok=True)
    identity = hashlib.sha256(json.dumps(dict(run=args.identity, name=name, seed=seed,
        groups=list(map(int, groups)), features=features['ix'].tolist(), epochs=epochs), sort_keys=True).encode()).hexdigest()
    torch.manual_seed(seed)
    model = FeatureAutoencoder(len(features['ix']), len(classes), args.hidden, args.latent).to(args.device)
    if (folder/'training.json').exists():
        receipt = json.loads((folder/'training.json').read_text())
        if receipt['identity'] != identity: raise ValueError('Changed completed selector: '+name)
        for item in receipt['artifacts']: verify(item)
        model.load_state_dict(torch.load(folder/'weights.pt', map_location=args.device, weights_only=True))
        print('[resume] '+name+' complete; reusing verified weights', flush=True)
        return model, receipt
    simulator = DenoisingSimulator(ref, patient, ref['fine'], classes, groups, features, seed, args.device, True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    maximum = epochs or args.epochs
    if validation is not None:
        good = previous.good_mask(validation['n']) & ~np.any((validation['y'] > 0) & ~features['supported'], axis=1)
        if good.sum() < 8: raise ValueError('Fewer than eight usable inner-validation mixtures')
        validation = {k:v[good] for k,v in validation.items()}
    best, best_epoch, stale, history = float('inf'), 0, 0, []
    best_state = None
    start = time.monotonic()
    for epoch in range(1, maximum+1):
        sums = np.zeros(3); accepted = 0
        model.train()
        for step in range(1, args.steps_per_epoch+1):
            x, y, counts, target, target_counts = simulator.draw(args.batch_size)
            good = previous.good_mask(counts)
            size = int(good.sum())
            if size >= 2:
                optimizer.zero_grad(set_to_none=True)
                losses = loss_terms(model, x[good], y[good], counts[good], target[good], target_counts[good],
                                    args.reconstruction_weight, args.sparsity_weight)
                losses[0].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
                sums += np.array([float(v.detach()) for v in losses])*size
                accepted += size
            if step == 1 or step == args.steps_per_epoch or step % args.log_every == 0:
                print(f'[{name}] epoch {epoch}/{maximum} | batch {step}/{args.steps_per_epoch} | usable mixtures {accepted:,}', flush=True)
        if accepted == 0: raise ValueError('No usable training mixtures: '+name)
        model.eval()
        if validation is not None:
            predictions = []
            with torch.no_grad():
                for i in range(0, len(validation['x']), 64):
                    x = torch.as_tensor(validation['x'][i:i+64], device=args.device)
                    counts = torch.as_tensor(validation['n'][i:i+64], device=args.device)
                    predictions.append(model(x, counts)[0].cpu().numpy())
            pred = np.concatenate(predictions)
            score = float(-(validation['y']*np.log(pred.clip(1e-8, 1))).sum(1).mean())
            tv = float(np.abs(pred-validation['y']).sum(1).mean()/2)
        else:
            score, tv = float(sums[0]/accepted), None
        if validation is None or score < best-1e-4:
            best, best_epoch, stale = score, epoch, 0
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else: stale += 1
        elapsed = time.monotonic()-start
        eta = elapsed/epoch*(maximum-epoch)
        history.append(dict(epoch=epoch, total_loss=float(sums[0]/accepted), cross_entropy=float(sums[1]/accepted),
                            reconstruction_MSE=float(sums[2]/accepted), inner_cross_entropy=score if validation is not None else None,
                            inner_mean_TV=tv, active_gate_probability=float(model.gate_probability().mean().detach()),
                            accepted_mixtures=accepted, elapsed_seconds=elapsed))
        write_tsv(folder/'epochs.tsv', history)
        write_json(args.output/'status.json', dict(stage='training', model=name, epoch=epoch, maximum_epochs=maximum,
            updated_at=now(), current_fit_budget_ETA_minutes=eta/60, ETA_scope='Current fit only; excludes marker preparation and NNLS evaluation',
            finished_selectors=len(list((args.output/'models').glob('*/training.json'))), planned_selectors=3+args.final_seeds))
        print(f'[{name}] loss {score:.4f} | elapsed {elapsed/60:.1f} min | remaining epoch budget ~{eta/60:.1f} min', flush=True)
        if validation is not None and epoch >= args.minimum_epochs and stale >= args.patience: break
    if best_state is None: raise ValueError('No completed optimizer updates')
    model.load_state_dict(best_state); model.eval()
    torch.save(best_state, folder/'weights.pt')
    np.savez_compressed(folder/'candidate_features.npz', **{k:features[k] for k in ['ix','A','imputation','supported']}, classes=np.array(classes))
    gates = model.gate_probability().detach().cpu().numpy()
    write_tsv(folder/'feature_gates.tsv', [dict(region_index=int(ix), region=str(ref['features'][ix]), gate_probability=float(g))
                                         for ix,g in zip(features['ix'], gates)])
    receipt = dict(identity=identity, completed_at=now(), best_epoch=best_epoch, elapsed_seconds=time.monotonic()-start,
        fitting_groups=sorted(set(map(str, ref['group'][groups]))),
        artifacts=[stamp(folder/n) for n in ['weights.pt','candidate_features.npz','feature_gates.tsv','epochs.tsv']],
        decoder_used_for_nnls=False, clinical_accuracy_validated=False)
    write_json(folder/'training.json', receipt)
    return model, receipt


def subset_features(features, positions):
    return {k:(features[k][positions] if k in ['ix','A','imputation'] else features[k]) for k in ['ix','A','imputation','supported']}


def select_positions(probability, fraction):
    count = min(len(probability), max(100, math.ceil(len(probability)*fraction)))
    return np.sort(np.argsort(-np.asarray(probability), kind='stable')[:count])


def measured_nnls(features, data, classes):
    """Look up observed original regions; no decoder, prediction or imputation is counted."""
    positions = np.searchsorted(data['feature_ix'], features['ix'])
    if not np.array_equal(data['feature_ix'][positions], features['ix']): raise ValueError('Missing measured feature')
    counts = data['n'][:,positions].copy()
    counts[:,~np.isfinite(features['A'][:,features['supported']]).all(1)] = 0
    x = data['x'][:,positions]
    if np.any((counts > 0) & ~np.isfinite(x)): raise ValueError('Counted methylation value is missing')
    pred = previous.nnls_predictions(features, np.where(counts > 0, x, features['imputation']), counts)
    represented = ~np.any((data['y'] > 1e-8) & ~features['supported'], axis=1)
    good = previous.good_mask(counts) & np.isfinite(pred).all(1) & represented
    errors = np.where(good, np.abs(pred-data['y']).sum(1)/2, 1.)
    return pred, counts, good, errors


def choose_fraction(features, probabilities, validation, fractions, classes):
    data = dict(validation, feature_ix=features['ix'])
    scores = []
    for fraction in fractions:
        selected = subset_features(features, select_positions(probabilities, fraction))
        pred, counts, good, error = measured_nnls(selected, data, classes)
        scores.append(dict(fraction=fraction, selected_regions=len(selected['ix']), mean_TV=float(error.mean()), assessable=int(good.sum())))
    # Tie-break in favor of retaining more measured information.
    winner = min(scores, key=lambda r:(r['mean_TV'], -r['fraction']))
    return winner['fraction'], scores


def load_incumbent(folder, fold, classes, ref, test):
    folder = Path(folder)
    if (folder/'models'/f'fold{fold}'/'selected_features.npz').exists():
        f = load_npz(folder/'models'/f'fold{fold}'/'selected_features.npz')
        receipt = json.loads((folder/'provenance'/f'fold{fold}.json').read_text())
        used = receipt['fitting_groups']+receipt['inner_groups']
    else:
        base = folder/'models'/f'fine_coverage_flat_fold{fold}_seed{20261122+fold}'
        receipt = json.loads((base/'training.json').read_text())
        verify(receipt['feature_file'])
        f = load_npz(base/'features.npz')
        used = receipt['inputs']['train_groups']+receipt['inputs']['validation_groups']
    if list(f['classes']) != classes: raise ValueError('Incumbent taxonomy differs')
    if set(ref['group'][test]) & set(used): raise ValueError('Incumbent was fitted using held-out donors')
    return f


def evaluate_fold(args, ref, patient, classes, fold, test, train, candidate, control, incumbent, rows, cells, confusion):
    union = np.unique(np.concatenate([control['ix'], incumbent['ix']]))
    shared = dict(ix=union, imputation=np.full(len(union), .5, np.float32))
    data = previous.simulate(ref, patient, classes, test, shared, args.seed+20000+fold, args.mixtures)
    data['feature_ix'] = union
    np.savez_compressed(args.output/'cache'/f'heldout_fold{fold}.npz', **data, classes=np.array(classes))
    previous.evaluate_predictions.classes = classes
    for method, features in zip(METHODS, [candidate, control, incumbent]):
        print(f'[held-out] Fold {fold+1}/3 | {method} | {len(data["x"]):,} identical mixture attempts', flush=True)
        pred, counts, good, errors = measured_nnls(features, data, classes)
        previous.evaluate_predictions(rows, cells, confusion, method, fold, pred, data['y'], counts, data['sample'], features['supported'])


def run(args, ref, patient, incumbent):
    if (args.output/'fit_complete.json').exists():return report(args.output)
    classes = sorted(set(ref['fine'][previous.eligible(ref)]))
    rows, cells, confusion, selections, epochs = [], [], [], [], []
    for fold in range(3):
        outer, train, inner, test = previous.fold_groups(ref, fold, args.seed+fold)
        if len(test) == 0: raise ValueError('No held-out references for fold '+str(fold))
        print(f'[markers] Fold {fold+1}/3 | {len(train)} fitting, {len(inner)} inner-validation, {len(test)} held-out profiles', flush=True)
        features = previous.marker_set(ref, patient, classes, train, args.max_features)
        write_json(args.output/'provenance'/f'fold{fold}.json', dict(
            fitting_groups=sorted(set(ref['group'][train])), inner_groups=sorted(set(ref['group'][inner])),
            test_groups=sorted(set(ref['group'][test])), feature_selection_uses_test=False,
            clinical_labels_used=False, coverage_masks_used=True))
        validation = previous.simulate(ref, patient, classes, inner, features, args.seed+10000+fold, args.validation_mixtures)
        model, receipt = fit_selector(args, ref, patient, classes, train, features, f'fold{fold}', args.seed+fold, validation)
        gates = model.gate_probability().detach().cpu().numpy()
        fraction, scores = choose_fraction(features, gates, validation, args.keep_fractions, classes)
        for row in scores: selections.append(dict(fold=fold, **row, selected=row['fraction']==fraction))
        epochs.append(receipt['best_epoch'])
        selected = subset_features(features, select_positions(gates, fraction))
        np.savez_compressed(args.output/'models'/f'fold{fold}'/'selected_features.npz', **selected, classes=np.array(classes))
        old = load_incumbent(incumbent, fold, classes, ref, test)
        evaluate_fold(args, ref, patient, classes, fold, test, train, selected, features, old, rows, cells, confusion)
        for name, values in [('heldout_mixtures',rows),('heldout_cell_types',cells),('pure_reference_confusion',confusion),('inner_selection',selections)]:
            if values: write_tsv(args.output/'source_data'/(name+'.tsv'), values)
        del model, validation; gc.collect()
        if args.device.startswith('cuda'): torch.cuda.empty_cache()
    # Test errors are not used to select final settings.
    inner_scores = {f:np.mean([r['mean_TV'] for r in selections if r['fraction']==f]) for f in args.keep_fractions}
    fraction = min(inner_scores, key=lambda f:(inner_scores[f], -f))
    final_epochs = max(1, int(np.median(epochs)))
    write_json(args.output/'provenance/selection.json', dict(keep_fraction=fraction, final_epochs=final_epochs,
        inner_scores=inner_scores, selected_without_outer_test_or_patient_labels=True))
    groups = np.flatnonzero(previous.eligible(ref))
    features = previous.marker_set(ref, patient, classes, groups, args.max_features)
    gates = []
    for seed in range(args.final_seeds):
        model, receipt = fit_selector(args, ref, patient, classes, groups, features, 'final_seed'+str(seed),
                                     args.seed+30000+seed, epochs=final_epochs)
        gates.append(model.gate_probability().detach().cpu().numpy()); del model
    mean_gate = np.mean(gates, axis=0)
    selected = subset_features(features, select_positions(mean_gate, fraction))
    np.savez_compressed(args.output/'models/final_selected_features.npz', **selected, classes=np.array(classes))
    selected_ids=set(selected['ix'])
    write_tsv(args.output/'source_data/selected_regions.tsv', [dict(region_index=int(ix), region=str(ref['features'][ix]),
        gate_probability=float(mean_gate[j]), selected=bool(ix in selected_ids)) for j,ix in enumerate(features['ix'])])
    data = dict(feature_ix=np.arange(patient['X'].shape[1]), x=patient['X'], n=patient['sites'],
                y=np.zeros((len(patient['samples']), len(classes))))
    pred, counts, good, _ = measured_nnls(selected, data, classes)
    projections = []
    for i,sid in enumerate(patient['samples']):
        for k,cell in enumerate(classes):
            projections.append(dict(sample=str(sid),cell_type=cell,parent=FINE_PARENT[cell],
                fraction=float(pred[i,k]) if good[i] else None, assessable=bool(good[i]),
                observed_regions=int((counts[i]>0).sum()), observed_CpGs=int(counts[i].sum()),
                method=METHODS[0], status='exploratory_normal_reference_allocation', clinical_fraction_validated=False))
    write_tsv(args.output/'source_data/patient_projections.tsv', projections)
    artifacts = [stamp(p) for base,pattern in [('models','**/*'),('source_data','*.tsv'),('cache','heldout_fold*.npz'),('provenance','fold*.json')]
                 for p in (args.output/base).glob(pattern) if p.is_file()]
    artifacts += [stamp(args.output/'provenance/selection.json')]
    write_json(args.output/'fit_complete.json', dict(kind=KIND, completed_at=now(), identity=args.identity, artifacts=artifacts,
        classes=classes, samples=list(map(str,patient['samples'])), fitting_profiles=len(groups),
        fitting_studies=sorted(set(ref['study'][groups])), selected_regions=len(selected['ix']), candidate_regions=len(features['ix']),
        final_epochs=final_epochs, final_seeds=args.final_seeds, decoder_used_for_nnls=False, clinical_accuracy_validated=False))
    return report(args.output)


def paired_decision(mixtures, cells, patients, error_limit=10., false_positive_limit=10.):
    """A priori relative win rule; no p-values from correlated synthetic replicates."""
    import pandas as pd
    keys = ['fold','case','coverage_sample']
    if set(mixtures.method) != set(METHODS): raise ValueError('Missing comparator')
    if mixtures.duplicated(keys+['method']).any(): raise ValueError('Duplicate benchmark attempts')
    sets = {m:set(map(tuple, mixtures.loc[mixtures.method==m, keys].values)) for m in METHODS}
    aligned = all(v == sets[METHODS[0]] for v in sets.values())
    if not aligned: raise ValueError('Unpaired comparator attempts')
    if cells.duplicated(keys+['method','cell_type']).any(): raise ValueError('Duplicate cell predictions')
    expected = len(mixtures)*cells.cell_type.nunique()
    if len(cells) != expected: raise ValueError('Incomplete per-class benchmark')
    truth = cells.pivot(index=keys+['cell_type'], columns='method', values='true_fraction')
    if truth.isna().any().any() or not np.allclose(truth.values, truth.values[:,0,None]): raise ValueError('Comparators do not share truth')
    if not np.isfinite(mixtures.total_variation).all() or not mixtures.total_variation.between(0,1.000001).all():
        raise ValueError('Invalid benchmark errors')
    summary, support, comparisons = [], [], []
    for method in METHODS:
        m = mixtures[mixtures.method==method]; c = cells[(cells.method==method)&cells.evaluable]
        summary.append(dict(method=method, attempts=len(m), assessable=int(m.evaluable.sum()), mean_TV_pp=100*float(m.total_variation.mean()), median_TV_pp=100*float(m.total_variation.median())))
        for label, r in cells[cells.method==method].groupby('cell_type'):
            valid = r[r.evaluable]; pos = valid[valid.true_fraction>1e-8]; neg = valid[valid.true_fraction<=1e-8]
            support.append(dict(method=method,cell_type=label,positive_attempts=len(pos),positive_folds=pos.fold.nunique(),
                positive_MAE_pp=100*float((pos.predicted_fraction-pos.true_fraction).abs().mean()) if len(pos) else None,
                absent_attempts=len(neg),false_assignment_percent=100*float((neg.predicted_fraction>.05).mean()) if len(neg) else None,
                clinical_accuracy_validated=False))
    for row in support:
        row['error_limit_pp']=error_limit;row['false_positive_limit_percent']=false_positive_limit
        row['false_call_allocation_threshold_percent']=5.
        row['supported_in_reference_benchmark']=bool(row['positive_attempts']>=30 and row['positive_folds']>=2 and
            row['absent_attempts']>=30 and row['positive_MAE_pp'] is not None and row['positive_MAE_pp']<=error_limit+1e-10 and
            row['false_assignment_percent'] is not None and row['false_assignment_percent']<=false_positive_limit+1e-10)
    indexed = {m:mixtures[mixtures.method==m].set_index(keys).sort_index() for m in METHODS}
    candidate = indexed[METHODS[0]]
    gates = dict(three_outer_folds=set(mixtures.fold)=={0,1,2}, matched_attempts=aligned,
                 all_patient_estimates_assessable=bool(len(patients)>0 and patients.assessable.all()),
                 patient_simplex_valid=bool(len(patients)>0 and np.isfinite(patients.fraction).all() and
                    patients.fraction.between(0,1.000001).all() and np.allclose(patients.groupby('sample').fraction.sum(),1,atol=1e-6)))
    for method in METHODS[1:]:
        control = indexed[method]
        gates[method+'_mean_improves'] = bool(candidate.total_variation.mean()<control.total_variation.mean()-1e-8)
        gates[method+'_median_improves'] = bool(candidate.total_variation.median()<control.total_variation.median()-1e-8)
        gates[method+'_each_fold_improves'] = all(candidate.loc[f].total_variation.mean()<control.loc[f].total_variation.mean()-1e-8 for f in [0,1,2]) if gates['three_outer_folds'] else False
        gates[method+'_no_lost_assessable_cases'] = bool((candidate.evaluable | ~control.evaluable).all())
        both = candidate.evaluable & control.evaluable
        use = set(both[both].index)
        pair = cells[cells.method.isin([METHODS[0],method])].copy()
        pair = pair[[tuple(row) in use for row in pair[keys].values]]
        absent = pair[pair.true_fraction<=1e-8].copy()
        absent['false_call'] = absent.predicted_fraction>.05
        fpr = absent.groupby(['method','cell_type']).false_call.mean().groupby('method').mean()
        gates[method+'_FPR_not_worse'] = bool(len(fpr)==2 and fpr[METHODS[0]]<=fpr[method]+1e-12)
        comparisons.append(dict(comparator=method,paired_assessable_attempts=int(both.sum()),
            candidate_macro_FPR=float(fpr.get(METHODS[0],np.nan)) if METHODS[0] in fpr else None,
            comparator_macro_FPR=float(fpr.get(method,np.nan)) if method in fpr else None))
    return dict(eligible=all(gates.values()),gates=gates,policy=POLICY,summary=summary,paired_false_assignments=comparisons),support


def verify_completed(folder):
    folder=Path(folder)
    config=json.loads((folder/'provenance/run_configuration.json').read_text())
    receipt=json.loads((folder/'fit_complete.json').read_text())
    if receipt['kind']!=KIND or receipt['identity']!=config['identity']: raise ValueError('Wrong completed experiment')
    for item in config['sources']+config['inputs']+config['incumbents']+receipt['artifacts']: verify(item)
    verify(config['reference_snapshot'])
    return config,receipt


def report(folder):
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    folder=Path(folder)
    # Toy integration callers create the configuration too; all outputs are checked.
    config,receipt=verify_completed(folder)
    if (folder/'report_complete.json').exists():
        completed=json.loads((folder/'report_complete.json').read_text())
        for item in completed['artifacts']:verify(item)
        return json.loads((folder/'promotion_decision.json').read_text())
    mixtures=pd.read_csv(folder/'source_data/heldout_mixtures.tsv',sep='\t')
    cells=pd.read_csv(folder/'source_data/heldout_cell_types.tsv',sep='\t')
    patients=pd.read_csv(folder/'source_data/patient_projections.tsv',sep='\t')
    decision,support=paired_decision(mixtures,cells,patients,config['settings']['error'],config['settings']['false_positive'])
    decision.update(kind=KIND,experiment=str(folder),identity=config['identity'],completed_at=receipt['completed_at'],
        clinical_accuracy_validated=False,independent_clinical_test=False,inputs=[stamp(folder/'fit_complete.json'),stamp(folder/'provenance/run_configuration.json')],
        support_thresholds=dict(error_pp=config['settings']['error'],false_positive_percent=config['settings']['false_positive'],false_call_allocation_percent=5.,minimum_positive_attempts=30,minimum_positive_folds=2,minimum_absent_attempts=30),
        supported_states=[r['cell_type'] for r in support if r['method']==METHODS[0] and r['supported_in_reference_benchmark']])
    write_json(folder/'promotion_decision.json',decision)
    pd.DataFrame(decision['summary']).to_csv(folder/'source_data/method_comparison.csv',index=False)
    pd.DataFrame(support).to_csv(folder/'source_data/per_cell_errors.csv',index=False)
    epochs=[]
    for path in sorted((folder/'models').glob('*/epochs.tsv')):
        e=pd.read_csv(path,sep='\t');e['model']=path.parent.name;epochs.append(e)
    history=pd.concat(epochs,ignore_index=True)
    history.to_csv(folder/'source_data/training_epochs.csv',index=False)
    colors=['#008B8B','#8A64A6','#777777']
    plt.rcParams.update({'font.size':11,'axes.titleweight':'bold','text.color':'black'})
    with PdfPages(folder/'figures/Training_comparison.pdf') as pdf:
        fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
        for name,values in history.groupby('model'):
            axes[0].plot(values.epoch,values.cross_entropy,label=name)
        axes[0].set(xlabel='Epoch',ylabel='Training mixture cross-entropy',title='Supervised denoising feature selection')
        axes[0].legend(fontsize=7)
        for i,(method,color) in enumerate(zip(METHODS,colors)):
            v=mixtures[mixtures.method==method];means=v.groupby('fold').total_variation.mean()*100
            axes[1].scatter(np.full(len(means),i),means,s=65,color=color)
            axes[1].plot([i-.2,i+.2],[100*v.total_variation.mean()]*2,color=color,lw=3)
        axes[1].set(xticks=range(3),xticklabels=['AE + NNLS','Same-pool NNLS','Current NNLS'],ylabel='Mixture error (percentage points)',title='Three held-out study folds')
        pdf.savefig(fig);plt.close(fig)
        confpath=folder/'source_data/pure_reference_confusion.tsv'
        if confpath.exists():
            conf=pd.read_csv(confpath,sep='\t');classes=receipt['classes']
            for method in METHODS:
                part=conf[conf.method==method]
                table=pd.crosstab(part.truth,part.prediction).reindex(index=classes,columns=classes+['Unresolved'],fill_value=0)
                table.to_csv(folder/'source_data'/('confusion_'+method+'.csv'))
                values=table.to_numpy();total=values.sum(1,keepdims=True)
                normalized=np.divide(values,total,out=np.zeros_like(values,dtype=float),where=total>0)
                fig,ax=plt.subplots(figsize=(11,9),layout='constrained');im=ax.imshow(normalized,vmin=0,vmax=1,cmap='Blues')
                ax.set(xticks=range(len(classes)+1),xticklabels=classes+['Unresolved'],yticks=range(len(classes)),yticklabels=classes,
                    xlabel='Largest predicted component',ylabel='True simulated pure reference',title=method+' | sparse held-out references')
                plt.setp(ax.get_xticklabels(),rotation=65,ha='right',fontsize=8);plt.setp(ax.get_yticklabels(),fontsize=8)
                fig.colorbar(im,ax=ax,label='Fraction of attempts within true class')
                for j in range(len(classes)):
                    if total[j,0]==0:ax.text(0,j,'No held-out positives',color='red',fontsize=8)
                pdf.savefig(fig);plt.close(fig)
        support_df=pd.DataFrame(support)
        fig,axes=plt.subplots(1,2,figsize=(12,8),layout='constrained')
        for i,(method,color) in enumerate(zip(METHODS,colors)):
            part=support_df[support_df.method==method].set_index('cell_type').reindex(receipt['classes'])
            for ax,field in zip(axes,['positive_MAE_pp','false_assignment_percent']):
                ax.scatter(part[field],np.arange(len(part))+(i-1)*.2,s=30,label=method,color=color)
        for ax,title in zip(axes,['Error when present (percentage points)','False assignments when absent (%)']):
            ax.set(yticks=range(len(receipt['classes'])),yticklabels=receipt['classes'],xlabel=title);ax.grid(axis='x',alpha=.2)
        axes[1].legend(fontsize=8,loc='lower right');pdf.savefig(fig);plt.close(fig)
    failed=[k for k,v in decision['gates'].items() if not v]
    body='<!doctype html><meta charset="utf-8"><title>Figure 4 feature-selection experiment</title><style>body{font:17px system-ui;max-width:1150px;margin:40px auto;line-height:1.5}td,th{padding:7px;text-align:left}table{border-collapse:collapse}tr{border-bottom:1px solid #ddd}</style>'
    body+='<h1>Supervised autoencoder → measured-data NNLS</h1><p><b>'+('Eligible for Figure 4 update' if decision['eligible'] else 'Current Figure 4 retained')+'</b></p>'
    body+='<p>Completed fits: '+str(3+receipt['final_seeds'])+'. Fitting profiles: '+str(receipt['fitting_profiles'])+' from '+str(len(receipt['fitting_studies']))+' studies. Selected regions: '+str(receipt['selected_regions'])+'.</p>'
    body+='<p>Color bars will show selected-feature NNLS; black dots will show the previous NNLS if adopted. Gray remains the colored bars’ parent total. Other Figure 4 panels stay unchanged.</p>'
    body+='<p>These are developmental simulations with known reference mixtures and real coverage masks. Existing folds have been examined before. A benchmark win does not validate clinical fine-cell fractions. No reconstructed value is used as measured evidence. Confusion matrices refer to simulated pure references, not patient diagnoses.</p>'
    body+='<p><a href="figures/Training_comparison.pdf">Epochs, errors and confusion matrices (PDF)</a> · <a href="source_data/per_cell_errors.csv">Per-cell errors</a> · <a href="source_data/selected_regions.tsv">Selected regions</a> · <a href="promotion_decision.json">All update gates</a></p>'
    body+='<p>Per-cell support limits: MAE ≤ '+str(config['settings']['error'])+' percentage points; false-positive rate ≤ '+str(config['settings']['false_positive'])+'%. A false call is an allocation >5% when the true reference contribution is zero. Support also requires ≥30 positive cases in ≥2 folds and ≥30 absent cases. These are configurable research criteria, not biological confidence scores.</p>'
    body+=pd.DataFrame(decision['summary']).to_html(index=False,float_format=lambda x:f'{x:.3f}')
    body+='<p>Failed gates: '+html.escape(', '.join(failed) or 'none')+'</p>'
    (folder/'index.html').write_text(body)
    report_files=[folder/'promotion_decision.json',folder/'index.html',folder/'figures/Training_comparison.pdf',
                  folder/'source_data/method_comparison.csv',folder/'source_data/per_cell_errors.csv',folder/'source_data/training_epochs.csv']
    write_json(folder/'report_complete.json',dict(kind=KIND,completed_at=now(),eligible=decision['eligible'],artifacts=[stamp(p) for p in report_files]))
    print('[assessment] '+('PASS: relative benchmark gates passed' if decision['eligible'] else 'RETAIN current figure; failed: '+', '.join(failed)),flush=True)
    return decision
