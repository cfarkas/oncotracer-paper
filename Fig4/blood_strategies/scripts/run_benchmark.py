#!/usr/bin/env python
"""Benchmark of blood/marrow deconvolution strategies against NNLS on held-out studies.

Stages, each cached under --output and run as separate processes by run_all.sh:
  tune      inner cross-fitted replicates (whole studies / donor thirds held out inside each fitting set)
            choose marker panels and read-level-model settings; nothing outside the fitting set is used
  hybrid    Bayesian-neural residual corrector trained on replicate mixtures (reference excludes the
            mixed profiles, so realistic reference mismatch is learned)
  neural    encoder-decoder (GPU): inner run for stopping epoch and NNLS gate fraction, then the
            partition model; plain and class-targeted augmentation
  rule      writes provenance/decision_rule.json with hashes of every frozen model (before evaluation)
  evaluate  all frozen methods on outer held-out studies, external studies and the 12 clinical libraries
"""
import os

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core  # noqa: E402
import evaluate  # noqa: E402

SEED = 20261128
QUOTAS = (100, 200, 400)
ED_QUOTA = 400
LAMBDAS = (0.0, 0.5, 1.0)
OUTLIERS = (0.0, 0.02)
TEMPERS = (1.0, 0.5, 0.25, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002)
RHO = 0.25
TRAIN_RHOS = (0.1, 0.25, 0.4)
GATE_FRACTIONS = (0.25, 0.5, 0.75, 1.0)
PARTITIONS = {'outer_fold1': 0, 'outer_fold2': 1, 'outer_fold3': 2, 'final': -1}
INCUMBENT_SEEDS = {0: [20261122], 1: [20261123], 2: [20261124], -1: [20261222, 20261223, 20261224]}
CANDIDATES = ['NNLS_reproducible', 'NNLS_platform_offset', 'BRM', 'BRM_NN_hybrid', 'encoder_decoder',
              'encoder_decoder_selected_NNLS', 'encoder_decoder_targeted']
COMPARATORS = list(evaluate.COMPARATORS)
METHODS = COMPARATORS + CANDIDATES
WORKERS = 32
SCALE = 1.0          # --smoke reduces simulation sizes, replicates and epochs for a pipeline check
START = time.monotonic()


def size(n):
    return max(2, int(round(n * SCALE)))


def log(*args):
    print(f'[{time.monotonic() - START:7.0f}s]', *args, flush=True)


# ----------------------------------------------------------------------------- helpers

_SIM = {}


def _simulate_chunk(job):
    seed, rho, per_mask, regime, kwargs = job
    return core.simulate(_SIM['ref'], _SIM['patient'], _SIM['classes'], _SIM['profiles'], _SIM['universe'],
                         per_mask, seed, regime, rho=rho, **kwargs)


def simulate_many(ref, patient, classes, profiles, universe, per_mask, seed, regime, rho, chunks=1, **kwargs):
    """Parallel core.simulate; chunk c uses seed + 7919c and rho list element c (cycled)."""
    rhos = list(rho) if isinstance(rho, (list, tuple)) else [rho]
    sizes = [per_mask // chunks + (1 if c < per_mask % chunks else 0) for c in range(chunks)]
    jobs = [(seed + 7919 * c, rhos[c % len(rhos)], sizes[c], regime, kwargs) for c in range(chunks) if sizes[c] > 0]
    _SIM.update(ref=ref, patient=patient, classes=classes, profiles=profiles, universe=np.asarray(universe))
    try:
        if len(jobs) == 1:
            parts = [_simulate_chunk(jobs[0])]
        else:
            with mp.get_context('fork').Pool(min(WORKERS, len(jobs))) as pool:
                parts = pool.map(_simulate_chunk, jobs)
    finally:
        _SIM.clear()
    out = {k: np.concatenate([p[k] for p in parts]) for k in ('y', 'mask', 'sites', 'calls', 'meth', 'profiles')}
    out['rho_draw'] = np.concatenate([np.full(len(p['y']), p['rho'], np.float32) for p in parts])
    out.update(universe=np.asarray(universe), regime=regime)
    return out


class FrozenPanel:
    """Panel with externally fixed reference means (the frozen incumbent NNLS)."""

    def __init__(self, name, ix, A, supported, universe):
        position = {int(v): i for i, v in enumerate(universe)}
        self.name, self.ix = name, np.asarray(ix, np.int64)
        self.columns = np.array([position[int(v)] for v in self.ix], np.int64)
        self.supported = np.asarray(supported, bool)
        self.A = np.asarray(A, np.float64)[:, self.supported]
        self.V = np.zeros_like(self.A)
        self.finite = np.isfinite(self.A).all(1)


def incumbent_panels(ref, fold, classes, test_groups):
    out = []
    for seed in INCUMBENT_SEEDS[fold]:
        base = core.INCUMBENT / 'models' / f'fine_coverage_flat_fold{fold}_seed{seed}'
        receipt = core.load_json(base / 'training.json')
        used = set(receipt['inputs']['train_groups']) | set(receipt['inputs']['validation_groups'])
        if used & set(test_groups):
            raise ValueError('Incumbent was fitted with held-out groups')
        with np.load(base / 'features.npz', allow_pickle=False) as f:
            if list(f['classes']) != list(classes):
                raise ValueError('Incumbent taxonomy differs')
            out.append(dict(ix=f['ix'].astype(np.int64), A=f['A'].astype(np.float64),
                            supported=f['supported'].astype(bool), stamp=core.stamp(base / 'features.npz')))
    return out


def replicates(ref, fit, fold):
    return core.crossfit_replicates(ref, fit, seed=SEED + 11 * (fold + 2))[:6 if SCALE >= 1 else 2]


def allowed_classes(ref, classes, profiles, stats):
    return set(ref['fine'][profiles]) & {c for c, s in zip(classes, stats.supported) if s}


def tv_of(pred, y):
    ok = np.isfinite(pred).all(1)
    return np.where(ok, np.abs(np.nan_to_num(pred) - y).sum(1) / 2, 1.0)


def brm_model(panel, lam, outlier, temper=1.0):
    return core.ReadMixture(np.where(panel.finite[:, None], panel.A, 0.5), panel.V, lam=lam, outlier=outlier,
                            temper=temper)


def intervals(concentration, level=0.9):
    from scipy.stats import beta as B
    lower = np.full(concentration.shape, np.nan)
    upper = np.full(concentration.shape, np.nan)
    for n in range(len(concentration)):
        c = concentration[n]
        if not np.isfinite(c).all():
            continue
        total = c.sum()
        support = c > 0
        lower[n] = 0.0
        upper[n] = 0.0
        lower[n, support] = B.ppf((1 - level) / 2, c[support], total - c[support])
        upper[n, support] = B.ppf(1 - (1 - level) / 2, c[support], total - c[support])
    return lower, upper


def class_weights(preds, ys, classes, limit=(0.5, 3.0)):
    """Targeted augmentation weights from inner per-type positive-mixture errors (mean 1)."""
    pred, y = np.concatenate(preds), np.concatenate(ys)
    ok = np.isfinite(pred).all(1)
    mae = np.full(len(classes), np.nan)
    for k in range(len(classes)):
        pos = ok & (y[:, k] > 0)
        if pos.sum() >= 5:
            mae[k] = np.abs(pred[pos, k] - y[pos, k]).mean()
    fill = np.nanmean(mae) if np.isfinite(mae).any() else 1.0
    mae = np.where(np.isfinite(mae), mae, fill)
    w = np.clip(mae / mae.mean(), *limit)
    return w / w.mean(), mae


# ----------------------------------------------------------------------------- stage: tune

def tune_partition(ref, patient, classes, name, fold, out):
    path = out / 'models' / name / 'tuning.json'
    if path.exists():
        log(f'[tune] {name}: cached')
        return core.load_json(path)
    fit, _ = core.outer_partition(ref, fold)
    reps = replicates(ref, fit, fold)
    results, meta = {}, []
    for r, (keep, held) in enumerate(reps):
        st = core.ReferenceStats(ref, classes, keep)
        panels = {'codex': core.codex_panel(ref, patient, classes, keep)}
        for q in QUOTAS:
            panels[f'reproducible_{q}'] = core.reproducible_panel(st, patient, q)
        universe = np.unique(np.concatenate(list(panels.values())))
        P = {k: core.Panel(k, v, st, universe) for k, v in panels.items()}
        allowed = allowed_classes(ref, classes, held, st)
        data = simulate_many(ref, patient, classes, held, universe, size(24), SEED + 100 * r + 1000 * (fold + 2), 'read',
                             RHO, chunks=4, allowed_classes=allowed)
        y = data['y']
        meta.append(dict(replicate=r, held_studies=sorted(set(ref['study'][held])), held_profiles=int(len(held)),
                         fitting_profiles=int(len(keep)), allowed_classes=sorted(allowed), mixtures=int(len(y)),
                         panel_sizes={k: int(len(v)) for k, v in panels.items()}))

        def record(key, pred, concentration=None):
            results.setdefault(key, []).append(dict(pred=pred, y=y, concentration=concentration))

        for k, panel in P.items():
            record(('NNLS', k), core.batch_fit(data, panel, 'nnls', workers=WORKERS)['pred'])
            if k == 'codex':
                continue
            record(('NNLS_platform_offset', k), core.batch_fit(data, panel, 'nnls_calibrated', workers=WORKERS)['pred'])
            for lam in LAMBDAS:
                for eps in OUTLIERS:
                    res = core.batch_fit(data, panel, 'brm', workers=WORKERS, model=brm_model(panel, lam, eps))
                    record(('BRM', k, lam, eps), res['pred'], res['concentration'])
        log(f'[tune] {name} replicate {r + 1}/{len(reps)}: held {meta[-1]["held_studies"]} | '
            + ' | '.join(f'{"/".join(map(str, key))} {100 * tv_of(v[-1]["pred"], y).mean():.1f}'
                         for key, v in results.items() if key[0] == 'NNLS' or key[1:] == ('reproducible_200', 1.0, 0.0)))

    def pooled(key):
        return float(np.concatenate([tv_of(d['pred'], d['y']) for d in results[key]]).mean())

    grid = [dict(method=k[0], panel=k[1], lam=k[2] if len(k) > 2 else None, outlier=k[3] if len(k) > 3 else None,
                 mean_TV_pp=100 * pooled(k),
                 median_TV_pp=100 * float(np.median(np.concatenate([tv_of(d['pred'], d['y']) for d in results[k]]))),
                 replicate_mean_TV_pp=[100 * float(tv_of(d['pred'], d['y']).mean()) for d in results[k]])
            for k in results]
    nnls_key = min((k for k in results if k[0] == 'NNLS' and k[1] != 'codex'), key=pooled)
    offset_key = min((k for k in results if k[0] == 'NNLS_platform_offset'), key=pooled)
    brm_key = min((k for k in results if k[0] == 'BRM'), key=pooled)
    # Tempering for 90% credible intervals: largest tau whose inner coverage reaches 90%.
    coverage = []
    for tau in TEMPERS:
        hit = []
        for d in results[brm_key]:
            conc = d['concentration']
            lower, upper = intervals(np.where(conc > 0, 1.0 + tau * (conc - 1.0), 0.0))
            ok = np.isfinite(lower).all(1)
            hit.append(((lower[ok] - 0.005 <= d['y'][ok]) & (d['y'][ok] <= upper[ok] + 0.005)).ravel())
        coverage.append(dict(temper=tau, coverage_pct=100 * float(np.concatenate(hit).mean())))
    passing = [c for c in coverage if c['coverage_pct'] >= 90]
    temper = max(passing, key=lambda c: c['temper'])['temper'] if passing else min(TEMPERS)
    weights_all, mae_all = class_weights([d['pred'] for d in results[nnls_key]], [d['y'] for d in results[nnls_key]], classes)
    weights_inner, _ = class_weights([d['pred'] for d in results[nnls_key][1:]], [d['y'] for d in results[nnls_key][1:]], classes)
    tuned = dict(partition=name, fold=fold, completed_at=core.now(), replicates=meta, grid=grid,
                 NNLS_reproducible=dict(quota=int(nnls_key[1].split('_')[1]), inner_mean_TV_pp=100 * pooled(nnls_key)),
                 NNLS_platform_offset=dict(quota=int(offset_key[1].split('_')[1]), inner_mean_TV_pp=100 * pooled(offset_key)),
                 BRM=dict(quota=int(brm_key[1].split('_')[1]), lam=brm_key[2], outlier=brm_key[3], temper=temper,
                          inner_mean_TV_pp=100 * pooled(brm_key), tempering=coverage),
                 NNLS_same_pool_inner_mean_TV_pp=100 * pooled(('NNLS', 'codex')),
                 class_weights=dict(zip(classes, map(float, weights_all))),
                 class_weights_without_replicate0=dict(zip(classes, map(float, weights_inner))),
                 inner_positive_MAE_pp=dict(zip(classes, map(lambda v: 100 * float(v), mae_all))),
                 selection_uses_outer_test=False)
    core.write_json(path, tuned)
    log(f'[tune] {name}: NNLS quota {tuned["NNLS_reproducible"]["quota"]} ({tuned["NNLS_reproducible"]["inner_mean_TV_pp"]:.2f} pp), '
        f'codex panel {tuned["NNLS_same_pool_inner_mean_TV_pp"]:.2f} pp, offset {tuned["NNLS_platform_offset"]["inner_mean_TV_pp"]:.2f}, '
        f'BRM {brm_key} {tuned["BRM"]["inner_mean_TV_pp"]:.2f} pp, temper {temper}')
    return tuned


# ----------------------------------------------------------------------------- stage: hybrid

def hybrid_features_partition(ref, patient, classes, name, fold, tuned, out):
    path = out / 'models' / name / 'hybrid_training.npz'
    if path.exists():
        log(f'[hybrid] {name}: features cached')
        return
    fit, _ = core.outer_partition(ref, fold)
    arrays = {k: [] for k in ('brm', 'nnls', 'concentration', 'regions', 'rho', 'y', 'support', 'replicate')}
    for r, (keep, held) in enumerate(replicates(ref, fit, fold)):
        st = core.ReferenceStats(ref, classes, keep)
        ixb = core.reproducible_panel(st, patient, tuned['BRM']['quota'])
        ixn = core.reproducible_panel(st, patient, tuned['NNLS_reproducible']['quota'])
        universe = np.unique(np.concatenate([ixb, ixn]))
        Pb, Pn = core.Panel('brm', ixb, st, universe), core.Panel('nnls', ixn, st, universe)
        data = simulate_many(ref, patient, classes, held, universe, size(48), SEED + 5000 + 100 * r + 1000 * (fold + 2), 'read',
                             TRAIN_RHOS, chunks=6, allowed_classes=allowed_classes(ref, classes, held, st))
        brm = core.batch_fit(data, Pb, 'brm', workers=WORKERS, model=brm_model(Pb, tuned['BRM']['lam'], tuned['BRM']['outlier']))
        nn = core.batch_fit(data, Pn, 'nnls', workers=WORKERS)
        ok = np.isfinite(brm['pred']).all(1)
        for k, v in [('brm', brm['pred']), ('nnls', nn['pred']), ('concentration', brm['concentration']),
                     ('regions', brm['regions']), ('rho', brm['rho']), ('y', data['y'])]:
            arrays[k].append(v[ok])
        arrays['support'].append(np.repeat(st.supported[None], ok.sum(), 0))
        arrays['replicate'].append(np.full(ok.sum(), r))
        log(f'[hybrid] {name} replicate {r + 1}: BRM {100 * tv_of(brm["pred"], data["y"]).mean():.2f} pp, '
            f'NNLS {100 * tv_of(nn["pred"], data["y"]).mean():.2f} pp on {len(data["y"])} mixtures')
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.concatenate(v) for k, v in arrays.items()})


def hybrid_train_partition(name, classes, out):
    path = out / 'models' / name / 'hybrid.pt'
    if path.exists():
        log(f'[hybrid] {name}: model cached')
        return
    import torch
    import neural
    torch.set_num_threads(8)
    with np.load(out / 'models' / name / 'hybrid_training.npz') as z:
        d = {k: z[k] for k in z.files}

    def take(mask):
        return dict(features=(d['brm'][mask], d['nnls'][mask], d['concentration'][mask], d['regions'][mask], d['rho'][mask]),
                    y=d['y'][mask])

    last = d['replicate'].max()
    train, validation = take(d['replicate'] != last), take(d['replicate'] == last)
    _, history, best_epoch = neural.train_hybrid(train, validation, len(classes), seed=SEED, log=log)
    model, _, _ = neural.train_hybrid(take(np.ones(len(d['y']), bool)), None, len(classes), seed=SEED,
                                      fixed_epochs=best_epoch, log=log)
    vb = tv_of(validation['features'][0], validation['y']).mean()
    vn = tv_of(np.where(np.isfinite(validation['features'][1]), validation['features'][1], np.nan), validation['y']).mean()
    torch.save(model.state_dict(), path)
    core.write_json(out / 'models' / name / 'hybrid.json', dict(
        best_epoch=best_epoch, validation_replicate=int(last), history=history, validation_BRM_mean_TV_pp=100 * float(vb),
        validation_NNLS_mean_TV_pp=100 * float(vn), training_mixtures=int(len(d['y'])), model=core.stamp(path)))


# ----------------------------------------------------------------------------- stage: neural (GPU)

def neural_partition(ref, patient, classes, name, fold, tuned, out, device, pool_per_mask=3000, epochs=40):
    pool_per_mask, epochs = size(pool_per_mask), (epochs if SCALE >= 1 else 3)
    folder = out / 'models' / name
    if (folder / 'encoder_decoder.json').exists():
        log(f'[neural] {name}: cached')
        return
    fit, _ = core.outer_partition(ref, fold)
    keep, held = replicates(ref, fit, fold)[0]
    st0 = core.ReferenceStats(ref, classes, keep)
    ix0 = core.reproducible_panel(st0, patient, ED_QUOTA)
    stP = core.ReferenceStats(ref, classes, fit)
    ixP = core.reproducible_panel(stP, patient, ED_QUOTA)
    w_inner = np.array([tuned['class_weights_without_replicate0'][c] for c in classes])
    w_final = np.array([tuned['class_weights'][c] for c in classes])
    base = SEED + 20000 + 1000 * (fold + 2)
    log(f'[neural] {name}: simulating pools (inner panel {len(ix0)}, partition panel {len(ixP)} regions)')
    pools = dict(
        inner=simulate_many(ref, patient, classes, keep, ix0, pool_per_mask, base + 1, 'read', TRAIN_RHOS, chunks=60, platform_shift=1.0),
        inner_targeted=simulate_many(ref, patient, classes, keep, ix0, pool_per_mask, base + 2, 'read', TRAIN_RHOS, chunks=60,
                                     platform_shift=1.0, class_weight=w_inner),
        validation=simulate_many(ref, patient, classes, held, ix0, size(48), base + 3, 'read', RHO, chunks=4,
                                 allowed_classes=allowed_classes(ref, classes, held, st0)),
        final=simulate_many(ref, patient, classes, fit, ixP, pool_per_mask, base + 4, 'read', TRAIN_RHOS, chunks=60, platform_shift=1.0),
        final_targeted=simulate_many(ref, patient, classes, fit, ixP, pool_per_mask, base + 5, 'read', TRAIN_RHOS, chunks=60,
                                     platform_shift=1.0, class_weight=w_final))
    import torch
    import neural
    log(f'[neural] {name}: pools ready ({len(pools["inner"]["y"])} training mixtures each); device {device}')
    val = pools['validation']
    P0 = core.Panel('inner', ix0, st0, ix0)
    nnls_val = core.batch_fit(val, P0, 'nnls', workers=1)['pred']
    record = dict(partition=name, inner_validation_held_studies=sorted(set(ref['study'][held])),
                  inner_panel_regions=int(len(ix0)), partition_panel_regions=int(len(ixP)),
                  inner_validation_mixtures=int(len(val['y'])), training_mixtures=int(len(pools['inner']['y'])),
                  inner_validation_NNLS_mean_TV_pp=100 * float(tv_of(nnls_val, val['y']).mean()))
    models = {}
    for variant, pool_key, final_key in [('encoder_decoder', 'inner', 'final'), ('encoder_decoder_targeted', 'inner_targeted', 'final_targeted')]:
        m0, h0, E = neural.train_encoder_decoder(pools[pool_key], val, st0.A[ix0], classes, device, epochs=epochs,
                                                 seed=SEED, log=log, minimum_epochs=min(10, epochs))
        p0 = mask_unsupported(neural.predict_encoder_decoder(m0, val, device), st0.supported, val['sites'])
        record[variant] = dict(best_epoch=E, inner_history=h0, inner_validation_mean_TV_pp=100 * float(tv_of(p0, val['y']).mean()))
        if variant == 'encoder_decoder':
            probability = m0.gates.open_probability().detach().cpu().numpy()
            scores = []
            for fraction in GATE_FRACTIONS:
                top = np.sort(ix0[np.argsort(-probability, kind='stable')[:max(100, int(round(fraction * len(ix0))))]])
                pred = core.batch_fit(val, core.Panel('gate', top, st0, ix0), 'nnls', workers=1)['pred']
                scores.append(dict(fraction=fraction, regions=int(len(top)), mean_TV_pp=100 * float(tv_of(pred, val['y']).mean())))
            chosen = min(scores, key=lambda s: (s['mean_TV_pp'], -s['fraction']))
            record['gate_fraction_selection'] = scores
            record['gate_fraction'] = chosen['fraction']
        del m0
        torch.cuda.empty_cache()
        model, history, _ = neural.train_encoder_decoder(pools[final_key], None, stP.A[ixP], classes, device,
                                                         fixed_epochs=E, seed=SEED + 1, log=log)
        torch.save(model.state_dict(), folder / f'{variant}.pt')
        record[variant]['final_history'] = history
        record[variant]['model'] = core.stamp(folder / f'{variant}.pt')
        models[variant] = model
    probability = models['encoder_decoder'].gates.open_probability().detach().cpu().numpy()
    count = max(100, int(round(record['gate_fraction'] * len(ixP))))
    selected = np.sort(ixP[np.argsort(-probability, kind='stable')[:count]])
    np.savez_compressed(folder / 'encoder_decoder_panel.npz', ix=ixP, gate_probability=probability, selected=selected,
                        supported=stP.supported)
    record['panel'] = core.stamp(folder / 'encoder_decoder_panel.npz')
    record['selected_regions'] = int(len(selected))
    record['gate_open_fraction_final'] = float((probability > 0.5).mean())
    record['completed_at'] = core.now()
    core.write_json(folder / 'encoder_decoder.json', record)
    log(f'[neural] {name}: inner validation NNLS {record["inner_validation_NNLS_mean_TV_pp"]:.2f} pp, '
        f'encoder-decoder {record["encoder_decoder"]["inner_validation_mean_TV_pp"]:.2f} pp (epoch {record["encoder_decoder"]["best_epoch"]}), '
        f'targeted {record["encoder_decoder_targeted"]["inner_validation_mean_TV_pp"]:.2f} pp; gate fraction {record["gate_fraction"]}')


def mask_unsupported(pred, supported, sites):
    pred = np.where(supported[None, :], pred, 0.0)
    pred = pred / np.maximum(pred.sum(1, keepdims=True), 1e-12)
    ok = np.array([core.enough(s) for s in sites.astype(np.float64)])
    pred[~ok] = np.nan
    return pred


# ----------------------------------------------------------------------------- stage: rule

def write_rule(out):
    frozen = []
    for name in PARTITIONS:
        folder = out / 'models' / name
        for f in sorted(folder.glob('*')):
            if f.suffix in ('.pt', '.json', '.npz'):
                frozen.append(core.stamp(f))
    rule = dict(evaluate.DECISION_RULE, written_at=core.now(), candidates=CANDIDATES, comparators=COMPARATORS,
                primary_regime='read', primary_rho=RHO, sensitivity_rho=[RHO / 2, RHO * 2],
                grids=dict(quotas=QUOTAS, lambdas=LAMBDAS, outliers=OUTLIERS, tempers=TEMPERS, encoder_decoder_quota=ED_QUOTA,
                           gate_fractions=GATE_FRACTIONS, training_rhos=TRAIN_RHOS),
                code=[core.stamp(HERE / n) for n in ('core.py', 'neural.py', 'evaluate.py', 'run_benchmark.py')],
                frozen_models=frozen, outer_results_existed=(out / 'predictions').exists())
    path = out / 'provenance' / 'decision_rule.json'
    if path.exists():
        log('[rule] decision rule already written; unchanged')
        return
    core.write_json(path, rule)
    log(f'[rule] wrote {path} with {len(frozen)} frozen model files')


# ----------------------------------------------------------------------------- stage: evaluate

def evaluate_partition(ref, patient, classes, name, fold, tuned, out):
    if not (out / 'provenance' / 'decision_rule.json').exists():
        raise RuntimeError('Write the decision rule before outer evaluation')
    folder = out / 'predictions'
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / f'{name}.done'
    if done.exists():
        log(f'[evaluate] {name}: cached')
        return
    fit, test = core.outer_partition(ref, fold)
    stP = core.ReferenceStats(ref, classes, fit)
    models = out / 'models' / name
    with np.load(models / 'encoder_decoder_panel.npz') as z:
        ed_panel = dict(ix=z['ix'], selected=z['selected'])
    panels = dict(same_pool=core.codex_panel(ref, patient, classes, fit),
                  nnls=core.reproducible_panel(stP, patient, tuned['NNLS_reproducible']['quota']),
                  offset=core.reproducible_panel(stP, patient, tuned['NNLS_platform_offset']['quota']),
                  brm=core.reproducible_panel(stP, patient, tuned['BRM']['quota']),
                  ed=ed_panel['ix'], ed_nnls=ed_panel['selected'])
    externals = core.external_tests(ref)
    test_groups = set(ref['group'][test]) | (set(ref['group'][np.concatenate(list(externals.values()))]) if fold < 0 else set())
    incumbents = incumbent_panels(ref, fold, classes, test_groups)
    universe = np.unique(np.concatenate(list(panels.values()) + [i['ix'] for i in incumbents]))
    P = {k: core.Panel(k, v, stP, universe) for k, v in panels.items()}
    inc = [FrozenPanel(f'incumbent{j}', i['ix'], i['A'], i['supported'], universe) for j, i in enumerate(incumbents)]
    base = SEED + 40000 + 1000 * (fold + 2)
    if fold >= 0:
        allowed = allowed_classes(ref, classes, test, stP)
        sets = [(name, 'read', test, 'read', RHO, 48, allowed), (name, 'read_rho0.125', test, 'read', RHO / 2, 24, allowed),
                (name, 'read_rho0.5', test, 'read', RHO * 2, 24, allowed), (name, 'legacy', test, 'legacy', 0.0, 48, allowed),
                (name, 'read_all_classes', test, 'read', RHO, 48, None)]
    else:
        sets = []
        for ext, profiles in externals.items():
            allowed = allowed_classes(ref, classes, profiles, stP)
            sets += [(ext, 'read', profiles, 'read', RHO, 48, allowed), (ext, 'legacy', profiles, 'legacy', 0.0, 48, allowed)]
        sets.append(('clinical', 'measured', None, None, None, None, None))
    supported = dict(NNLS_incumbent=np.logical_and.reduce([i.supported for i in inc]))
    for m in METHODS:
        supported.setdefault(m, stP.supported)
    results = []
    for j, (partition, regime_label, profiles, regime, rho, per_mask, allowed) in enumerate(sets):
        if profiles is None:
            data = core.clinical_observations(patient, universe)
        else:
            data = simulate_many(ref, patient, classes, profiles, universe, size(per_mask), base + 100 * j, regime, rho,
                                 chunks=8, allowed_classes=allowed)
        log(f'[evaluate] {name} | {partition} | {regime_label}: {len(data["sites"])} observations')
        pred = {}
        fits = [core.batch_fit(data, panel, 'nnls', workers=WORKERS)['pred'] for panel in inc]
        stack = np.stack(fits)
        with np.errstate(all='ignore'):
            mean = np.nanmean(stack, 0)
        pred['NNLS_incumbent'] = np.where(np.isfinite(stack).all(2).any(0)[:, None], mean, np.nan)
        pred['NNLS_same_pool'] = core.batch_fit(data, P['same_pool'], 'nnls', workers=WORKERS)['pred']
        pred['NNLS_reproducible'] = core.batch_fit(data, P['nnls'], 'nnls', workers=WORKERS)['pred']
        pred['NNLS_platform_offset'] = core.batch_fit(data, P['offset'], 'nnls_calibrated', workers=WORKERS)['pred']
        b = tuned['BRM']
        brm = core.batch_fit(data, P['brm'], 'brm', workers=WORKERS, model=brm_model(P['brm'], b['lam'], b['outlier'], b['temper']))
        pred['BRM'] = brm['pred']
        lower, upper = intervals(brm['concentration'])
        pred['encoder_decoder_selected_NNLS'] = core.batch_fit(data, P['ed_nnls'], 'nnls', workers=WORKERS)['pred']
        results.append(dict(partition=partition, regime=regime_label, data=data, pred=pred, brm=brm, lower=lower, upper=upper))
    # Neural predictions after all forked CPU work.
    import torch
    import neural
    torch.set_num_threads(8)
    hybrid = neural.HybridCorrector(len(classes), 2)
    hybrid.load_state_dict(torch.load(models / 'hybrid.pt', map_location='cpu'))
    eds = {}
    for variant in ('encoder_decoder', 'encoder_decoder_targeted'):
        m = neural.EncoderDecoder(len(ed_panel['ix']), classes)
        m.load_state_dict(torch.load(models / f'{variant}.pt', map_location='cpu'))
        eds[variant] = m
    for res in results:
        data, pred, brm = res['data'], res['pred'], res['brm']
        conc = brm['concentration']
        conc1 = np.where(conc > 0, 1.0 + (conc - 1.0) / tuned['BRM']['temper'], 0.0)
        ok = np.isfinite(brm['pred']).all(1)
        h = np.full(brm['pred'].shape, np.nan)
        if ok.any():
            features = (brm['pred'][ok], pred['NNLS_reproducible'][ok], conc1[ok], brm['regions'][ok], brm['rho'][ok])
            h[ok] = neural.predict_hybrid(hybrid, features)
            h[ok] = np.where(stP.supported[None], h[ok], 0)
            h[ok] /= h[ok].sum(1, keepdims=True)
        pred['BRM_NN_hybrid'] = h
        sub = {k: data[k][:, P['ed'].columns] for k in ('sites', 'calls', 'meth')}
        for variant, m in eds.items():
            pred[variant] = mask_unsupported(neural.predict_encoder_decoder(m, sub, 'cpu'), stP.supported, sub['sites'])
        arrays = dict(y=data['y'], mask=data['mask'], lower_BRM=res['lower'], upper_BRM=res['upper'],
                      rho_BRM=brm['rho'], regions_BRM=brm['regions'], classes=np.array(classes),
                      observed_regions_universe=(data['sites'] > 0).sum(1))
        if 'rho_draw' in data:
            arrays['rho_draw'] = data['rho_draw']
            arrays['profiles'] = data['profiles']
        for m in METHODS:
            arrays['pred_' + m] = pred[m]
            arrays['supported_' + m] = supported[m]
        np.savez_compressed(folder / f'{name}__{res["partition"]}__{res["regime"]}.npz', **arrays)
        if res['regime'] != 'measured':
            log(f'[evaluate] {name} | {res["partition"]} | {res["regime"]}: '
                + ', '.join(f'{m} {100 * tv_of(np.where(supported[m][None] | (data["y"] <= 1e-8), pred[m], np.nan), data["y"]).mean():.2f}'
                            for m in METHODS))
    done.write_text(core.now() + '\n')


# ----------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=['tune', 'hybrid', 'neural', 'rule', 'evaluate'], required=True)
    parser.add_argument('--partitions', nargs='+', default=list(PARTITIONS))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--workers', type=int, default=WORKERS)
    parser.add_argument('--smoke', action='store_true', help='tiny sizes for a pipeline check (results meaningless)')
    args = parser.parse_args()
    globals()['WORKERS'] = args.workers
    if args.smoke:
        globals()['SCALE'] = 0.05
    out = args.output.resolve()
    (out / 'provenance').mkdir(parents=True, exist_ok=True)
    ref, patient = core.load_references(), core.load_patients()
    classes = core.class_list(ref)
    inputs = out / 'provenance' / 'inputs.json'
    if not inputs.exists():
        core.write_json(inputs, dict(created_at=core.now(), references=core.stamp(core.REFERENCES), patients=core.stamp(core.PATIENTS),
                                     classes=classes, codex_marker_script=core.stamp(core.CODEX_SCRIPTS / '16_train_coverage_robust.py')))
    else:
        saved = core.load_json(inputs)
        core.verify(saved['references'])
        core.verify(saved['patients'])
    if args.stage == 'rule':
        return write_rule(out)
    for name in args.partitions:
        fold = PARTITIONS[name]
        (out / 'models' / name).mkdir(parents=True, exist_ok=True)
        if args.stage == 'tune':
            tune_partition(ref, patient, classes, name, fold, out)
            continue
        tuned = core.load_json(out / 'models' / name / 'tuning.json')
        if args.stage == 'hybrid':
            hybrid_features_partition(ref, patient, classes, name, fold, tuned, out)
        elif args.stage == 'neural':
            neural_partition(ref, patient, classes, name, fold, tuned, out, args.device)
        elif args.stage == 'evaluate':
            evaluate_partition(ref, patient, classes, name, fold, tuned, out)
    if args.stage == 'hybrid':
        for name in args.partitions:
            hybrid_train_partition(name, classes, out)


if __name__ == '__main__':
    main()
