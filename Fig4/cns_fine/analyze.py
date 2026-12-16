"""Select and evaluate a compositional fit for the two CNS reference atlases."""
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import nnls

HERE = Path(__file__).resolve().parent
FIG = HERE.parent
sys.path.insert(0, str(FIG / 'scripts'))
import extract_methylome_markers as extraction
from benchmark_common import load_json, now, read_tsv, sha, stamp, write_json, write_tsv, write_text_stable
from publication_sources import resolve_sources

ATLAS = FIG / 'single_cell/inputs/atlases/sc_zhou_cns38.tsv'
TIAN = FIG / 'inputs/brain_tian.tsv'
TAXONOMY = FIG / 'single_cell/source_data/zhou_reference_usage.tsv'
POLICY = FIG / 'benchmark/inputs/policy.json'
ROUTING = FIG / 'read_attention/cohort_policy.json'
OUT = HERE / 'source_data'
METHODS = load_json(ROUTING)['CNS']['candidates']


def simplex_qp(gram, target):
    """Minimize x'Gx/2 - b'x subject to x >= 0 and sum(x) = 1."""
    size = len(target)
    x = np.zeros(size)
    x[np.argmax(target - .5 * gram.diagonal())] = 1
    active = x > 0
    for _ in range(8 * size + 20):
        support = np.flatnonzero(active)
        anchor, free = support[-1], support[:-1]
        trial = np.zeros(size)
        if len(free):
            # On this face x[anchor] = 1 - sum(x[free]).
            cross = gram[free, anchor]
            hessian = gram[np.ix_(free, free)] - cross[:, None] - cross[None, :] + gram[anchor, anchor]
            rhs = target[free] - target[anchor] - cross + gram[anchor, anchor]
            trial[free] = np.linalg.solve(hessian, rhs)
        trial[anchor] = 1 - trial[free].sum()
        negative = active & (trial < -1e-11)
        if negative.any():
            step = np.min(x[negative] / (x[negative] - trial[negative]))
            x += step * (trial - x)
            active &= x > 1e-12
            x[~active] = 0
            continue
        x = np.maximum(trial, 0)
        gradient = gram @ x - target
        direction = np.where(active, np.inf, gradient - gradient[anchor])
        entering = np.argmin(direction)
        if direction[entering] >= -1e-10:
            return x / x.sum()
        active[entering] = True
    raise ArithmeticError('Simplex QP did not reach a feasible optimum')


def solver(atlas, depth, method):
    covered = depth > 0
    if method not in ('QP_simplex', 'NNLS_depth', 'NNLS_uniform'):
        raise ValueError(method)
    w = np.ones(covered.sum()) if method == 'NNLS_uniform' else np.sqrt(np.minimum(depth[covered], 20))
    # Thin QR preserves the minimizer and removes the large constant orthogonal residual.
    q, r = np.linalg.qr(atlas[covered] * w[:, None], mode='reduced')
    transform = q.T * (w / depth[covered])
    if method == 'QP_simplex':
        if not len(w) or np.linalg.matrix_rank(r[:, 1:] - r[:, :1]) < atlas.shape[1] - 1:
            return lambda modified: np.full(atlas.shape[1], np.nan)
        scale = w @ w
        gram = r.T @ r / scale
        rhs_transform = (r.T / scale) @ transform
        return lambda modified: simplex_qp(gram, rhs_transform @ modified[covered])
    def solve(modified):
        coef, _ = nnls(r, transform @ modified[covered])
        mass = coef.sum()
        return coef / mass if mass > 0 else np.full(atlas.shape[1], np.nan)
    return solve


def observations(panel, sample, selection, coords):
    sid = sample['sample']
    bam = Path(sample.get('analysis_modbam', sample['bam'])).resolve()
    if panel == 'Zhou38':
        event = extraction.extract(dict(sample=sid, domain='CNS', bam=str(bam)), coords)
        path = Path(event['output']['path'])
        with np.load(path) as z:
            keep = (z['flags'] & 4) > 0
            return (z['cpg_idx'][keep], z['read_idx'][keep], ((z['flags'][keep] & 8) > 0).astype(int),
                    path.with_name('array_extraction.json'))
    cache = FIG / 'cache'
    if sample.get('recall_applied') == 'True':
        cache = FIG / 'cpg_calling/projections' / selection['caller_label'] / 'nanomix/cache'
    path = cache / sid / 'brain_tian.npz'
    receipt = path.with_name('extraction.json')
    event = load_json(receipt)
    saved = next(item for item in event['outputs'] if Path(item['path']) == path)
    if event['bam_identity'] != stamp(bam, False) or sha(path) != saved['sha256']:
        raise ValueError('Tian observations do not match the selected callset for ' + sid)
    with np.load(path) as z:
        n, m = z['n80'].astype(int), z['m80'].astype(int)
        if np.any(m > n):
            raise ValueError('Invalid observed counts for ' + sid)
        index = np.repeat(np.arange(len(n)), n)
        offsets = np.repeat(np.cumsum(n)-n, n)
        return z['marker_idx'][index], z['read_idx'][index], (np.arange(len(index))-offsets < m[index]).astype(int), receipt


def simulate(atlas, sites, rid, depth, nreads, stage, rng, cfg):
    k = atlas.shape[1]
    if stage == 'development':
        sets = [rng.choice(k, size=(1, min(3,k), k)[i % 3], replace=False)
                for i in range(cfg['development_mixtures_per_mask'])]
    else:
        sets = [[j] for _ in range(4) for j in range(k)]
        for _ in range(24):
            sets.extend(np.array_split(rng.permutation(k), int(np.ceil(k / 4))))
    fits = {m: solver(atlas, depth, m) for m in METHODS}
    truth, predictions = [], {m: [] for m in METHODS}
    for chosen in sets:
        counts = 1 + rng.multinomial(nreads-len(chosen), rng.dirichlet(np.ones(len(chosen))))
        origins = rng.permutation(np.repeat(chosen, counts))
        truth.append(np.bincount(origins, minlength=k) / nreads)
        calls = rng.random(len(sites)) < atlas[sites, origins[rid]]
        modified = np.bincount(sites, weights=calls, minlength=len(atlas))
        for m, solve in fits.items():
            predictions[m].append(solve(modified))
    return {'truth': np.array(truth), **{m: np.array(v) for m,v in predictions.items()}}


def process(panel, sample, atlas, classes, labels, obs, policy, cfg, index):
    sites, read_ids, calls, receipt = obs
    sid = sample['sample']
    distinct, rid = np.unique(read_ids, return_inverse=True)
    nr = len(distinct)
    depth = np.bincount(sites, minlength=len(atlas))
    modified = np.bincount(sites, weights=calls, minlength=len(atlas))
    rank = int(np.linalg.matrix_rank((atlas[:,1:] - atlas[:,:1])[depth > 0])) if len(sites) else 0
    eligible = (nr >= policy['min_informative_reads'] and sum(depth>0) >= policy['min_observed_markers']
                and len(sites) >= policy['min_confident_calls'] and rank == len(classes)-1)
    info = dict(sample=sid, observed_cpgs=int(sum(depth>0)), informative_reads=nr, confident_calls=len(sites),
                contrast_rank=rank, analysis_modbam=sample.get('analysis_modbam',sample['bam']), clinical_accuracy_validated=False)
    split = {}
    if eligible:
        for stage, seed in [('development', cfg['development_seed']), ('evaluation', cfg['evaluation_seed'])]:
            split[stage] = simulate(atlas, sites, rid, depth, nr, stage, np.random.default_rng([seed,index]), cfg)
        if not np.all((split['evaluation']['truth']>0).sum(0) == 28):
            raise ValueError('Incomplete recovery design for ' + sid)
    return dict(info=info, eligible=eligible, samples=split, sites=sites, rid=rid, calls=calls, depth=depth,
                modified=modified, receipt=receipt, index=index)


def clinical(atlas, classes, labels, obj, method, policy):
    info = obj['info']
    estimate, lower, upper, err, pos_err, baseline = np.full((6,len(classes)),np.nan)
    ok = obj['eligible']
    if ok:
        estimate = solver(atlas, obj['depth'], method)(obj['modified'])
        baseline = estimate if method == 'NNLS_depth' else solver(atlas, obj['depth'], 'NNLS_depth')(obj['modified'])
        ok = bool(np.isfinite(estimate).all())
    if ok:
        nr, sites = info['informative_reads'], obj['sites']
        rng = np.random.default_rng([20261201,obj['index']])
        boot = []
        for _ in range(policy['bootstrap_replicates']):
            weights = rng.multinomial(nr, np.full(nr,1/nr))[obj['rid']]
            n = np.bincount(sites,weights=weights,minlength=len(atlas))
            m = np.bincount(sites,weights=obj['calls']*weights,minlength=len(atlas))
            boot.append(solver(atlas,n,method)(m))
        lower, upper = np.nanquantile(boot,[.05,.95],axis=0)
        sim = obj['samples']['evaluation']
        errors = np.where(np.isfinite(sim[method]),np.abs(sim[method]-sim['truth']),1.)
        err = np.quantile(errors,.9,axis=0)
        pos_err = [np.quantile(errors[sim['truth'][:,j]>0,j],.9) for j in range(len(classes))]
    rows = []
    for j, c in enumerate(classes):
        rows.append(dict(**info, subtype=c,cell_type=labels[c],method=method,assessable=ok,
                         fraction=estimate[j] if ok else '',lower90=lower[j] if ok else '',upper90=upper[j] if ok else '',
                         depth_nnls_fraction=baseline[j] if ok and np.isfinite(baseline[j]) else '',
                         shift_from_depth_nnls_pp=100*(estimate[j]-baseline[j]) if ok and np.isfinite(baseline[j]) else '',
                         within_atlas_p90_absolute_error=err[j] if ok else '',positive_recovery_p90_error=pos_err[j] if ok else '',
                         positive_recovery_cases=28 if ok else 0,
                         numerically_stable=bool(ok and upper[j]-lower[j]<=policy['max_marginal_interval_width']
                                                 and pos_err[j]<=policy['max_simulated_p90_absolute_error'])))
    return rows


def matches(receipt, expected, caller):
    if not receipt.is_file():
        return False
    old = load_json(receipt)
    if old.get('caller')!=caller or any(old.get(k,{}).get('sha256')!=sha(p) for k,p in expected.items()):
        return False
    items = [old['table'], *old['other_outputs'], *old['extractions'], *old['tian_extractions']]
    if not all(Path(i['path']).is_file() and sha(i['path'])==i['sha256'] for i in items):
        return False
    for item in old['extractions']:
        event = load_json(item['path'])
        bam,bai,output = event['inputs']['bam'],event['inputs']['bai'],event['output']
        if stamp(bam['path'],False)!=bam or sha(bai['path'])!=bai['sha256'] or sha(output['path'])!=output['sha256']:
            return False
    for item in old['tian_extractions']:
        event = load_json(item['path'])
        output = next(i for i in event['outputs'] if Path(i['path']).name=='brain_tian.npz')
        if stamp(event['bam_identity']['path'],False)!=event['bam_identity'] or sha(output['path'])!=output['sha256']:
            return False
    return True


def evaluation_confirmation(bundle, method):
    """Give each atlas equal weight on the reserved known-fraction draws."""
    panel_stats = []
    for _, _, _, objects in bundle.values():
        draws = [o['samples']['evaluation'] for o in objects if o['eligible']]
        truth = np.concatenate([d['truth'] for d in draws])
        prediction = np.concatenate([d[method] for d in draws])
        valid = np.isfinite(prediction).all(axis=1)
        present = truth >= .05
        called = (prediction >= .05) & valid[:, None]
        tp = (present & called).sum(axis=0)
        f1 = 2 * tp / (present.sum(axis=0) + called.sum(axis=0))
        error = np.where(valid, 50 * np.abs(truth - prediction).sum(axis=1), 100)
        panel_stats.append([error.mean(), f1.mean(), valid.mean()])
    return dict(zip(('mean_TV_pp', 'macro_F1', 'assessment_rate'), np.mean(panel_stats, axis=0)))


def main(refit=False):
    sources, selected = resolve_sources(FIG.parent)
    samples = sorted((s for s in read_tsv(sources['library_inventory']) if s['domain']=='CNS'),key=lambda s:s['sample'])
    expected = dict(source=sources['library_inventory'], script=Path(__file__), atlas=ATLAS,tian_atlas=TIAN,
                    taxonomy=TAXONOMY,policy=POLICY,cohort_policy=ROUTING,native_extractor=Path(extraction.__file__),
                    zhou_manifest=FIG/'single_cell/inputs/zhou_atlas_manifest.json',tian_manifest=FIG/'inputs/atlas_manifest.json')
    receipt = HERE/'validation.json'
    if not refit and matches(receipt,expected,selected['caller_label']):
        print('Verified CNS benchmarks and estimates against both atlases and the selected callsets.')
        return
    cfg = load_json(ROUTING)['CNS']
    policy = load_json(POLICY)
    bundle, reports, decisions = {}, {}, {}
    extraction.BENCH = HERE
    for pi,panel in enumerate(cfg['references']):
        records = read_tsv(TIAN if panel=='Tian7' else ATLAS)
        if panel=='Tian7':
            definition=load_json(expected['tian_manifest'])['brain_tian']
            classes=definition['cell_types']
            if set(classes)!=set(list(records[0])[5:]) or len(records)!=definition['markers']:
                raise ValueError('Tian marker count or taxonomy differs from the extraction atlas')
            labels = {c:c for c in classes}
            coords = None
        else:
            manifest = next(a for a in load_json(expected['zhou_manifest']) if a['id']=='sc_zhou_cns38')
            if sha(ATLAS)!=manifest['prepared']['sha256']:raise ValueError('Zhou atlas identity')
            classes = manifest['cells']
            labels = {r['subtype']:r['label'] for r in read_tsv(TAXONOMY) if r['fitted_domain']=='CNS'}
            coords = {(r['chrom'],int(r['start'])):i for i,r in enumerate(records)}
            if len(coords)!=len(records) or set(labels)!=set(classes):raise ValueError('Zhou coordinates or taxonomy')
            write_text_stable(HERE/'inputs/array_markers.bed',''.join(f"{r['chrom']}\t{r['start']}\t{r['end']}\n" for r in records))
        atlas = np.array([[float(r[c]) for c in classes] for r in records])
        if not np.isfinite(atlas).all() or np.any((atlas<0)|(atlas>1)):raise ValueError('Invalid atlas methylation values')
        objs = [process(panel,s,atlas,classes,labels,observations(panel,s,selected,coords),policy,cfg,pi*1000+i)
                for i,s in enumerate(samples)]
        bundle[panel] = (atlas, classes, labels, objs)
        eligible = [o for o in objs if o['eligible']]
        if not eligible:raise ValueError('No eligible clinical coverage masks for '+panel)
        content = dict(classes=classes)
        for stage in ('development','evaluation'):
            entries = [o['samples'][stage] for o in eligible]
            content[stage+'_mask'] = np.concatenate([np.repeat(o['info']['sample'],len(e['truth'])) for o,e in zip(eligible,entries)])
            content.update({stage+'_'+m:np.concatenate([e[m] for e in entries]) for m in ['truth',*METHODS]})
        np.savez_compressed(OUT/(panel+'_benchmark.tmp.npz'), **content)
        (OUT/(panel+'_benchmark.tmp.npz')).replace(OUT/(panel+'_benchmark.npz'))
        decisions[panel] = {}
        for m in METHODS:
            errors=[]
            for o in eligible:
                v=o['samples']['development']
                errors.append(float(np.where(np.isfinite(v[m]).all(1),50*np.abs(v[m]-v['truth']).sum(1),100.).mean()))
            decisions[panel][m] = dict(mean_TV_pp=float(np.mean(errors)),mask_mean_TV_pp=dict(zip([o['info']['sample'] for o in eligible],errors)))
        reports[panel]=[stamp(o['receipt']) for o in objs]
    scores={m:float(np.mean([d[m]['mean_TV_pp'] for d in decisions.values()])) for m in METHODS}
    development_choice = min(METHODS, key=scores.get)
    incumbent = cfg['incumbent']
    confirmation = {m: evaluation_confirmation(bundle, m) for m in {incumbent, development_choice}}
    candidate, baseline = confirmation[development_choice], confirmation[incumbent]
    confirmed = (candidate['mean_TV_pp'] < baseline['mean_TV_pp'] and
                 candidate['macro_F1'] >= baseline['macro_F1'] - cfg['macro_F1_tolerance'] and
                 candidate['assessment_rate'] >= baseline['assessment_rate'])
    chosen = development_choice if confirmed else incumbent
    write_json(OUT/'nnls_selection.json',dict(method=chosen,candidates=METHODS,development_mean_TV_pp=scores,
               development_choice=development_choice,evaluation_confirmation=confirmation,
               panels=decisions,selection=cfg['selection'],development_seed=cfg['development_seed'],
               evaluation_seed=cfg['evaluation_seed'],clinical_accuracy_validated=False))
    for panel,(atlas,classes,labels,objs) in bundle.items():
        rows=[r for o in objs for r in clinical(atlas,classes,labels,o,chosen,policy)]
        path=OUT/('tian_projections.tsv' if panel=='Tian7' else 'clinical_projections.tsv')
        write_tsv(path.with_suffix('.tmp'),rows)
        path.with_suffix('.tmp').replace(path)
    write_json(receipt,dict(status='passed',completed_at=now(),caller=selected['caller_label'],method=chosen,
               states=bundle['Zhou38'][1],**{k:stamp(p) for k,p in expected.items()},
               extractions=reports['Zhou38'],tian_extractions=reports['Tian7'],table=stamp(OUT/'clinical_projections.tsv'),
               other_outputs=[stamp(OUT/f) for f in ('tian_projections.tsv','Tian7_benchmark.npz','Zhou38_benchmark.npz','nnls_selection.json')],
               selected_callsets=[dict(sample=s['sample'],bam=s.get('analysis_modbam',s['bam'])) for s in samples],
               clinical_accuracy_validated=False,uncertainty='100 whole-read bootstrap resamples. Recovery is conditional on the reference and coverage mask.'))
    print('Selected CNS variant',chosen,scores,flush=True)


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--refit', action='store_true', help='Recompute the constrained fits and the clinical projections.')
    main(cli.parse_args().refit)
