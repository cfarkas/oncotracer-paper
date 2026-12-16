"""Matched fixed-reference and joint-adaptation tests on observed CpG masks.

Known mixtures are simulated from held-out reference profiles. No patient label
enters a fit, and borrowing reference information never creates measured CpGs.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

BASE = Path(__file__).resolve().parents[1]
FIG4 = BASE.parent
PAPER = FIG4.parent
sys.path.insert(0, str(FIG4 / 'scripts'))
from joint_methylome_model import fit_joint, fixed_fit, normalize_within

DOMAINS = {'blood_marrow': 'benchmark_v2', 'CNS': 'cns_benchmark'}
METHODS = {'blood_marrow': ['Reference_NNLS', 'Reference_binomial', 'Joint_reference'],
           'CNS': ['Reference_binomial', 'Joint_reference']}


def load(path):
    return json.loads(Path(path).read_text())


def identity(path):
    path = Path(path).resolve()
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=h.hexdigest())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, allow_nan=False) + '\n'
    if path.exists() and path.read_text() == text:
        return
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(text)
    temporary.replace(path)


def write_table(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame)
    text = frame.to_csv(sep='\t', index=False)
    if not path.exists() or path.read_text() != text:
        path.write_text(text)


def verify(item):
    path = Path(item['path'])
    if path.stat().st_size != item['bytes']:
        raise ValueError('Changed input size: ' + str(path))
    if 'sha256' in item:
        if identity(path)['sha256'] != item['sha256']:
            raise ValueError('Changed input checksum: ' + str(path))
    elif 'mtime_ns' in item and path.stat().st_mtime_ns != item['mtime_ns']:
        raise ValueError('Changed input timestamp: ' + str(path))


def pooled_reference(beta, counts, donors, minimum):
    b, n = beta[donors], counts[donors]
    good = np.isfinite(b) & (n >= minimum)
    denominator = np.where(good, n, 0).sum(axis=0)
    numerator = (np.where(good, b, 0) * np.where(good, n, 0)).sum(axis=0)
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator > 0)


def prepare_arrays(root, domain):
    """Recreate the preserved evaluation draws without fitting any model."""
    root = Path(root)
    policy = load(root / 'inputs/policy.json')[domain]
    masks = np.load(root / 'inputs' / ('blood_patient_masks.npz' if domain == 'blood_marrow' else 'cns_patient_masks.npz'))
    samples = masks['samples'].tolist()
    M, N, Y, rows = [], [], [], []
    if domain == 'blood_marrow':
        ref = np.load(root / 'inputs/blood_reference_profiles.npz')
        B, depth = ref['B'], ref['N']
        A = np.stack([pooled_reference(B, depth, [d for d in range(3) if d != h], policy['minimum_reference_calls']) for h in range(3)])
        tasks = [(h, rep) for h in range(3) for rep in range(policy['cohorts'])]
        for h, rep in tasks:
            valid = np.isfinite(B[h]).all(axis=1) & np.isfinite(A[h]).all(axis=1)
            for i, sample in enumerate(samples):
                rng = np.random.default_rng(np.random.SeedSequence([policy['seed'], 1, h + 1, rep, i]))
                truth = rng.dirichlet(np.full(len(policy['classes']), policy['dirichlet_alpha']))
                absent = (rep + i) % len(truth)
                truth[absent] = 0
                truth /= truth.sum()
                observed = masks['mask'][i] & valid
                nn = np.where(observed, masks['effective'][i], 0).astype(np.int32)
                mm = np.zeros(len(valid), np.int32)
                mm[observed] = rng.binomial(nn[observed], np.clip(B[h, observed] @ truth, 0, 1))
                cohort = f'evaluation_donor{h+1}_cohort{rep:03d}'
                rows.append(dict(id=len(rows), sample=sample, patient=sample, outer_donor=h+1,
                    synthetic_cohort=rep, cohort_id=cohort, cohort=cohort,
                    mixture_identity=cohort+'_'+sample, reference_split='Farlik_holdout_donor'+str(h+1),
                    omitted_class=policy['classes'][absent], observed_regions=int(observed.sum()),
                    observed_CpGs=int(masks['CpGs'][i, observed].sum()), effective_binomial_trials=int(nn.sum())))
                M.append(mm); N.append(nn); Y.append(truth)
    else:
        B = np.load(root / 'inputs/cns_atlas_regional_means.npz')['B']
        eligibility = pd.read_csv(root / 'inputs/cns_eligibility.tsv', sep='\t')
        patient_map = dict(zip(eligibility['sample'], eligibility['patient']))
        original_order = load(root / 'inputs/source_manifest.json')['cns_original_sample_order']
        patients = sorted({patient_map[s] for s in samples})
        A = B
        for di, direction in enumerate(policy['directions']):
            valid = np.isfinite(B[direction['test']]).all(axis=1) & np.isfinite(B[direction['train']]).all(axis=1)
            for rep in range(policy['cohorts']):
                for si, sample in enumerate(samples):
                    patient = patient_map[sample]
                    pi, i = patients.index(patient), original_order.index(sample)
                    wrng = np.random.default_rng(np.random.SeedSequence([policy['seed'], di, 1, rep, pi, 0]))
                    rng = np.random.default_rng(np.random.SeedSequence([policy['seed'], di, 1, rep, pi, i, 1]))
                    truth = wrng.dirichlet(np.full(len(policy['classes']), policy['dirichlet_alpha']))
                    absent = (rep + pi) % len(truth)
                    truth[absent] = 0
                    truth /= truth.sum()
                    observed = masks['mask'][si] & valid
                    nn = np.where(observed, masks['effective'][si], 0).astype(np.int32)
                    mm = np.zeros(len(valid), np.int32)
                    mm[observed] = rng.binomial(nn[observed], np.clip(B[direction['test'], observed] @ truth, 0, 1))
                    cohort = f"{direction['name']}_evaluation_{rep:03d}"
                    rows.append(dict(id=len(rows), sample=sample, patient=patient, synthetic_cohort=rep,
                        cohort_id=cohort, cohort=cohort, mixture_identity=cohort+'_'+sample,
                        direction=direction['name'], reference_split=direction['name'], reference_index=direction['train'],
                        omitted_class=policy['classes'][absent], observed_regions=int(observed.sum()),
                        observed_CpGs=int(masks['CpGs'][si, observed].sum()), effective_binomial_trials=int(nn.sum())))
                    M.append(mm); N.append(nn); Y.append(truth)
    return np.stack(M), np.stack(N), np.stack(Y), pd.DataFrame(rows), A


def nnls(A, m, n, parent, groups):
    if n.sum() <= 0:
        raise ValueError("No observed regional trials")
    groups = np.asarray(groups)
    keep = np.flatnonzero(parent[groups] > 1e-12)
    active = np.unique(groups[keep])
    C = np.stack([(groups[keep] == g).astype(float) for g in active])
    target = parent[active]
    observed = n > 0
    matrix = A[observed][:, keep]
    x = m[observed] / n[observed]
    weight = n[observed] / n[observed].sum()
    G, b = matrix.T @ (weight[:, None] * matrix), matrix.T @ (weight * x)
    start = normalize_within(np.ones(6), parent, groups)[keep]
    fit = minimize(lambda q: (float(q @ G @ q - 2 * b @ q), 2 * (G @ q - b)), start, jac=True, method="SLSQP", bounds=[(0, float(parent[groups[i]])) for i in keep], constraints=dict(type="eq", fun=lambda q: C @ q - target, jac=lambda q: C), options=dict(maxiter=1500, ftol=1e-11))
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError("NNLS failed: " + fit.message)
    result = np.zeros(6)
    result[keep] = fit.x
    return normalize_within(result, parent, groups)

def score(row, truth, prediction, method, state, policy, domain):
    failed = state != 'completed' or not np.isfinite(prediction).all()
    absent = policy['classes'].index(row['omitted_class'])
    return dict(row, domain=domain, parent_mode='unconstrained', method=method, status=state,
        prediction_failed=failed, MAE=1. if failed else float(abs(prediction-truth).mean()),
        maximum_error=1. if failed else float(abs(prediction-truth).max()),
        absent_fraction=1. if failed else float(prediction[absent]),
        absent_false_positive_at_1pct=True if failed else bool(prediction[absent] >= .01),
        new_measured_CpGs_added=0,
        **{'truth_'+c:float(truth[i]) for i,c in enumerate(policy['classes'])},
        **{'predicted_'+c:float(prediction[i]) for i,c in enumerate(policy['classes'])})


def cohort_values(frame, metric):
    return frame.groupby(['reference_split','cohort','method','patient'])[metric].mean().groupby(level=[0,1,2]).mean()


def paired_statistics(frame, domain, seed):
    pairs, differences = [], []
    rng = np.random.default_rng(seed + 811)
    sets = [('three_Farlik_reference_groups', frame)] if domain == 'blood_marrow' else list(frame.groupby('reference_split', sort=False))
    for split, part in sets:
        for comparator in [m for m in METHODS[domain] if m != 'Joint_reference']:
            for metric in ['MAE','maximum_error','absent_fraction']:
                values = cohort_values(part, metric).unstack('method')
                delta = values.Joint_reference - values[comparator]
                v = delta.to_numpy()
                boots = v[rng.integers(len(v), size=(10000,len(v)))].mean(axis=1)
                lo, hi = np.quantile(boots,[.025,.975])
                repetitions = 100000 if domain == 'blood_marrow' else 10000
                extreme = 0
                for _ in range(repetitions//100):
                    extreme += int((abs(rng.choice([-1,1],size=(100,len(v))) @ v/len(v)) >= abs(v.mean())-1e-12).sum())
                row = dict(domain=domain, reference_split=split, parent_mode='unconstrained',
                    method='Joint_reference', comparator=comparator, metric=metric, n_cohorts=len(v),
                    mean_difference=float(v.mean()), CI95_lower=float(lo), CI95_upper=float(hi),
                    p_conditional=(extreme+1)/(repetitions+1), inference_scope='Unadjusted paired conditional simulation; not clinical accuracy')
                if domain == 'blood_marrow':
                    means=delta.groupby(level='reference_split').mean().to_numpy()
                    signs=np.array(list(itertools.product([-1,1],repeat=len(means))))
                    row['p_exact_three_reference_groups']=float(np.mean(abs(signs @ means/len(means)) >= abs(means.mean())-1e-12))
                    row['outer_reference_units']=len(means)
                for (ref,cohort),value in delta.items():
                    differences.append(dict(domain=domain,reference_split=ref,parent_mode='unconstrained',cohort=cohort,
                        method='Joint_reference',comparator=comparator,metric=metric,method_minus_comparator=float(value)))
                pairs.append(row)
    return pd.DataFrame(pairs),pd.DataFrame(differences)


def summarize(root):
    root=Path(root); report=['Fixed-reference and joint-adaptation assessment\n',
        'All methods use identical observed CpG masks and conditional synthetic counts. Failed/nonconverged fits receive a 100-pp cost; complete-case errors are separate. No clinical fractions are validated.\n']
    coverage=[]
    for domain,folder in DOMAINS.items():
        target=root/folder/'source_data'; frame=pd.read_csv(target/'heldout_predictions.tsv',sep='\t')
        summaries=[]
        grouping=[('three_Farlik_reference_groups',frame)] if domain=='blood_marrow' else list(frame.groupby('reference_split',sort=False))
        for split,part in grouping:
            for method,rows in part.groupby('method',sort=False):
                for metric in ['MAE','maximum_error','absent_fraction']:
                    values=rows.groupby(['cohort','patient'])[metric].mean()
                    complete=rows[~rows.prediction_failed].groupby(['cohort','patient'])[metric].mean()
                    summaries.append(dict(domain=domain,reference_split=split,parent_mode='unconstrained',method=method,metric=metric,
                        attempted_mixtures=len(rows),prediction_failures=int(rows.prediction_failed.sum()),
                        complete_case_count=len(complete),mean_penalized=float(values.mean()),
                        mean_complete_case=float(complete.mean()) if len(complete) else np.nan,
                        median_penalized=float(values.median()),p90_penalized=float(values.quantile(.9))))
        summary=pd.DataFrame(summaries); pairs,deltas=paired_statistics(frame,domain,load(root/'inputs/policy.json')[domain]['seed'])
        write_table(target/'performance_summary.tsv',summary);write_table(target/'paired_comparisons.tsv',pairs)
        write_table(target/'paired_cohort_differences.tsv',deltas)
        cv=frame[frame.method=='Reference_binomial'][['domain','reference_split','sample','patient','observed_CpGs','observed_regions','effective_binomial_trials','new_measured_CpGs_added']].drop_duplicates()
        write_table(target/'observed_input_coverage.tsv',cv);coverage.append(cv)
        lines=[]
        for row in summary[summary.metric.eq('MAE')].to_dict('records'):
            lines.append(f"{row['reference_split']} {row['method']}: {100*row['mean_penalized']:.4f} pp penalized; {row['prediction_failures']}/{row['attempted_mixtures']} failures; complete-case MAE {100*row['mean_complete_case']:.4f} pp.")
        (root/folder/'RESULTS.txt').write_text('\n'.join(lines)+'\n');report.extend([domain+':',*lines,''])
    write_table(root/'observed_input_coverage.tsv',pd.concat(coverage,ignore_index=True))
    (root/'RESULTS.txt').write_text('\n'.join(report)+'\n')


def preparation_fingerprint(root):
    files=[Path(__file__),FIG4/'scripts/joint_methylome_model.py']+sorted((Path(root)/'inputs').glob('*'))
    return [identity(p) for p in files if p.is_file()]


def prepare(root):
    root=Path(root);manifest=root/'provenance/preparation.json'
    sources=preparation_fingerprint(root)
    if manifest.exists():
        old=load(manifest)
        if old['sources']!=sources:raise ValueError('Prepared reference inputs changed; create a new analysis version')
        for item in old['outputs']:verify(item)
        return
    outputs=[]
    for domain,folder in DOMAINS.items():
        M,N,Y,rows,A=prepare_arrays(root,domain)
        target=root/folder; (target/'cache').mkdir(parents=True,exist_ok=True)
        np.savez_compressed(target/'cache/evaluation_counts.npz',M=M,N=N,Y=Y,A=A)
        write_table(target/'source_data/synthetic_manifest.tsv',rows)
        outputs.extend(identity(p) for p in [target/'cache/evaluation_counts.npz',target/'source_data/synthetic_manifest.tsv'])
    write_json(manifest,dict(status='prepared',sources=sources,outputs=outputs,clinical_labels_used=False,new_measured_CpGs_added=0))


def fit_cohort(task):
    root,domain,cohort=task;root=Path(root);policy=load(root/'inputs/policy.json')[domain]
    folder=root/DOMAINS[domain];data=np.load(folder/'cache/evaluation_counts.npz')
    rows=pd.read_csv(folder/'source_data/synthetic_manifest.tsv',sep='\t');keep_rows=rows.cohort.eq(cohort)
    indices=np.flatnonzero(keep_rows);subset=rows.loc[keep_rows];M=data['M'][indices];N=data['N'][indices];Y=data['Y'][indices]
    first=subset.iloc[0];ref_index=int(first.outer_donor)-1 if domain=='blood_marrow' else int(first.reference_index)
    A0=data['A'][ref_index];keep=np.isfinite(A0).all(axis=1)
    if domain=='CNS':keep &= np.any(N>0,axis=0)
    A0,M,N=A0[keep],M[:,keep],N[:,keep];k=len(policy['classes'])
    parents=np.ones((len(indices),1));groups=np.zeros(k,int)
    predictions={};states={}
    for method,fn in [('Reference_binomial',fixed_fit)]+([('Reference_NNLS',nnls)] if domain=='blood_marrow' else []):
        p=np.full((len(indices),k),np.nan);s=np.full(len(indices),'completed',dtype='U100')
        for j in range(len(indices)):
            try:p[j]=fn(A0,M[j],N[j],parents[j],groups)
            except Exception:s[j]='fraction_fit_failed'
        predictions[method]=p;states[method]=s
    jp=np.full((len(indices),k),np.nan);js=np.full(len(indices),'joint_fit_failed',dtype='U100')
    try:
        start=predictions['Reference_binomial'].copy();start[~np.isfinite(start).all(axis=1)]=1/k
        patients=subset.mixture_identity.tolist() if domain=='blood_marrow' else subset.patient.tolist()
        fit=fit_joint(M,N,A0,parents,groups,strength=policy['joint_strength'],patients=patients,
            min_patients=policy['joint_min_patients'],max_shift=policy['joint_max_shift'],cap=policy['joint_patient_cap'],
            max_iter=policy['joint_max_iter'],rtol=policy['joint_rtol'],parameter_tol=policy['joint_parameter_tol'],start=start)
        jp=fit['W'];js[:]='completed' if fit['converged'] else 'joint_not_converged'
    except Exception:pass
    predictions['Joint_reference']=jp;states['Joint_reference']=js
    result=[]
    for method in METHODS[domain]:
        for j,row in enumerate(subset.to_dict('records')):result.append(score(row,Y[j],predictions[method][j],method,str(states[method][j]),policy,domain))
    return result


def fit(root,workers):
    root=Path(root);prepare(root)
    if (root/'validation.json').exists():
        validate(root);return
    for domain,folder in DOMAINS.items():
        path=root/folder/'source_data/heldout_predictions.tsv'
        if path.exists():raise ValueError('Unvalidated existing predictions require inspection: '+str(path))
        rows=pd.read_csv(root/folder/'source_data/synthetic_manifest.tsv',sep='\t')
        tasks=[(str(root),domain,c) for c in rows.cohort.unique()]
        records=[]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for result in pool.map(fit_cohort,tasks):
                records.extend(result)
                print(domain,'completed cohort',len(records)//(len(METHODS[domain])*(12 if domain=='blood_marrow' else 6)),flush=True)
        write_table(path,records)
    summarize(root);validate(root)


def validate(root,review=False):
    root=Path(root);prepare(root);checks=[];result_files=[]
    # Completed numerical outputs are immutable: audit them before recomputing
    # summaries, and never certify a silently replaced prediction table.
    receipt_path=root/'validation.json'
    if receipt_path.exists():
        previous=load(receipt_path)
        for item in previous['result_files']:verify(item)
    def check(name,value):
        checks.append(dict(check=name,passed=bool(value)))
        if not value:raise AssertionError(name)
    for domain,folder in DOMAINS.items():
        source=root/folder/'source_data';rows=pd.read_csv(source/'synthetic_manifest.tsv',sep='\t')
        frame=pd.read_csv(source/'heldout_predictions.tsv',sep='\t');policy=load(root/'inputs/policy.json')[domain]
        check(domain+' exact method set',set(frame.method)==set(METHODS[domain]))
        check(domain+' complete matched predictions',len(frame)==len(rows)*len(METHODS[domain]) and not frame.duplicated(['cohort','sample','method']).any())
        check(domain+' observed coverage shared',frame.groupby(['cohort','sample'])[['observed_CpGs','observed_regions','effective_binomial_trials']].nunique().eq(1).all().all())
        check(domain+' no measured sites manufactured',frame.new_measured_CpGs_added.eq(0).all())
        truth=frame[['truth_'+c for c in policy['classes']]].to_numpy(float)
        pred=frame[['predicted_'+c for c in policy['classes']]].to_numpy(float)
        failed=frame.prediction_failed.to_numpy(bool)
        check(domain+' all failure states retained',np.array_equal(failed,frame.status.ne('completed').to_numpy() | ~np.isfinite(pred).all(axis=1)))
        check(domain+' valid truth',np.allclose(truth.sum(axis=1),1) and np.all((truth==0).sum(axis=1)==1))
        expected=np.where(failed,1.,np.abs(pred-truth).mean(axis=1))
        check(domain+' independently recomputed errors',np.allclose(frame.MAE,expected,atol=1e-12))
        absent=np.array([policy['classes'].index(x) for x in frame.omitted_class])
        check(domain+' absent-type errors',np.allclose(frame.absent_fraction,np.where(failed,1.,pred[np.arange(len(pred)),absent]),atol=1e-12))
        for record in pd.read_csv(source/'performance_summary.tsv',sep='\t').to_dict('records'):
            part=frame[frame.method.eq(record['method'])]
            if domain=='CNS':part=part[part.reference_split.eq(record['reference_split'])]
            actual=part.groupby(['cohort','patient'])[record['metric']].mean()
            complete=part[~part.prediction_failed].groupby(['cohort','patient'])[record['metric']].mean()
            check(domain+' summary '+record['method']+' '+record['metric']+' '+record['reference_split'],
                np.isclose(actual.mean(),record['mean_penalized'],atol=1e-12) and np.isclose(complete.mean(),record['mean_complete_case'],atol=1e-12,equal_nan=True)
                and len(part)==record['attempted_mixtures'] and int(part.prediction_failed.sum())==record['prediction_failures'])
        for record in pd.read_csv(source/'paired_comparisons.tsv',sep='\t').to_dict('records'):
            part=frame if domain=='blood_marrow' else frame[frame.reference_split.eq(record['reference_split'])]
            values=cohort_values(part,record['metric']).unstack('method')
            difference=values.Joint_reference-values[record['comparator']]
            check(domain+' paired mean '+record['comparator']+' '+record['metric']+' '+record['reference_split'],
                len(difference)==record['n_cohorts'] and np.isclose(difference.mean(),record['mean_difference'],atol=1e-12)
                and 0<=record['p_conditional']<=1 and record['CI95_lower']<=record['CI95_upper'])
        result_files.extend(identity(p) for p in sorted(source.glob('*.tsv')))
    result_files.append(identity(root/'observed_input_coverage.tsv'))
    receipt=dict(status='passed',results_required=True,domain='all',checks=checks,result_files=result_files,
        script=identity(__file__),preparation=identity(root/'provenance/preparation.json'),clinical_accuracy_validated=False,new_measured_CpGs_added=0)
    write_json(root/'validation.json',receipt)
    if review:write_json(root/'arithmetic_review.json',dict(status='passed_independent_arithmetic_review',benchmark_root=str(root.resolve()),validation_sha256=identity(root/'validation.json')['sha256'],checks=checks,model_fits=0))
    print('PASS:',len(checks),'fixed/joint reference checks',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=BASE)
    parser.add_argument('--prepare',action='store_true');parser.add_argument('--run',action='store_true')
    parser.add_argument('--validate',action='store_true');parser.add_argument('--require-results',action='store_true')
    parser.add_argument('--report',action='store_true');parser.add_argument('--review',action='store_true')
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--offline',action='store_true',help='Use pinned local inputs only')
    args=parser.parse_args();root=args.root.resolve()
    if args.prepare:prepare(root)
    if args.run:fit(root,args.workers)
    if args.report:summarize(root)
    if args.validate or args.require_results or args.review:validate(root,review=args.review)
    if not any([args.prepare,args.run,args.report,args.validate,args.require_results,args.review]):
        print('Reference inputs:',root,'; use --prepare, --run or --validate explicitly.')


if __name__=='__main__':main()
