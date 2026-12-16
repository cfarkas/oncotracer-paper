"""Test the extra adult references against held-out studies for the three requested cell types."""
import numpy as np
from observations import OUT, SEED, core, bench
from model import load


def safe_mean(x):
    good=np.isfinite(x)
    return np.divide(np.where(good,x,0).sum(0),good.sum(0),out=np.full(x.shape[1],np.nan),where=good.sum(0)>0)


def challenge(cell,source,study,ref,patient,adult,classes,idx):
    keep=np.flatnonzero(core.eligible(ref)&(ref['study']!=study))
    held=np.flatnonzero(core.eligible(ref)&(ref['study']==study))
    assert not set(ref['group'][keep])&set(ref['group'][held])
    stat=core.ReferenceStats(ref,classes,keep)
    k=classes.index(cell)
    assert not stat.supported[k]
    if cell=='Basophil':
        ix=adult['basophil_regions']
        target=np.full(len(ref['features']),np.nan)
        target[ix]=adult['basophils'].mean(0)
    else:
        measured=adult['adult_eosinophils' if cell=='Eosinophil' else 'adult_erythroid']
        target=safe_mean(measured)
    # The newly imported biological material is the only source of the target in this experiment.
    # An erythroblast-derived signature is scored at the erythroid LINEAGE level only.
    others=[j for j in range(len(classes)) if stat.supported[j]]
    retained=sorted(others+[k])
    A=stat.A.copy();A[:,k]=target
    possible=np.isfinite(A[:,retained]).all(1)&(patient['sites']>0).any(0)
    if cell=='Basophil':
        ix=np.flatnonzero(possible)
    else:
        candidates=np.flatnonzero(possible)
        separ=np.min(np.abs(target[candidates,None]-A[candidates][:,others]),axis=1)
        weighted=separ*np.sqrt((patient['sites'][:,candidates]>0).mean(0))
        marker=candidates[np.argsort(-weighted,kind='stable')[:1200]]
        old_panel=core.reproducible_panel(stat,patient,100)
        ix=np.unique(np.concatenate([marker,old_panel[possible[old_panel]]]))
    test_types=set(classes[j] for j in retained)&set(ref['fine'][held])
    data=bench.simulate_many(ref,patient,classes,held,ix,24,SEED+621+idx,'read',bench.RHO,chunks=6,allowed_classes=test_types)
    results=[]
    for number,(m,n,c) in enumerate(zip(data['meth'],data['sites'],data['calls'])):
        x=np.divide(m,c,out=np.full(len(c),np.nan),where=c>0)
        p=core.codex_nnls(A[ix][:,retained],x,n)
        truth=float(data['y'][number,k])
        results.append(dict(target=cell,target_scope='erythroid lineage only' if cell=='Erythroid progenitor' else 'sorted cell type',
              augmented_source=source,held_study=study,mixture=number,coverage_mask=patient['samples'][data['mask'][number]],
              true_target_fraction=truth,estimated_target_fraction=float(p[retained.index(k)]) if p is not None else '',
              observed_regions=int((n>0).sum()),observed_sites=int(n.sum())))
    valid=[r for r in results if r['estimated_target_fraction']!='']
    positive=[r for r in valid if r['true_target_fraction']>0]
    negative=[r for r in valid if r['true_target_fraction']==0]
    def avg(xs):return float(np.mean(xs)) if len(xs) else ''
    report=dict(target=cell,scope=results[0]['target_scope'],reference=source,held_study=study,held_target_profiles=int((ref['fine'][held]==cell).sum()),
                comparison='Single additional adult source supplies this target; the other training sources have zero target profiles.',
                available_signature_regions=len(ix),attempts=len(results),assessable=len(valid),positive_assessable=len(positive),absent_assessable=len(negative),
                positive_MAE_pp=avg([100*abs(r['true_target_fraction']-r['estimated_target_fraction']) for r in positive]),
                absent_FPR_pct=avg([100*(r['estimated_target_fraction']>.05) for r in negative]),
                median_observed_regions=float(np.median([r['observed_regions'] for r in results])))
    return report,results


def main():
    bench.WORKERS=6
    ref=core.load_references();patient=core.load_patients();adult=load(OUT/'adult_reference_data.npz')
    classes=core.class_list(ref)
    settings=[('Basophil','GSE54647','GSE167998'),('Eosinophil','GSE35069','GSE167998'),
              ('Erythroid progenitor','GSE56491 cultured adult erythroblasts','GSE186458')]
    reports=[];rows=[]
    for i,(cell,source,study) in enumerate(settings):
        summary,data=challenge(cell,source,study,ref,patient,adult,classes,i)
        reports.append(summary);rows.extend(data);print(summary,flush=True)
    core.write_tsv(OUT/'adult_source_transfer.tsv',reports)
    core.write_tsv(OUT/'adult_source_transfer_cases.tsv',rows)
    core.write_json(OUT/'adult_source_transfer.json',dict(scope='Separate inter-study NNLS transfer experiments. No results or GSE35069 profiles enter the primary VAE training.',
        script=core.stamp(__file__),reference_inventory=core.stamp(OUT/'adult_reference_inventory.tsv'),
        outputs=[core.stamp(OUT/f) for f in ['adult_source_transfer.tsv','adult_source_transfer_cases.tsv']],
        minimum_observed_regions=50,minimum_observed_sites=100,clinical_accuracy_validated=False))
if __name__=='__main__':main()
