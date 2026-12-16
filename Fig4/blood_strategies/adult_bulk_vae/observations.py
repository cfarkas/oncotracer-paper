"""Reconstruct the locked benchmark observations and create disjoint fitting simulations."""
from pathlib import Path
import os
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
FIG = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / 'scripts'))
import core
import run_benchmark as bench

ORIGINAL = HERE.parent / 'run_20261128'
OUT = HERE / 'run_20261201'
SEED = 20261201


def store_array(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def record(data, cols, path, expected=None):
    if expected is not None:
        with np.load(expected) as z:
            assert np.array_equal(data['mask'], z['mask'])
            assert np.array_equal(data['y'], z['y'], equal_nan=True)
            assert np.array_equal((data['sites']>0).sum(1), z['observed_regions_universe'])
            if 'profiles' in z:
                assert np.array_equal(data['profiles'],z['profiles'])
    store_array(path, **{k:data[k][:,cols] for k in ('sites','calls','meth')},
                **{k:data[k] for k in ('y','mask','profiles') if k in data})


def prepare(name, fold, ref, patient, classes):
    out = OUT/'observations'/name
    receipt = out/'verified.json'
    if receipt.exists():
        for item in core.load_json(receipt)['files']:
            core.verify(item)
        return
    fit, test = core.outer_partition(ref,fold)
    stat = core.ReferenceStats(ref,classes,fit)
    original_models = ORIGINAL/'models'/name
    with np.load(original_models/'encoder_decoder_panel.npz') as z:
        ix = z['ix']
        np.testing.assert_array_equal(z['supported'],stat.supported)
    tuning = core.load_json(original_models/'tuning.json')
    quotas = {tuning[k]['quota'] for k in ('NNLS_reproducible','NNLS_platform_offset','BRM')}
    panels = [core.reproducible_panel(stat,patient,q) for q in quotas]
    ext = core.external_tests(ref)
    protected = test if fold>=0 else np.concatenate(list(ext.values()))
    old_nnls = bench.incumbent_panels(ref,fold,classes,set(ref['group'][protected]))
    universe = np.unique(np.concatenate([ix,core.codex_panel(ref,patient,classes,fit),*panels,*[x['ix'] for x in old_nnls]]))
    cols = np.searchsorted(universe,ix)
    assert np.array_equal(universe[cols],ix)
    lookup = np.arange(len(ix))
    store_array(out/'panel.npz',ix=ix,A=stat.A[ix],supported=stat.supported,classes=np.asarray(classes))
    base = bench.SEED+40000+1000*(fold+2)
    sets = [(name,test,0)] if fold>=0 else [(key,arr,2*j) for j,(key,arr) in enumerate(ext.items())]
    for key,profiles,j in sets:
        allowed = bench.allowed_classes(ref,classes,profiles,stat)
        data = bench.simulate_many(ref,patient,classes,profiles,universe,48,base+100*j,'read',bench.RHO,chunks=8,allowed_classes=allowed)
        record(data,cols,out/(key+'.npz'),ORIGINAL/'predictions'/f'{name}__{key}__read.npz')
    if fold<0:
        record(core.clinical_observations(patient,universe),cols,out/'clinical.npz',ORIGINAL/'predictions/final__clinical__measured.npz')
    # Split by donor/study group for fitting the new variational head and its interval calibration.
    # The published, fixed encoder had previously seen all outer fitting groups.
    keep,cal = bench.replicates(ref,fit,fold)[0]
    assert not set(ref['group'][keep])&set(ref['group'][cal])
    assert not set(ref['group'][fit])&set(ref['group'][protected])
    records = {}
    for label,profiles,per_mask,shift,seed in [('training',keep,320,0.65,301),('calibration',cal,48,0,302)]:
        data=bench.simulate_many(ref,patient,classes,profiles,ix,per_mask,SEED+1100*(fold+2)+seed,
                                 'read',bench.TRAIN_RHOS if label=='training' else bench.RHO,chunks=12,
                                 allowed_classes=bench.allowed_classes(ref,classes,profiles,stat),platform_shift=shift)
        record(data,lookup,out/(label+'.npz'))
        records[label] = {'groups':sorted(set(ref['group'][profiles])), 'profiles':len(profiles),'mixtures':len(data['mask'])}
    core.write_json(receipt,dict(partition=name,files=[core.stamp(p) for p in sorted(out.glob('*.npz'))],
                    fitting=records,protected_groups=sorted(set(ref['group'][protected])),
                    primary_observations_matched=['truth','donor profile IDs','coverage mask','observed region count'],
                    baseline_code=core.stamp(bench.__file__),script=core.stamp(__file__)))
    print(name,'paired observations and fitting pools ready',flush=True)


if __name__=='__main__':
    bench.WORKERS = 6
    reference = core.load_references()
    patients = core.load_patients()
    for key,value in bench.PARTITIONS.items():
        prepare(key,value,reference,patients,core.class_list(reference))
