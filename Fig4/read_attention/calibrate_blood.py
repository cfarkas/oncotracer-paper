"""Make donor-separated calibration predictions for mixtures of four frozen blood methods."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'blood_strategies/adult_bulk_vae'))
import model as vae
from observations import ORIGINAL, OUT, SEED, bench, core, store_array
import neural

PROTOCOL = HERE / 'ensemble_protocol.json'
CACHE = HERE / 'predictions/ensemble_calibration'


def prepare(part, fold, ref, patient, policy):
    folder = ORIGINAL / 'models' / part
    panel_path = OUT / 'observations' / part / 'panel.npz'
    weights = OUT / 'models' / part / 'adult_bulk_vae' / 'weights.pt'
    calibration = OUT / 'observations' / part / 'verified.json'
    inputs = [PROTOCOL, Path(__file__), Path(bench.__file__), Path(core.__file__), Path(vae.__file__),
              Path(neural.__file__), panel_path, weights, folder / 'encoder_decoder.pt', folder / 'tuning.json',
              OUT / 'adult_reference_data.npz', calibration, ORIGINAL / 'provenance/inputs.json']
    stamps = [core.stamp(path) for path in inputs]
    target = CACHE / (part + '.npz')
    receipt = target.with_suffix('.json')
    if receipt.exists():
        old = core.load_json(receipt)
        if old['inputs'] == stamps and target.is_file() and core.stamp(target) == old['output']:
            return
    fit, test = core.outer_partition(ref, fold)
    _, cal = bench.replicates(ref, fit, fold)[0]
    cal_groups = set(ref['group'][cal])
    external = np.concatenate(list(core.external_tests(ref).values()))
    protected = set(ref['group'][np.concatenate([test, external])])
    recorded_groups = core.load_json(calibration)['fitting']['calibration']['groups']
    if cal_groups & protected or not set(cal) <= set(fit) or sorted(cal_groups) != recorded_groups:
        raise ValueError('Calibration donors overlap protected tests or differ from the archived fitting partition')
    panel = vae.load(panel_path)
    classes = core.class_list(ref)
    if list(panel['classes']) != classes:
        raise ValueError('Encoder and Bayesian state orders differ')
    stats = core.ReferenceStats(ref, classes, fit)
    tuned = core.load_json(folder / 'tuning.json')
    b = tuned['BRM']
    indices = {m:core.reproducible_panel(stats, patient, tuned[m]['quota']) for m in ('BRM','NNLS_reproducible')}
    indices['encoder_decoder'] = panel['ix']
    universe = np.unique(np.concatenate(list(indices.values())))
    panels = {m:core.Panel(m, ix, stats, universe) for m,ix in indices.items()}
    seed = policy['seed'] + 1009 * (fold + 2)
    data = bench.simulate_many(ref, patient, classes, cal, universe, policy['mixtures_per_coverage_mask'],
                              seed, 'read', bench.RHO, chunks=8,
                              allowed_classes=bench.allowed_classes(ref, classes, cal, stats))
    brm = bench.brm_model(panels['BRM'], b['lam'], b['outlier'], b['temper'])
    pred = {'BRM':core.batch_fit(data, panels['BRM'], 'brm', workers=bench.WORKERS, model=brm)['pred'],
            'NNLS_reproducible':core.batch_fit(data, panels['NNLS_reproducible'], 'nnls', workers=bench.WORKERS)['pred']}
    enc = neural.EncoderDecoder(len(panel['ix']), classes)
    enc.load_state_dict(torch.load(folder / 'encoder_decoder.pt', weights_only=True, map_location='cpu'))
    enc.eval()
    ed = {k:data[k][:,panels['encoder_decoder'].columns] for k in ('sites','calls','meth')}
    ed.update(y=data['y'], mask=data['mask'])
    A, shift, erythroid = vae.decoder(panel, vae.load(OUT/'adult_reference_data.npz'), True)
    prep = vae.encode_data(ed, A, enc, panel['supported'], 'cpu', SEED+3)
    pred['encoder_decoder'] = np.where(prep['ok'][:,None],prep['ed'],np.nan)
    adult = vae.BulkVAE(A, shift, panel['supported'], erythroid)
    adult.load_state_dict(torch.load(weights, weights_only=True, map_location='cpu'))
    pred['adult_bulk_vae'] = vae.predict(adult, prep, SEED+2)[0]
    store_array(target, y=data['y'], mask=data['mask'], profiles=data['profiles'], classes=panel['classes'],
                **{'pred_'+m:p for m,p in pred.items()})
    core.write_json(receipt, dict(partition=part, inputs=stamps, seed=seed, mixtures=len(data['y']),
                   calibration_groups=sorted(cal_groups), excluded_groups=sorted(protected), output=core.stamp(target)))
    print(part, len(data['y']), 'calibration mixtures;', len(cal_groups), 'source groups', flush=True)


def main():
    bench.WORKERS = 6
    torch.set_num_threads(1)
    policy = json.loads(PROTOCOL.read_text())
    ref = core.load_references()
    patient = core.load_patients()
    for part,fold in bench.PARTITIONS.items():
        prepare(part, fold, ref, patient, policy)


if __name__ == '__main__':
    main()
