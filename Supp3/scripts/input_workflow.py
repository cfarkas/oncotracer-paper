"""Read the actual reference splits, model parameters and mixture predictions for S3."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark_figures import ACRONYMS, cns_comparison
from blood_ensembles import CANDIDATES, COMPONENTS, blend
from method_art import SHORT
from score import CONSENSUS, UNSEEN
from reference_refit import result_path

PAGE_WIDTH, PAGE_HEIGHT = 648, 886
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from run_settings.paper_figures.supplement_style import INK, TEAL, RUST, PURPLE

# Categorical colors for the three largest contributors in the illustrated mixture.
MIXTURE_COLORS = (RUST, TEAL, PURPLE, "#c9d1d5")


def training_design(paper, run, routes, choice, displayed):
    inputs = result_path(run / 'provenance/inputs.json')
    source = json.loads(inputs.read_text())
    registry = Path(source['references']['path']).with_name('reference_profiles.tsv')
    model = result_path(run / 'models/final/encoder_decoder.json')
    tian = paper / 'Fig4/inputs/atlas_manifest.json'
    zhou = paper / 'Fig4/cns_fine/validation.json'
    refs = pd.read_csv(registry, sep='\t', keep_default_na=False)
    fit = refs[refs.role.isin(['train', 'auxiliary_fine_reference']) & refs.fine.ne('')]
    if sorted(fit.fine.unique()) != sorted(source['classes']):
        raise ValueError('The admitted reference labels disagree with the benchmark.')
    # A donor can contribute several cell populations. Keep those profiles together.
    # Some sources have only a study-level identifier for splitting.
    if fit.groupby('group').fold.nunique().ne(1).any():
        raise ValueError('A reference group crosses the recorded outer folds.')
    whole = fit.group.str.endswith((':whole_study', ':unresolved_donors'))
    if fit.loc[whole, 'study'].nunique() != fit.loc[whole, 'group'].nunique():
        raise ValueError('Inconsistent study-level reference groups.')
    config = json.loads(model.read_text())
    with np.load(source['patients']['path']) as archived:
        mask_count = len(set(archived['samples']))
    weights = {m: w for m, w in choice['selected_blood_weights'].items() if w > 0}
    if not np.isclose(sum(weights.values()), 1) or choice['routing_field'] != 'domain':
        raise ValueError('Invalid published weights or clinical routing rule.')
    weight_source = paper / 'Fig4/read_attention/source_data/blood_ensemble_weights.tsv'
    recorded = pd.read_csv(weight_source, sep='\t')
    final = recorded[recorded.partition.eq('final')]
    calibration_mixtures, = final.calibration_mixtures.unique()
    blend_weights = {}
    for method in [CONSENSUS, *CANDIDATES]:
        if method not in displayed:
            continue
        if method == CONSENSUS:
            values = choice['blood_consensus_weights']
            members = {'encoder_decoder', 'BRM'}
        else:
            rows = final[final.method.eq(method)].set_index('component', verify_integrity=True)
            values = rows.weight.to_dict()
            members = set(CANDIDATES[method])
        if (set(values) != members or min(values.values()) < 0
                or not np.isclose(sum(values.values()), 1)):
            raise ValueError(f'Invalid final blend weights for {method}')
        blend_weights[method] = values
    groups = routes.groupby('atlas').assessable.agg(['sum', 'size'])
    data = dict(profiles=len(fit), coverage_masks=mask_count, studies=fit.study.nunique(), groups=fit.group.nunique(),
                study_blocks=fit.loc[whole, 'group'].nunique(), donor_groups=fit.loc[~whole, 'group'].nunique(),
                outer_groups=fit.loc[fit.role.eq('train'), 'group'].nunique(),
                auxiliary_groups=fit.loc[fit.role.eq('auxiliary_fine_reference'), 'group'].nunique(),
                blood_types=len(source['classes']), training_mixtures=config['training_mixtures'],
                validation_mixtures=config['inner_validation_mixtures'], regions=config['partition_panel_regions'],
                tian_types=len(json.loads(tian.read_text())['brain_tian']['cell_types']),
                zhou_types=len(json.loads(zhou.read_text())['states']), patients=routes['sample'].nunique(),
                coverage={k: [int(row['sum']), int(row['size'])] for k, row in groups.iterrows()},
                blood=choice['blood'], weights=weights, cns=choice['CNS'],
                cns_methods=cns_comparison(choice['CNS'], choice['CNS_development_mean_TV_pp']),
                displayed_blend_weights=blend_weights, blend_calibration_mixtures=int(calibration_mixtures))
    return data, [registry, model, tian, zhou, inputs, weight_source]


def blood_benchmark_predictions(paper, run, fit, test, weights):
    """Read one held-out prediction matrix with the component weights saved for its fit."""
    raw = result_path(run / 'predictions' / f'{fit}__{test}__read.npz')
    sources = [raw]
    estimates = {}
    with np.load(raw) as archive:
        truth, labels, mask = archive['y'], archive['classes'], archive['mask']
        for method in weights:
            if 'pred_'+method in archive:
                values = archive['pred_'+method].copy()
                if method == 'NNLS_incumbent':
                    values[((truth>1e-8) & ~archive['supported_NNLS_incumbent']).any(axis=1)] = np.nan
                estimates[method] = values
                continue
            vae = paper / 'Fig4/blood_strategies/adult_bulk_vae/run_20261201'
            upstream = method == 'upstream_methylvi'
            other = vae / (f'upstream_methylvi/{fit}/{test}.npz' if upstream else f'predictions/{fit}__{test}.npz')
            with np.load(other) as extra:
                if not (np.array_equal(extra['classes'],labels) and np.array_equal(extra['mask'],mask)
                        and np.allclose(extra['truth' if upstream else 'y'],truth,atol=1e-7)):
                    raise ValueError('The external component does not describe the same test mixtures.')
                estimates[method] = extra['fractions' if upstream else 'pred_'+method]
            sources.append(other)
    return truth, blend(estimates,weights), labels, sources


def workflow_examples(paper, run, design):
    """Use frozen predictions and published weights for the illustrated mixture and patients."""
    truth, predicted, labels, sources = blood_benchmark_predictions(paper, run, 'final', UNSEEN, design['weights'])
    clinical = paper / 'Fig4/read_attention/source_data/blood_clinical_consensus.tsv'
    palette_path = paper / 'Fig4/source_data/blood_model_update/cell_palette.tsv'
    sources.extend([clinical, palette_path])
    errors = 50*np.abs(predicted-truth).sum(axis=1)
    if not np.isfinite(errors).any():
        raise ValueError('No assessable unseen-donor mixtures.')
    median = np.nanmedian(errors)
    idx = int(np.nanargmin(np.abs(errors-median)))
    example = dict(index=idx, partition=UNSEEN, method=design['blood'], states=labels.tolist(),
                   known=truth[idx].tolist(), estimated=predicted[idx].tolist(),
                   error_pp=float(errors[idx]), median_assessable_error_pp=float(median))
    palette = pd.read_csv(palette_path,sep='\t').set_index('cell_type')
    dominant = np.argsort(-truth[idx],kind='stable')[:3]
    remaining = np.ones(len(labels),dtype=bool)
    remaining[dominant] = False
    groups = [(str(labels[j]),str(palette.loc[labels[j],'display_label']),MIXTURE_COLORS[i],
               float(truth[idx,j]),float(predicted[idx,j])) for i,j in enumerate(dominant)]
    groups.append(('other','Other types',MIXTURE_COLORS[-1],float(truth[idx,remaining].sum()),float(predicted[idx,remaining].sum())))
    example['groups'] = [dict(state=state,label=name,color=color,known=known,estimated=est)
                         for state,name,color,known,est in groups]
    clinical_values = pd.read_csv(clinical,sep='\t')
    if set(clinical_values.method) != {design['blood']} or set(palette.index) != set(labels):
        raise ValueError('Clinical fractions or cell types disagree with the selected method.')
    matrix = clinical_values.pivot(index='sample',columns='cell_type',values='selected_fraction')[palette.index]
    matrix = matrix.dropna(how='all').sort_index()
    if matrix.shape != (design['coverage']['Blood17'][0],design['blood_types']) or not np.allclose(matrix.sum(axis=1),1) or matrix.isna().any().any():
        raise ValueError('The clinical output matrix must contain complete assessable specimens.')
    return example, matrix, sources, (truth, predicted)


def diagram_inputs(paper, run, design, example):
    """Read the same mixture for the input counts, both component bars and the consensus."""
    import torch

    model = result_path(run / "models/final/encoder_decoder.pt")
    state = torch.load(model, map_location="cpu", weights_only=True)
    widths = [int(state[f"encoder.{i}.weight"].shape[0]) for i in (0, 4, 7)]
    types, parents = state["group"].shape
    assert state["encoder.0.weight"].shape[1] == 3 * design["regions"]
    assert types == design["blood_types"] and widths == [512, 256, 64]
    assert state["parent_head.weight"].shape == (parents, widths[-1])
    assert state["child_head.weight"].shape == (types, widths[-1])
    attention = paper / "Fig4/blood_strategies/region_attention_benchmark/protocol.json"
    heads = json.loads(attention.read_text())["heads"]
    folder = paper / "Fig4/blood_strategies/adult_bulk_vae/run_20261201/observations/final"
    archive = result_path(run / "predictions" / f"final__{UNSEEN}__read.npz")
    obs, panel = folder / f"{UNSEEN}.npz", folder / "panel.npz"
    ed_panel = result_path(run / "models/final/encoder_decoder_panel.npz")
    idx = example["index"]
    with np.load(archive) as fit, np.load(obs) as data, np.load(panel) as atlas, np.load(ed_panel) as selected:
        for key in ("mask", "profiles", "y"):
            np.testing.assert_array_equal(data[key][idx], fit[key][idx])
        assert list(atlas["classes"]) == example["states"]
        np.testing.assert_array_equal(atlas["ix"], selected["ix"])
        mask = data["calls"][idx] > 0
        measured = np.flatnonzero(mask)
        assert len(measured) == fit["regions_BRM"][idx]
        sample = {key:data[key][idx, measured[:10]].astype(int) for key in ("meth","calls","sites")}
        ref = atlas["A"][measured[:10],:].T
        predictions = {k:fit["pred_"+k][idx].astype(float) for k in design["weights"]}
        np.testing.assert_allclose(sum(design["weights"][k]*v for k,v in predictions.items()),
                                   example["estimated"],atol=1e-7)
        # The matrix shows observed positions in the first 20 regions of the fitted panel.
        regions = atlas["ix"][:20]
    coverage = Path(json.loads(result_path(run / "provenance/inputs.json").read_text())["patients"]["path"])
    with np.load(coverage) as patients:
        maps = patients["sites"][:,regions] > 0
    assert maps.shape == (design["coverage_masks"],20)
    top = [example["states"].index(g["state"]) for g in example["groups"][:-1]]
    example["components"] = {k:v.tolist() for k,v in predictions.items()}
    for key,pred in predictions.items():
        grouped = [*pred[top], pred[np.delete(np.arange(types),top)].sum()]
        for g, value in zip(example["groups"], grouped):
            g[key] = float(value)
    architecture = dict(encoder_units=widths, parent_groups=parents, types=types,
                        attention_heads=heads, measured_regions=len(measured))
    example["architecture"] = architecture
    example["counts"] = {k:v.tolist() for k,v in sample.items()}
    return dict(ref=ref, masks=maps, counts=sample, predictions=predictions, **architecture), [
        model, ed_panel, obs, panel, attention, folder/"verified.json",
        run.parent/"scripts/neural.py",run.parent/"scripts/core.py",
        run.parent/"scripts/region_transformer.py",run.parent/"adult_bulk_vae/model.py"]


def area(x,y,w,h):
    return [x/PAGE_WIDTH,1-(y+h)/PAGE_HEIGHT,w/PAGE_WIDTH,h/PAGE_HEIGHT]


def label(ax,x,y,value,size=9,*,align='left',weight='normal',color=INK,gid=None,**kwargs):
    t=ax.text(x,y,value,ha=align,va='center',fontsize=size,color=color,fontweight=weight,
              linespacing=1.04,**kwargs)
    if gid:
        t.set_gid(gid)
    return t


