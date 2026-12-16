"""Resolve complete, explicitly accepted methylation figure inputs.

An absent decision selects preserved original data. Every accepted decision must
bind successful evidence and the actual benchmark/source files, not just labels.
"""
import hashlib
import json
from pathlib import Path


def identity(path):
    path=Path(path).resolve();h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8388608),b''):h.update(block)
    return dict(path=str(path),bytes=path.stat().st_size,sha256=h.hexdigest())


def same_identity(left,right):
    return all(left.get(k)==right.get(k) for k in ['path','bytes','sha256'])


def verify(item):
    observed=identity(item['path'])
    if not same_identity(observed,item):
        raise ValueError('Changed selected methylation evidence: '+item['path'])
    return Path(observed['path'])


def load(path):return json.loads(Path(path).read_text())


def verify_reference_results(root,api):
    """Bind every declared plotted table to the completed numerical validation."""
    root=Path(root).resolve()
    if Path(api['benchmark_root']).resolve()!=root:raise ValueError('Reference integration points to another version')
    receipt=root/api['completion']['receipt'];validated=load(receipt)
    if any(validated.get(k)!=v for k,v in api['completion']['required_fields'].items()):
        raise ValueError('Completed matched reference benchmark is required')
    items={str(Path(item['path']).resolve()):item for item in validated['result_files']}
    required={root/api['observed_input_coverage']}
    for domain in api['domains'].values():
        for key in ['heldout_predictions','performance_summary','paired_comparisons',
                    'paired_cohort_differences','observed_input_coverage']:
            required.add(root/domain[key])
    if not all(str(path.resolve()) in items for path in required):
        raise ValueError('Reference validation does not bind every declared result table')
    for path in required:verify(items[str(path.resolve())])
    return validated


def resolve_sources(paper=None, *, proposed_decision=None, prior_only=False):
    """Resolve live sources, or validate a proposed decision without publishing it."""
    paper=Path(paper).resolve() if paper is not None else Path(__file__).resolve().parents[2]
    f4=paper/'Fig4';supp=paper/'Supp3';f1=paper/'Fig1'
    paths=dict(library_inventory=f4/'source_data/library_inventory.tsv',
        broad_lineages=f4/'benchmark/source_data/nanomix_lineages.tsv',
        native_composition=f4/'source_data/figure_composition.tsv',
        menet_fractions=supp/'source_data/menet_minor_fractions.tsv',
        embedding=f4/'integration/source_data/joint_embedding.tsv',
        embedding_overlap=f4/'integration/source_data/joint_embedding_overlap.tsv',
        embedding_sensitivity=f4/'integration/source_data/joint_embedding_sensitivity.tsv',
        sample_context=f4/'integration/source_data/sample_context.tsv',
        depth=f4/'source_data/ont_depth.tsv',depth_provenance=f4/'provenance/ont_depth.json',
        fig1_methylation_status=f1/'source_data/methylation_status.tsv',
        fig1_class_scores=f1/'source_data/methylation_class_scores.tsv',
        fig1_methylome_calls=f1/'source_data/ont_methylome_calls.tsv')
    decision_path=f4/'cpg_calling/inputs/publication_selection.json'
    info=dict(selected=False,caller_label='original_native',samples_recalled=[],selection_files=[])
    if proposed_decision is None and not decision_path.exists():return paths,info
    decision=load(decision_path) if proposed_decision is None else proposed_decision
    if decision['status']!='accepted_standardized_methylation_calls':
        raise ValueError('Publication selection exists without an accepted completed decision')
    required=['overlay_manifest','overlay_validation','full_validation','whole_library_summary',
        'selection_policy','candidate_plan','assessment','classifier_identity',
        'reference_integration','reference_validation']
    evidence={name:verify(decision[name]) for name in required}
    records={name:load(path) for name,path in evidence.items()}
    plan=records['candidate_plan'];overlay=records['overlay_manifest']
    validation=records['full_validation'];summary=records['whole_library_summary']
    assessment=records['assessment'];audit=records['classifier_identity'];checked=records['overlay_validation']
    if plan['status']!='eligible_for_full_evaluation_not_promoted':raise ValueError('Unexpected candidate plan state')
    if validation['status']!='passed' or summary['status']!='complete' or summary['pending']:
        raise ValueError('Whole-library evidence is incomplete')
    if overlay['status']!='complete_candidate_not_promoted' or overlay.get('publication_promoted'):
        raise ValueError('Unexpected overlay state')
    if checked['status']!='passed' or not same_identity(checked['manifest'],decision['overlay_manifest']):
        raise ValueError('Overlay validation does not certify the selected manifest')
    if records['selection_policy']['status']!='frozen_before_public_control_results':raise ValueError('Caller policy is not frozen')
    samples=set(plan['samples'])
    if len(samples)!=8 or plan['caller_label']!='dorado_sup52_cpg_v2':raise ValueError('Unexpected planned caller/sample set')
    for found in [decision['samples_recalled'],overlay['samples_recalled'],validation['samples'],
                  summary['completed_samples'],assessment['samples_recalled'],audit['planned_candidates'],
                  audit['audited_candidates'],checked['samples_recalled']]:
        if set(found)!=samples or len(found)!=len(samples):raise ValueError('Selective or incomplete recalled sample set')
    gates=['frozen_pilot_median_gain_at_least_5_percent','frozen_control_default_error_within_1pp',
        'complete_whole_library_evidence','locked_classifier_assets_verified','positive_whole_library_patient_median_gain']
    if assessment['status']!='eligible_for_technical_update' or not all(assessment['gates'].get(k) is True for k in gates):
        raise ValueError('The recorded technical assessment does not support selection')
    if audit['status']!='passed' or not audit['all_planned_candidates_complete'] or audit['pending_candidates'] or audit['native_replay_libraries']!=19:
        raise ValueError('Classifier identity evidence is incomplete')
    if not audit['all_new_candidate_commands_verified'] or not audit['all_model_asset_identities_verified']:
        raise ValueError('Classifier model/command identity was not established')
    for key in ['candidate_plan','selection_policy','full_validation','whole_library_summary','classifier_identity']:
        if not same_identity(assessment['source_files'][key],decision[key]):
            raise ValueError('Technical assessment refers to other '+key+' evidence')
    verify(assessment['script'])
    if any(value.get('diagnostic_accuracy_validated') or value.get('cell_fraction_accuracy_validated')
           for value in [decision,assessment,validation,summary]):
        raise ValueError('Technical reprocessing does not establish biological accuracy')
    if not decision['selection_independent_of_classifier_scores'] or assessment['clinical_diagnoses_or_score_changes_used_for_selection']:
        raise ValueError('Score-dependent sample selection is not allowed')
    if any(value['caller_label']!=plan['caller_label'] for value in [decision,overlay,assessment]):
        raise ValueError('Caller label mismatch')
    root=(f4/'reference_refinement/caller_versions'/plan['caller_label']).resolve()
    if Path(decision['reference_benchmark_root']).resolve()!=root:
        raise ValueError('Selected refinement root mismatch')
    if evidence['reference_integration']!=root/'integration.json' or evidence['reference_validation']!=root/'validation.json':
        raise ValueError('Refinement evidence belongs to another version')
    api=records['reference_integration']
    if api['caller_scope']!=plan['caller_label']+'_recalled8_retained11':raise ValueError('Refinement calling scope mismatch')
    verify_reference_results(root,api)
    locked_inputs={item['path']:item for item in overlay['source_inputs']}
    for sample in plan['samples']:
        receipt_path=f4/'cpg_calling/full'/plan['caller_label']/sample/'completed.json'
        locked=locked_inputs.get(str(receipt_path.resolve()))
        if locked is None:raise ValueError('Overlay lacks a completed call receipt for '+sample)
        receipt=load(verify(locked))
        for output in receipt['outputs']:
            path=Path(output['path']);stat=path.stat()
            if stat.st_size!=output['bytes'] or ('mtime_ns' in output and stat.st_mtime_ns!=output['mtime_ns']):
                raise ValueError('A finalized calling output changed after validation: '+str(path))
    files=overlay['source_files']
    if not set(paths)<=set(files):raise ValueError('Missing required publication source roles: '+str(set(paths)-set(files)))
    selected={role:verify(item) for role,item in files.items()}
    if not all(path.is_relative_to(paper) for path in selected.values()):raise ValueError('Publication overlay must remain inside Paper')
    paths.update(selected)
    selection_files=([identity(decision_path)] if proposed_decision is None else [])+[decision[key] for key in required]
    info=dict(selected=True,caller_label=plan['caller_label'],samples_recalled=plan['samples'],
        decision=decision,overlay_manifest=str(evidence['overlay_manifest']),selection_files=selection_files,
        source_files=files,selection_scope='Technical CpG-calling update; native projection models unchanged')
    clinical=paper/'run_settings/ont_nov2026_pool/state/clinical_sources.json'
    if proposed_decision is None and not prior_only and clinical.is_file():
        addition=load(clinical)
        if not same_identity(addition['original_selection'],identity(decision_path)):
            raise ValueError('The pooled clinical application used a different original methylation selection')
        roles={key:verify(item) for key,item in addition['roles'].items()}
        if not all(path.is_relative_to(clinical.parent) for path in roles.values()):
            raise ValueError('Pooled clinical sources must belong to the November cohort')
        paths.update(roles)
        info=dict(info,clinical_additions=addition['samples'],clinical_application=identity(clinical),
                  selection_files=[*selection_files,identity(clinical)])
        # The clinical amendment changes one diagnostic label. Raw calls and
        # the original clinical application remain hash-checked above.
        amendment=paper/'metadata/LocalLocal2a9e7f04d339fba9_AML_confirmation.json'
        if amendment.exists():
            import csv
            for role,item in load(amendment)['publication'].items():
                path=verify(item)
                if item["original_sha256"]!=identity(paths[role])["sha256"]:
                    raise ValueError("Clinical amendment refers to a different input")
                with paths[role].open() as original, path.open() as updated:
                    before=list(csv.DictReader(original,delimiter="\t"))
                    after=list(csv.DictReader(updated,delimiter="\t"))
                for row in before:
                    if row["sample"]=="LocalLocal2a9e7f04d339fba9": row["clinical_diagnosis"]="Acute myeloid leukemia"
                if before!=after: raise ValueError("Unexpected change outside LocalLocal2a9e7f04d339fba9 diagnosis")
                info.setdefault("clinical_annotations",{})[role]=item
            info['selection_files'].append(identity(amendment))
    return paths,info


def resolve_reference_benchmark(paper=None, require_complete=True):
    """Use the same measured callset for the principal figure and its benchmark."""
    paper=Path(paper).resolve() if paper is not None else Path(__file__).resolve().parents[2]
    _,callset=resolve_sources(paper)
    root=paper/'Fig4/reference_refinement'
    if callset['selected']:root=Path(callset['decision']['reference_benchmark_root']).resolve()
    api_path=root/'integration.json';api=load(api_path)
    if Path(api['benchmark_root']).resolve()!=root:raise ValueError('Reference integration points to another benchmark')
    if require_complete:verify_reference_results(root,api)
    return root,dict(selected=callset['selected'],caller_label=callset['caller_label'],
        caller_scope=api['caller_scope'],api=api,integration=identity(api_path),
        selection_files=callset['selection_files'])
