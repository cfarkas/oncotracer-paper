"""Diagnostic information in cellular specimens outside the seven matched training donors."""
from hashlib import file_digest, sha256
from itertools import combinations
import inspect
import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from multimodal_diagnosis import COMMON, ALL_ONT, FULL, OUT, PAPER, SOURCE, evaluate, load_data, read, summarize, write_table
from single_layer_diagnosis import direct_sequence_spectra, illumina_copy, registry

BASES = ["C>A", "C>G", "C>T", "T>A", "T>C", "T>G"]
ARCHIVE = {"Large B-cell lymphoma": "Large B-cell lymphoma", "Hodgkin lymphoma": "Hodgkin lymphoma"}
# Registry reconciliation used the matching valid patient identifier and both names.
# Only coded specimen links enter the paper. The AML draws have different collection dates.
REPEAT_AML = {"ONT:LocalStudya51dbaaebcef1685": "LocalStudy0d60789243b80253", "Illumina_fresh:LocalStudy8568ff4197173d34": "LocalStudy0d60789243b80253"}


def checksum(path):
    with open(path, "rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def extra_counts(libraries):
    """Reuse directly observed genotypes, verifying the source bytes and counting policy."""
    path = OUT / "additional_direct_counts.tsv"
    receipt = OUT / "additional_direct_counts.json"
    keys = {key: checksum(f) for key, f in libraries.germline_vcf.items()}
    identity = {"vcf_sha256": keys, "counting_code_sha256": sha256(inspect.getsource(direct_sequence_spectra).encode()).hexdigest()}
    if path.is_file() and receipt.is_file():
        old = json.loads(receipt.read_text())
        if old.get("inputs") == identity and old.get("counts_sha256") == checksum(path):
            return pd.read_csv(path, sep="\t")
    _, counts = direct_sequence_spectra(libraries)
    write_table(counts, path.name)
    tmp = receipt.with_suffix(".tmp")
    tmp.write_text(json.dumps({"inputs": identity, "counts_sha256": checksum(path)}, indent=2) + "\n")
    tmp.replace(receipt)
    return counts


def source_registry():
    inv, ont = registry()
    fresh = inv[inv.collection.eq("Illumina_fresh") & inv.specimen_type.eq("Fresh blood") & inv.group.ne("")].copy()
    # Cellular material is required on both platforms. Plasma and cfDNA never enter feature extraction.
    if fresh.specimen_type.str.contains("cfDNA|cell.free|plasma", case=False, regex=True).any():
        raise ValueError("Cell-free material in the cellular cohort")
    pairs = read("analyses/paired_platform_layers.tsv").set_index("sample", verify_integrity=True)
    archive = inv[inv.collection.eq("FFPE") & inv.pathology_family.isin(ARCHIVE)].copy()
    additional = pd.concat([fresh[~fresh.index.isin(pairs.illumina_library)], archive])
    return fresh, ont, pairs, archive, additional


def cohort_rows(fresh, ont, pairs):
    rows = pd.concat([fresh, ont]).copy()
    rows["platform"] = rows.collection.map({"Illumina_fresh": "Illumina", "ONT": "ONT"})
    # LocalLocal2a9e7f04d339fba9 is recorded by its unique library code. No cross-platform ID has been assigned.
    assert rows.loc["ONT:LocalLocal2a9e7f04d339fba9","sample"]=="LocalLocal2a9e7f04d339fba9" and rows.at["ONT:LocalLocal2a9e7f04d339fba9","group"]=="AML"
    rows.loc["ONT:LocalLocal2a9e7f04d339fba9","specimen_id"]="LocalLocal2a9e7f04d339fba9"
    rows["donor"] = rows.specimen_id
    for library, key in REPEAT_AML.items():
        if rows.at[library, "group"] != "AML":
            raise ValueError("The registry link no longer matches the recorded diagnosis")
        rows.loc[library, "donor"] = key
    clinical = read("Fig5/source_data/clinical.tsv").set_index("sample", verify_integrity=True)
    rows["specimen"] = rows.specimen_compartment.replace({"Peripheral blood / bone marrow": "Bone marrow"})
    rows.loc[ont.index, "specimen"] = clinical.loc[ont["sample"], "specimen"].to_numpy()
    rows["relationship"] = "Platform-exclusive donor"
    rows.loc[list(REPEAT_AML), "relationship"] = "Same donor, different draws"
    rows.loc[[*pairs.illumina_library, *pairs.nanopore_library], "relationship"] = "Matched specimen"
    rows["truth"] = np.where(rows.group.eq("Control"), "Control", "Leukemia")
    if rows.duplicated(["platform", "donor"]).any() or not rows.groupby("donor").group.nunique().eq(1).all():
        raise ValueError("Duplicate or discordant biological units")
    counts = rows.groupby("relationship").donor.nunique().to_dict()
    if counts != {"Matched specimen": 7, "Same donor, different draws": 1, "Platform-exclusive donor": 10}:
        raise ValueError("Review the updated donor linkage before evaluating the cohort")
    for _, group in rows.groupby("platform"):
        if set(group.loc[group.relationship.eq("Matched specimen"), "donor"]) != set(pairs.index):
            raise ValueError("The two training sets must contain exactly the same donors")
    return rows[["platform", "donor", "specimen_id", "group", "truth", "specimen", "relationship", "mean_depth_x"]]


def align(frame, ids):
    selected = frame.loc[ids].copy()
    selected.index = ids.index
    return selected


def features(cohort, added):
    _, _, original = load_data()
    counts = pd.concat([read("analyses/single_layer_diagnosis/direct_substitution_counts.tsv"), added])
    counts = counts[counts.policy.eq("low_depth")].set_index("library_id", verify_integrity=True)
    if not counts[BASES].sum(axis=1).eq(counts.observed_snvs).all():
        raise ValueError("Substitution totals disagree with the source genotypes")
    counts = counts.loc[counts.meets_20_snvs.eq(1)]
    spectrum = counts[BASES].div(counts.observed_snvs, axis=0)
    platforms = {}
    for platform, rows in cohort.groupby("platform"):
        ids = pd.Series(rows.index, index=rows.donor)
        if platform == "Illumina":
            x = {"CNV": align(illumina_copy(), ids), "Variants": align(spectrum, ids)}
        else:
            samples = pd.Series(rows.specimen_id.to_numpy(), index=rows.donor)
            x = {name: align(original["ONT"][name], samples) for name in ALL_ONT}
        if any(block.notna().sum(axis=1).eq(0).any() for block in x.values()):
            raise ValueError("An entire required block is unmeasured")
        x["Depth"] = pd.DataFrame({"depth": np.log2(rows.set_index("donor").mean_depth_x)})
        platforms[platform] = x
    return platforms, spectrum


def benchmark(cohort, platforms):
    fixed_predictions, internal_scores = [], []
    for platform, samples in cohort.groupby("platform"):
        patients = samples.set_index("donor", verify_integrity=True)
        definitions = {"Copy number": ("CNV",), "Variants": ("Variants",), SOURCE: COMMON, "Depth alone": ("Depth",)}
        if platform == "ONT":
            definitions.update({"Genomics + CpG marks": (*COMMON, "5mC", "5hmC"),
                                FULL: ALL_ONT})
        test = np.flatnonzero(patients.relationship.ne("Matched specimen"))
        for limit in (False, True):
            pred = evaluate(patients.index, patients.truth, platforms[platform], definitions,
                            folds=[test], limit_to_training_range=limit)
            pred = pred.join(patients[["group", "specimen", "relationship", "specimen_id", "mean_depth_x"]], on="donor", validate="many_to_one")
            fixed_predictions.append(pred.assign(platform=platform, sensitivity="Training range" if limit else "Original"))
        internal = evaluate(patients.index, patients.truth, platforms[platform], definitions)
        internal_scores.append(summarize(internal).assign(platform=platform, cohort="All eligible cellular donors", unit="donor"))
    return pd.concat(fixed_predictions, ignore_index=True), pd.concat(internal_scores, ignore_index=True)


def score_test(predictions):
    # The binary target prior is fixed at 1/2. A platform with controls only can
    # be scored for control predictions but cannot yield two-class information.
    rows = []
    for (platform, model, sensitivity), group in predictions.groupby(["platform", "model", "sensitivity"], sort=False):
        exclusive = group.relationship.eq("Platform-exclusive donor")
        common_blood = group.specimen.eq("Peripheral blood") & group.group.isin(["AML", "Control"])
        sets = {"All additional specimens": group, "Platform-exclusive donors": group[exclusive],
                "Common peripheral-blood groups": group[common_blood]}
        for subset, test in sets.items():
            by_class = test.groupby("truth")[["loss_bits", "correct", "brier"]].mean()
            cases = test.truth.eq("Leukemia")
            loss = by_class.loss_bits.mean() if len(by_class) == 2 else np.nan
            rows.append(dict(platform=platform, model=model, sensitivity=sensitivity, subset=subset,
                             cases=int(cases.sum()), controls=int((~cases).sum()), gain_bits=1-loss,
                             balanced_accuracy=by_class.correct.mean() if len(by_class) == 2 else np.nan,
                             balanced_brier=by_class.brier.mean() if len(by_class) == 2 else np.nan,
                             case_gain_bits=1-test.loc[cases, "loss_bits"].mean(),
                             control_gain_bits=1-test.loc[~cases, "loss_bits"].mean()))
    return pd.DataFrame(rows)


def exact_platform_comparison(predictions):
    # Training is fixed. Reassign control scores only among unrelated controls.
    # The repeated AML donor supplies one paired difference, and the two draws stay linked.
    p = predictions[((predictions.platform == "ONT") & (predictions.model == FULL))
                    | ((predictions.platform == "Illumina") & (predictions.model == SOURCE))]
    results = []
    for sensitivity, test in p.groupby("sensitivity"):
        control = test[test.truth.eq("Control")].sort_values("donor")
        aml = test[test.relationship.eq("Same donor, different draws")].set_index("platform", verify_integrity=True)
        if (not control.donor.is_unique or not control.relationship.eq("Platform-exclusive donor").all()
                or not control.specimen.eq("Peripheral blood").all() or aml.donor.nunique() != 1
                or not aml.specimen.eq("Peripheral blood").all() or not aml.group.eq("AML").all()):
            raise ValueError("The control exchangeability groups or the paired AML donor changed")
        losses = control.loss_bits.to_numpy()
        is_illumina = control.platform.eq("Illumina").to_numpy()
        control_delta = losses[is_illumina].mean() - losses[~is_illumina].mean()
        aml_delta = aml.at["Illumina", "loss_bits"] - aml.at["ONT", "loss_bits"]
        controls_null = []
        for chosen in combinations(range(len(losses)), int(is_illumina.sum())):
            take = np.zeros(len(losses), dtype=bool)
            take[list(chosen)] = True
            controls_null.append(losses[take].mean() - losses[~take].mean())
        all_null = [(delta + sign*aml_delta)/2 for delta in controls_null for sign in (-1, 1)]
        for name, observed, null in (("Unpaired controls", control_delta, controls_null),
                                     ("Common peripheral-blood groups", (control_delta + aml_delta)/2, all_null)):
            if not np.isclose(null, observed, atol=1e-11, rtol=0).any():
                raise ValueError("Observed assignment missing in the exact test")
            tail = np.count_nonzero(np.abs(null) >= abs(observed) - 1e-12)
            results.append(dict(contrast=name, sensitivity=sensitivity, ont_minus_illumina_gain_bits=observed,
                                assignments=len(null), extreme=int(tail), p_two_sided=tail/len(null),
                                test="Exact assignment of fixed test scores"))
    return pd.DataFrame(results)


def archive_scores(archive, spectrum):
    ids = pd.Series(archive.index, index=archive["sample"])
    labels = archive.set_index("sample").pathology_family.map(ARCHIVE)
    matrices = {"CNV": align(illumina_copy(), ids), "Variants": align(spectrum, ids)}
    if any(x.notna().sum(axis=1).eq(0).any() for x in matrices.values()):
        raise ValueError("Review unmeasured archive features before including these blocks")
    p = evaluate(ids.index, labels, matrices, {SOURCE: COMMON, "Variants": ("Variants",), "Copy number": ("CNV",)})
    return summarize(p).assign(platform="Illumina", cohort="Archival lymphoma subtypes", unit="tissue block").rename(columns={"donors": "units"})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fresh, ont, pairs, archive, additional = source_registry()
    counts = extra_counts(additional)
    cohort = cohort_rows(fresh, ont, pairs)
    platforms, spectrum = features(cohort, counts)
    test, internal = benchmark(cohort, platforms)
    scores, tests = score_test(test), exact_platform_comparison(test)
    internal = pd.concat([internal.rename(columns={"donors": "units"}), archive_scores(archive, spectrum)], ignore_index=True)
    # Independently recover the partially paired contrast from the two published assay scores.
    for _, row in tests.iterrows():
        use = scores[scores.sensitivity.eq(row.sensitivity) & scores.subset.eq("Common peripheral-blood groups")]
        key = "control_gain_bits" if row.contrast == "Unpaired controls" else "gain_bits"
        effect = use.loc[use.platform.eq("ONT") & use.model.eq(FULL),key].item() - use.loc[use.platform.eq("Illumina") & use.model.eq(SOURCE),key].item()
        if not np.isclose(row.ont_minus_illumina_gain_bits, effect):
            raise ValueError("Platform contrast differs from held-out predictions")
    extra = test[test.platform.eq("ONT") & test.sensitivity.eq("Original") & test.model.isin([FULL,SOURCE])]
    loss = extra.pivot(index="donor",columns="model",values="loss_bits")
    gain = loss[SOURCE] - loss[FULL]
    nontie = ~np.isclose(gain, 0, atol=1e-12, rtol=0)
    n,wins = int(nontie.sum()), int((gain[nontie] > 0).sum())
    evidence = dict(acute_leukemia_endpoint="Acute lymphoblastic or myeloid leukemia versus a non-oncological control",
                    training="The same five ALL and two control donors on each platform, no AML in training",
                    unique_donors=int(cohort.donor.nunique()), assay_measurements=len(cohort),
                    cellular_material="Peripheral blood and marrow. Cell-free DNA excluded before feature extraction.",
                    same_donor_distinct_draws=list(REPEAT_AML),
                    additional_donors=int(test.donor.nunique()),
                    within_ont=dict(wins=wins, ties=int((~nontie).sum()), donors=len(loss),
                                    exact_sign_p=binomtest(wins,n).pvalue if n else None))
    write_table(cohort.rename_axis("library_id").reset_index(),"cellular_cohort.tsv")
    write_table(test.drop(columns=["fold"]),"additional_predictions.tsv")
    write_table(scores,"additional_scores.tsv")
    write_table(tests,"platform_tests.tsv")
    write_table(internal,"assay_validation.tsv")
    (OUT/"additional_design.json").write_text(json.dumps(evidence,indent=2)+"\n")
    print(scores[scores.sensitivity.eq("Original") & ((scores.platform.eq("ONT") & scores.model.eq(FULL))
                  | (scores.platform.eq("Illumina") & scores.model.eq(SOURCE)))].to_string(index=False))
    print(tests.to_string(index=False))
    print(json.dumps(evidence,indent=2))


if __name__ == "__main__":
    main()
