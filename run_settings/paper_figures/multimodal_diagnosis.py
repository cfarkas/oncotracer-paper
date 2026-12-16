"""Compare diagnostic predictions on the same donors across low-pass sequencing assays."""
from hashlib import sha256
from itertools import combinations, product
import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression

from single_layer_diagnosis import PAPER, eb50, illumina_copy, native_copy, read, registry

OUT = PAPER / "analyses/multimodal_diagnosis"
COMMON = ("CNV", "Variants")
# The cross-platform comparison uses the archived 4,096-molecule CpG summaries.
CONTEXT = {"5mC": "CpG", "5hmC": "CpG"}
ALL_ONT = (*COMMON, *CONTEXT, "Cell fractions")
TECH = ("Depth", "Specimen")
SOURCE = "CNV + variants"
FULL = "All ONT layers"


def load_data():
    _, registry_blood = registry()
    clinical = read("Fig5/source_data/clinical.tsv").set_index("sample", verify_integrity=True)
    clinical = clinical.loc[registry_blood["sample"]].copy()
    clinical["truth"] = registry_blood.set_index("sample").group
    if not clinical.donor.is_unique or clinical.truth.isna().any():
        raise ValueError("A biological donor or diagnosis is ambiguous")
    pairs = read("analyses/paired_platform_layers.tsv").set_index("sample", verify_integrity=True)
    for arm in ("illumina_library", "nanopore_library"):
        if not pairs[arm].is_unique:
            raise ValueError("Repeated library in the paired cohort")
    pair_clinical = clinical.loc[pairs.index]
    if (set(pair_clinical.truth) != {"ALL", "Control"}
            or not pairs.nanopore_library.equals("ONT:" + pairs.index.to_series())
            or not np.allclose(pair_clinical.mean_depth_x, pairs.nanopore_depth_x)
            or not (pairs.clinical_diagnosis == pair_clinical.diagnosis).all()):
        raise ValueError("Paired identity, endpoint or platform depth differs from the registry")

    spectrum = read("analyses/single_layer_diagnosis/direct_substitution_counts.tsv")
    spectrum = spectrum[spectrum.policy.eq("low_depth")].set_index("library_id", verify_integrity=True)
    bases = ["C>A", "C>G", "C>T", "T>A", "T>C", "T>G"]
    if not spectrum[bases].sum(axis=1).eq(spectrum.observed_snvs).all():
        raise ValueError("Variant spectrum differs from its directly observed allele count")
    spectrum = spectrum.loc[spectrum.meets_20_snvs.eq(1)]
    spectrum = spectrum[bases].div(spectrum.observed_snvs, axis=0)

    def align(features, libraries):
        matrix = features.loc[libraries].copy()
        matrix.index = libraries.index
        return matrix

    ont_libraries = "ONT:" + clinical.index.to_series()
    ont = {"CNV": align(native_copy(), ont_libraries), "Variants": align(spectrum, ont_libraries),
           "Cell fractions": align(eb50(), ont_libraries)}
    ill = {"CNV": align(illumina_copy(), pairs.illumina_library), "Variants": align(spectrum, pairs.illumina_library)}
    if list(ont["CNV"].columns) != list(range(1, 23)) or list(ill["CNV"].columns) != list(ont["CNV"].columns):
        raise ValueError("Copy-number summaries must cover the same 22 autosomes")
    rates = read("Fig5/source_data/rates.tsv")
    for mark, context in CONTEXT.items():
        subset = rates[rates.design.eq("balanced") & rates.mark.eq(mark) & rates.context.eq(context)]
        ont[mark] = subset.set_index("sample", verify_integrity=True).loc[clinical.index, ["fraction_pct"]]
    if not clinical.balanced_raw_molecules.eq(4096).all():
        raise ValueError("Modification rates must use equal molecule budgets")
    marrow = clinical.specimen.eq("Bone marrow").astype(float).to_frame("marrow")
    ont.update(Depth=np.log2(clinical[["mean_depth_x"]]), Specimen=marrow)
    ill.update(Depth=np.log2(pairs[["illumina_depth_x"]]), Specimen=marrow.loc[pairs.index])
    for platform in (ont, ill):
        if any(b.notna().sum(axis=1).eq(0).any() for b in platform.values()):
            raise ValueError("A required measurement is missing for an entire donor")
    return clinical, pairs, {"ONT": ont, "Illumina": ill}


def models(platform):
    variants = {name: (name,) for name in COMMON}
    variants[SOURCE] = COMMON
    if platform == "ONT":
        variants.update({name: (name,) for name in (*CONTEXT, "Cell fractions")})
        variants.update({"Genomics + 5mC/5hmC": (*COMMON, "5mC", "5hmC"),
                         FULL: ALL_ONT})
        for block in ALL_ONT:
            variants["Omit " + block] = tuple(b for b in ALL_ONT if b != block)
    variants.update({"Depth only": ("Depth",), "Depth + specimen": TECH,
                     "All layers + depth/specimen": (*(ALL_ONT if platform == "ONT" else COMMON), *TECH)})
    return variants


def design(blocks, train, test, limit_to_training_range):
    # Fit feature selection and scaling on training donors only. Equalize total scale
    # across blocks, so 22 chromosome measurements do not outweigh a single mark by construction.
    parts = {}
    for name, values in blocks.items():
        a, b = values[train], values[test]
        observed = np.isfinite(a).all(axis=0)
        a, b = a[:, observed], b[:, observed]
        if limit_to_training_range:
            b = np.clip(b, a.min(axis=0), a.max(axis=0))
        sd, mean = a.std(axis=0), a.mean(axis=0)
        keep = sd > 1e-10
        scale = sd[keep] * np.sqrt(keep.sum())
        a, b = (a[:, keep] - mean[keep]) / scale, (b[:, keep] - mean[keep]) / scale
        # An unmeasured test chromosome contributes the training mean to its score;
        # this is a prediction convention, not a biological diploid or wild-type call.
        parts[name] = a, np.where(np.isfinite(b), b, 0.0)
    return parts


def predict_one(parts, names, y_train, classes):
    a = np.column_stack([parts[name][0] for name in names])
    b = np.column_stack([parts[name][1] for name in names])
    if a.shape[1] == 0:
        return np.full((len(b), len(classes)), 1 / len(classes))
    fit = LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=1000,
                             tol=1e-9).fit(a, y_train)
    if not np.array_equal(classes, fit.classes_):
        raise ValueError("A class is missing from a training fold")
    return fit.predict_proba(b)


def folds_for(truth):
    # Leave one donor from each diagnosis out together. The training class counts
    # are identical in each fold, including when one class has only two donors.
    return product(*(np.flatnonzero(truth == label) for label in np.unique(truth)))


def evaluate(sample_ids, labels, blocks, definitions, folds=None, limit_to_training_range=False):
    y = np.asarray(labels)
    classes = np.unique(y)
    numbers = {name: frame.loc[sample_ids].to_numpy(dtype=float) for name, frame in blocks.items()}
    records = []
    for fold, held in enumerate(folds_for(y) if folds is None else folds):
        test = np.array(held, dtype=int)
        train = np.setdiff1d(np.arange(len(y)), test)
        parts = design(numbers, train, test, limit_to_training_range)
        for name, names in definitions.items():
            probs = predict_one(parts, names, y[train], classes)
            for i, p in zip(test, probs):
                actual = classes == y[i]
                true_prob = p[actual].item()
                highest = np.isclose(p, p.max(), atol=1e-12, rtol=0)
                records.append(dict(fold=fold + 1, donor=sample_ids[i], truth=y[i], model=name,
                                    training_donors=len(train), p_true=true_prob, loss_bits=-np.log2(true_prob),
                                    brier=0.5 * np.square(p - actual).sum(),
                                    correct=float(highest[actual].item() / highest.sum()),
                                    **{"p_" + lab: val for lab, val in zip(classes, p)}))
    return pd.DataFrame(records)


def summarize(predictions):
    # Folds overlap. Average repeated losses within each donor before weighting diagnoses equally.
    donors = predictions.groupby(["model", "truth", "donor"])[["loss_bits", "correct", "brier"]].mean()
    scores = donors.groupby(["model", "truth"]).mean().groupby("model").mean()
    scores = scores.rename(columns={"loss_bits": "balanced_loss_bits", "correct": "balanced_accuracy"})
    scores["gain_over_uniform_bits"] = np.log2(predictions.truth.nunique()) - scores.balanced_loss_bits
    scores["donors"] = predictions.donor.nunique()
    scores["folds"] = predictions.fold.nunique()
    return scores.reset_index()


def independent_check(clinical, sources):
    # Select one test donor per represented diagnosis/specimen stratum by identifier hash.
    # This internal check keeps fitted models fixed for all three independent test donors.
    def rank(donor):
        return sha256(("figure5-platform-holdout-v1|" + donor).encode()).digest()
    held = [min(g.index, key=rank) for _, g in clinical.groupby(["truth", "specimen"])]
    folds = [list(clinical.index.get_indexer(held))]
    checks = []
    for platform, name, names in (("ONT", FULL, ALL_ONT), ("Illumina", SOURCE, COMMON)):
        p = evaluate(clinical.index, clinical.truth, sources[platform], {name: names}, folds)
        checks.append(p.assign(platform=platform, cohort="Independent internal split"))
    predictions = pd.concat(checks, ignore_index=True)
    p = predictions.pivot(index="donor", columns="platform", values="loss_bits")
    delta = p.Illumina - p.ONT
    ties = np.isclose(delta, 0.0, atol=1e-12, rtol=0)
    wins, distinct = int((delta[~ties] > 0).sum()), int((~ties).sum())
    test = binomtest(wins, distinct, .5) if distinct else None
    interval = list(test.proportion_ci(confidence_level=.95)) if test else [None, None]
    out = dict(held_out=sorted(held), training_donors=sorted(set(clinical.index) - set(held)),
               ont_wins=wins, illumina_wins=distinct - wins, ties=int(ties.sum()),
               paired_sign_p=float(test.pvalue) if test else None, exact_95pct_ont_win_fraction=interval,
               log_gain_bits_by_donor=delta.to_dict())
    return predictions, out


def conditional_signal(clinical, sources):
    # In these data all marrow specimens are ALL. Under the no-diagnostic-signal
    # null within compartment, only the two control labels among four blood donors can move.
    pb = np.flatnonzero(clinical.specimen.eq("Peripheral blood"))
    observations = {}
    for plat, name, names in (("ONT", FULL, ALL_ONT), ("Illumina", SOURCE, COMMON)):
        values = []
        observed = None
        for controls in combinations(pb, int(clinical.truth.eq("Control").sum())):
            y = np.full(len(clinical), "ALL", dtype=object)
            y[list(controls)] = "Control"
            scored = summarize(evaluate(clinical.index, y, sources[plat], {name: names}))
            values.append(float(scored.gain_over_uniform_bits.iloc[0]))
            if np.array_equal(y, clinical.truth):
                observed = values[-1]
        if observed is None:
            raise ValueError("The original labels must occur in the randomization")
        observations[plat] = dict(assignments=len(values), observed_gain_bits=observed,
                                  p_one_sided=sum(v >= observed - 1e-12 for v in values) / len(values))
    return observations


def write_table(frame, name):
    temp = OUT / (name + ".tmp")
    frame.to_csv(temp, sep="\t", index=False, float_format="%.10g", na_rep="NA")
    temp.replace(OUT / name)


def main():
    clinical, pairs, sources = load_data()
    paired = clinical.loc[pairs.index]
    blood_only = paired[paired.specimen.eq("Peripheral blood")]
    if paired.groupby(["specimen", "truth"]).size().to_dict() != {
            ("Bone marrow", "ALL"): 3, ("Peripheral blood", "ALL"): 2, ("Peripheral blood", "Control"): 2}:
        raise ValueError("Review the paired diagnosis and tissue strata")
    all_scores, all_predictions = [], []
    for cohort, patients, platforms in (("Paired", paired, sources), ("Paired peripheral blood", blood_only, sources),
                                       ("ONT blood and marrow", clinical, ("ONT",))):
        for platform in platforms:
            p = evaluate(patients.index, patients.truth, sources[platform], models(platform))
            all_predictions.append(p.assign(cohort=cohort, platform=platform))
            all_scores.append(summarize(p).assign(cohort=cohort, platform=platform))
    # Extrapolation can be severe with four cases and one control in training.
    # This secondary check bounds each test measurement to the training range.
    for platform, name, names in (("ONT", FULL, ALL_ONT), ("Illumina", SOURCE, COMMON)):
        p = evaluate(paired.index, paired.truth, sources[platform], {name: names}, limit_to_training_range=True)
        sensitivity = "Paired, training-range sensitivity"
        all_predictions.append(p.assign(cohort=sensitivity, platform=platform))
        all_scores.append(summarize(p).assign(cohort=sensitivity, platform=platform))
    independent, test = independent_check(paired, sources)
    all_predictions.append(independent)
    # The previously defined November intake is an independent internal time split.
    # Its four labeled blood donors include no AML, so it cannot estimate three-class accuracy.
    intake = json.loads((PAPER / "run_settings/ont_nov2026_pool/state/paper_complete.json").read_text())["samples"]
    time_test = np.flatnonzero(clinical.index.isin(intake))
    temporal = evaluate(clinical.index, clinical.truth, sources["ONT"], {SOURCE: COMMON, FULL: ALL_ONT},
                        folds=[time_test])
    all_predictions.append(temporal.assign(platform="ONT", cohort="November intake"))
    temporal_loss = temporal.pivot(index="donor", columns="model", values="loss_bits")
    temporal_gain = temporal_loss[SOURCE] - temporal_loss[FULL]
    informative = ~np.isclose(temporal_gain, 0, atol=1e-12, rtol=0)
    wins = int((temporal_gain[informative] > 0).sum())
    n = int(informative.sum())
    time_check = dict(training_donors=len(clinical) - len(time_test), held_out_groups=clinical.iloc[time_test].truth.value_counts().to_dict(),
                      gain_full_vs_genomics_bits_by_donor=temporal_gain.to_dict(), full_wins=wins,
                      ties=len(temporal_gain)-n, paired_sign_p=float(binomtest(wins, n).pvalue) if n else None)
    scores = pd.concat(all_scores, ignore_index=True)
    predictions = pd.concat(all_predictions, ignore_index=True)
    depth = {}
    for platform, col in (("ONT", "nanopore_depth_x"), ("Illumina", "illumina_depth_x")):
        cases = pairs.loc[paired.truth.eq("ALL"), col].to_numpy()
        controls = pairs.loc[paired.truth.eq("Control"), col].to_numpy()
        depth[platform] = dict(median=float(np.median(pairs[col])), case_range=[float(cases.min()),float(cases.max())],
                               control_range=[float(controls.min()),float(controls.max())],
                               higher_depth_case_control_pairs=int((cases[:, None] > controls).sum()), all_pairs=len(cases)*len(controls))
    info = dict(paired_contrast="ALL versus control; full ONT minus Illumina CNV and directly called variants",
                equal_class_weight=True, fixed_logistic_C=1.0,
                feature_blocks={"CNV": "22 autosomal chromosome-level log2 ratios, estimated within platform",
                                "Variants": "Six strand-collapsed directly called substitution proportions, >=20 PASS SNVs, GQ >=20, DP >=3, ALT reads >=2. Somatic origin unknown.",
                                "Cell fractions": "17 frozen EB50 reference fractions derived from CpG methylation",
                                "Modification contexts": CONTEXT},
                depth=depth, independent_split=test, november_ont_check=time_check,
                conditional_no_signal_by_platform=conditional_signal(paired, sources))
    OUT.mkdir(exist_ok=True, parents=True)
    write_table(scores, "scores.tsv")
    write_table(predictions, "predictions.tsv")
    (OUT / "inference.json").write_text(json.dumps(info, indent=2) + "\n")
    paired_scores = scores[scores.cohort.eq("Paired")]
    print(paired_scores[["platform", "model", "balanced_loss_bits", "gain_over_uniform_bits"]].to_string(index=False))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
