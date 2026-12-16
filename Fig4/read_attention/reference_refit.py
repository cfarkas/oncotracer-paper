"""Resolve validated post-download estimates while retaining the original benchmark for comparison."""
import json
from pathlib import Path

FIG = Path(__file__).resolve().parents[1]
REFIT_ROOT = FIG / "blood_strategies/post_download_refit"
DECISION = REFIT_ROOT / "selection.json"


def decision():
    return json.loads(DECISION.read_text()) if DECISION.is_file() else None


def result_path(original):
    """Only documented replacements may override the base scientific files."""
    original = Path(original)
    record = decision()
    if record and record["adopted"]:
        key = original.relative_to(FIG).as_posix()
        if key in record["replacements"]:
            return Path(record["replacements"][key]["path"])
    return original


def calibration_dir(default):
    record = decision()
    return Path(record["calibration_directory"]) if record and record["adopted"] else default


def caption():
    record = decision()
    if not record:
        return ""
    score = record["scores"]["GSE35069_independent_study"]
    state = "The refit supplied the updated blood components." if record["adopted"] else "The earlier fit retained the published blood estimates."
    pooled = record["scores"]["outer_pooled"]
    if not record["gates"]["outer_pooled_f1"]:
        state += (f" Across the three held-out folds, macro F1 went from {pooled['original_f1']:.3f} "
                  f"to {pooled['refit_f1']:.3f}. The maximum permitted decline was 0.010.")
    if comparison := record.get("blend_comparison"):
        audit = json.loads(Path(comparison["path"]).read_text())
        count = sum(row["passes_both"] for row in audit["comparisons"] if row["method"] != audit["reference"])
        if count:
            state += f" {count} of the {audit['candidate_count']} alternative blends met all selection criteria after refitting."
        else:
            state += f" None of the {audit['candidate_count']} alternative blends met all selection criteria after refitting."
    return (f"After data were available for all six reference collections, the encoder and Bayesian blood components were refitted "
            f"with {record['profiles']} eligible reference profiles from {record['studies']} studies. "
            f"On the GSE35069 mixtures the refitted 50:50 consensus had mean fraction error {score['refit_error']:.2f} "
            f"percentage points and macro F1 {score['refit_f1']:.3f}. {state}")


def evidence():
    record = decision()
    if not record:
        return []
    run = Path(record["calibration_directory"]).parent
    files = [DECISION, run / "candidate_decision.json", run / "provenance/incremental_reference_preparation.json",
            run / "verified_collections.json", run / "models/final/bayesian_recipe.json",
            run / "models/final/bayesian_reference.npz"]
    if comparison := record.get("blend_comparison"):
        receipt = Path(comparison["path"])
        files.extend([receipt, Path(json.loads(receipt.read_text())["table"]["path"])])
    return files
