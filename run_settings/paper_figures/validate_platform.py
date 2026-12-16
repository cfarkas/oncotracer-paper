"""Verify donor separation, class-specific support, exact tests and the internal assay comparison."""

import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parents[2]
from supplementary_tables import assay_evidence
DATA = PAPER / "analyses/multimodal_diagnosis"


def read(stem):
    return pd.read_csv(DATA / (stem + ".tsv"), sep="\t")


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_local_link():
    # The publication uses only study codes. A controlled registry, when present,
    # can independently verify the link without writing any personal identifiers.
    path = PAPER / "metadata/patient_metadata.csv"
    if not path.is_file():
        return
    keys = {"LocalStudy0d60789243b80253", "LocalStudya51dbaaebcef1685"}
    with path.open(encoding="utf-8-sig") as stream:
        rows = {
            r["canonical_specimen_id"]: r
            for r in csv.DictReader(stream)
            if r["canonical_specimen_id"] in keys
        }
    if set(rows) != keys:
        raise ValueError("AML follow-up specimen link is missing in the controlled registry")
    a, b = rows["LocalStudy0d60789243b80253"], rows["LocalStudya51dbaaebcef1685"]

    def norm(x):
        return re.sub("[^a-z0-9]", "", unicodedata.normalize("NFKD", x.lower()))

    identifier = norm(a["RUT"])
    if re.fullmatch(r"[0-9]{7,8}[0-9k]", identifier) is None:
        raise ValueError("AML donor identity needs registry review")
    expected = "0123456789k"[(-sum(int(d) * (2 + i % 6) for i, d in enumerate(identifier[-2::-1]))) % 11]
    fields = ("RUT", "nombre_paciente__col08", "nombre_paciente__col09")
    if (
        identifier[-1] != expected
        or any(not norm(a[k]) or norm(a[k]) != norm(b[k]) for k in fields)
        or not all(r["fecha_obtencion_sangre_perisférica"] for r in (a, b))
        or a["fecha_obtencion_sangre_perisférica"] == b["fecha_obtencion_sangre_perisférica"]
    ):
        raise ValueError("The repeated AML donor and its separate collections need review")


def main():
    verify_local_link()
    cohort, pred, scores, tests = map(
        read, ("cellular_cohort", "additional_predictions", "additional_scores", "platform_tests")
    )
    train = cohort[cohort.relationship.eq("Matched specimen")]
    assert cohort.donor.nunique() == 18 and len(cohort) == 26
    assert cohort.groupby("platform").size().to_dict() == {"ONT": 16, "Illumina": 10}
    assert set(train[train.platform.eq("ONT")].donor) == set(train[train.platform.eq("Illumina")].donor)
    assert (
        set(train.donor).isdisjoint(pred.donor)
        and pred.training_donors.eq(7).all()
        and pred.donor.nunique() == 11
    )
    assert cohort.groupby("platform").donor.nunique().sum() == len(cohort)
    assert not cohort.library_id.str.contains("cfdna|plasma", case=False).any()
    assert "LocalStudy7aa439cf9df0489c" not in set(cohort.specimen_id)
    count_inputs = json.loads((DATA / "additional_direct_counts.json").read_text())["inputs"]["vcf_sha256"]
    assert not any("CFDNA" in k.upper() or "PLASMA" in k.upper() for k in count_inputs)
    assert np.allclose(pred.p_Control + pred.p_Leukemia, 1, atol=2e-9)
    assert np.allclose(np.where(pred.truth.eq("Control"), pred.p_Control, pred.p_Leukemia), pred.p_true)
    assert np.allclose(-np.log2(pred.p_true), pred.loss_bits, atol=2e-8)
    for row in scores.itertuples():
        test = pred[
            pred.platform.eq(row.platform) & pred.model.eq(row.model) & pred.sensitivity.eq(row.sensitivity)
        ]
        if row.subset == "Platform-exclusive donors":
            test = test[test.relationship.eq("Platform-exclusive donor")]
        elif row.subset == "Common peripheral-blood groups":
            test = test[test.specimen.eq("Peripheral blood") & test.group.isin(["Control", "AML"])]
        else:
            assert row.subset == "All additional specimens"
        assert (
            test.donor.is_unique
            and row.cases == sum(test.truth == "Leukemia")
            and row.controls == sum(test.truth == "Control")
        )
        by_class = test.groupby("truth").loss_bits.mean()
        assert np.isclose(row.control_gain_bits, 1 - by_class["Control"])
        if len(by_class) == 2:
            assert np.isclose(row.gain_bits, 1 - by_class.mean())
        else:
            assert (
                row.platform == "Illumina"
                and row.subset == "Platform-exclusive donors"
                and np.isnan(row.gain_bits)
            )
    for how, part in tests.groupby("sensitivity"):
        obs = pred[
            pred.sensitivity.eq(how)
            & (
                ((pred.platform == "ONT") & (pred.model == "All ONT layers"))
                | ((pred.platform == "Illumina") & (pred.model == "CNV + variants"))
            )
        ]
        ctrl = obs[obs.truth.eq("Control")].set_index("donor", verify_integrity=True)
        unique = ctrl.index.tolist()
        aml = obs[obs.relationship.eq("Same donor, different draws")].set_index(
            "platform", verify_integrity=True
        )
        signal = aml.at["Illumina", "loss_bits"] - aml.at["ONT", "loss_bits"]
        assert len(ctrl) == 7 and len(aml) == 2 and aml.donor.nunique() == 1
        for row in part.itertuples():
            null = []
            for group in combinations(unique, 2):
                other = list(set(unique) - set(group))
                difference = ctrl.loc[list(group), "loss_bits"].mean() - ctrl.loc[other, "loss_bits"].mean()
                null.extend(
                    [difference]
                    if row.contrast == "Unpaired controls"
                    else [(difference + signal) / 2, (difference - signal) / 2]
                )
            assert row.assignments == len(null) and row.extreme == sum(
                abs(v) >= abs(row.ont_minus_illumina_gain_bits) - 1e-8 for v in null
            )
            assert np.isclose(row.p_two_sided, row.extreme / row.assignments)
    from io import StringIO
    local = assay_evidence().to_csv(index=False,float_format="%.15g")
    tab = pd.read_csv(StringIO(local))
    kinds = {
        "cellular_cohort_membership": 26,
        "fixed_donor_prediction": len(pred),
        "fixed_assay_score": len(scores),
        "exact_platform_comparison": len(tests),
        "whole_library_rate": 54,
        "input_contribution": 5,
    }
    for key, n in kinds.items():
        assert (tab.record_type == key).sum() == n, key
    for key, columns, data in [
        (
            "fixed_donor_prediction",
            ["donor", "platform", "model", "sensitivity", "p_true", "loss_bits"],
            pred,
        ),
        ("fixed_assay_score", ["platform", "model", "sensitivity", "subset", "gain_bits"], scores),
        (
            "exact_platform_comparison",
            ["contrast", "sensitivity", "p_two_sided", "ont_minus_illumina_gain_bits"],
            tests,
        ),
    ]:
        frame = tab.loc[tab.record_type == key, columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(frame, data[columns], check_dtype=False, atol=1e-9)
    effects = tab[tab.record_type == "input_contribution"].set_index("model")
    cv = read("scores").query("platform=='ONT' and cohort=='ONT blood and marrow'").set_index("model")
    np.testing.assert_allclose(
        effects.input_gain_bits,
        cv.loc[effects.index, "balanced_loss_bits"] - cv.loc["All ONT layers", "balanced_loss_bits"],
    )
    stems = (
        "cellular_cohort",
        "additional_predictions",
        "additional_scores",
        "platform_tests",
        "assay_validation",
        "scores",
        "predictions",
    )
    receipt = {
        "unique_cellular_donors": 18,
        "assay_measurements": 26,
        "training_donors": 7,
        "held_out_donors": 11,
        "cell_free_libraries_used": 0,
        "primary_source_sha256": {name: checksum(DATA / (name + ".tsv")) for name in stems},
        "assay_evidence_sha256": hashlib.sha256(local.encode()).hexdigest(),
    }
    (PAPER / "run_settings/paper_code_review/platform_comparison.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )
    print(
        "Additional assays verified for 18 donors, 26 assays, 11 test donors, exact assignments and five input contributions."
    )


if __name__ == "__main__":
    main()
