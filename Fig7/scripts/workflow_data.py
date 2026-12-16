"""Recover the displayed training design and the actual Figure 4 predictions for panel A."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
PAPER = BASE.parent
F4 = PAPER / "Fig4"
OUT = BASE / "source_data"


def main():
    # Follow the chosen run, not a later experimental fit.
    record = json.loads((PAPER / "Supp3/provenance/rendering.json").read_text())
    run = Path(record["run"])
    inputs = json.loads((run / "provenance/inputs.json").read_text())
    assert record["adopted"] == "encoder_BRM_consensus" and record["brain_method"] == "QP_simplex"
    s3 = pd.read_csv(PAPER / "Supplementary_Tables/Supp_Table9.csv")
    row = s3.query('section=="training_design"').iloc[0]
    refs = pd.read_table(
        Path(inputs["references"]["path"]).with_name("reference_profiles.tsv"), keep_default_na=False
    )
    train = refs[refs.role.isin(["train", "auxiliary_fine_reference"]) & refs.fine.ne("")]
    test = refs[refs.role.eq("unseen_donor_check")]
    assert not set(train.group) & set(test.group)
    assert test.study.unique().tolist() == ["GSE184269"]
    assert (len(train), train.study.nunique(), train.group.nunique(), train.fine.nunique()) == (
        row.profiles,
        row.studies,
        row.groups,
        row.blood_types,
    )
    cfg = json.loads((run / "models/final/encoder_decoder.json").read_text())
    assert (
        cfg["training_mixtures"] == row.training_mixtures
        and cfg["inner_validation_mixtures"] == row.validation_mixtures
    )

    # Use the same 20 regions for the reference grid and the clinical coverage grid.
    panel = F4 / "blood_strategies/adult_bulk_vae/run_20261201/observations/final/panel.npz"
    with np.load(panel) as atlas, np.load(
        run / "models/final/encoder_decoder_panel.npz"
    ) as ed, np.load(inputs["patients"]["path"]) as obs:
        np.testing.assert_array_equal(atlas["ix"], ed["ix"])
        assert atlas["A"].shape == (row.regions, row.blood_types)
        cols = atlas["ix"][:20]
        beta = pd.DataFrame(atlas["A"][:20].T, index=atlas["classes"], columns=cols)
        maps = pd.DataFrame(
            obs["sites"][:, cols].astype(int),
            index=[f"Map {i+1}" for i in range(int(row.coverage_masks))],
            columns=cols,
        )
    grid = pd.concat(
        [beta, maps], keys=["Reference beta", "Observed sites"], names=["measurement", "source"]
    )
    grid.to_csv(OUT / "workflow_inputs.tsv", sep="\t", float_format="%.7g")

    # Keep the input order from the study profiles, including the two low-depth CNS libraries.
    lib = pd.read_table(OUT / "library_checks.tsv")
    blood = lib[lib.cohort != "CNS"]["sample"]
    cns = lib[lib.cohort == "CNS"]["sample"]
    assert len(lib) == row.patients and lib["sample"].is_unique
    d = pd.read_table(F4 / "source_data/blood_model_update/patient_projections.tsv")
    np.testing.assert_allclose(
        d.consensus_fraction, (d.encoder_fraction + d.bayesian_fraction) / 2, atol=1e-9
    )
    np.testing.assert_allclose(d.consensus_fraction, d.selected_fraction, atol=1e-9)
    palette = pd.read_table(F4 / "source_data/blood_model_update/cell_palette.tsv").set_index(
        "cell_type"
    )
    assert set(d["sample"]) == set(blood) and set(d.cell_type) == set(beta.index)
    result = d[
        ["sample", "cell_type", "encoder_fraction", "bayesian_fraction", "consensus_fraction"]
    ].rename(columns={"consensus_fraction": "fraction"})
    result = result.assign(model="EB50", assessable=True, color=d.cell_type.map(palette.color))
    inputs_count = dict(
        blood=len(blood), cns=len(cns), donors=lib.donor.nunique(), test_donors=test.group.nunique()
    )
    outputs = [result]
    for atlas, name in [("Tian", "tian_projections"), ("Zhou", "clinical_projections")]:
        df = pd.read_table(F4 / f"cns_fine/source_data/{name}.tsv")
        assert df.method.eq("QP_simplex").all() and set(df["sample"]) == set(cns)
        assert df.cell_type.nunique() == row[atlas.lower() + "_types"]
        x = df[["sample", "cell_type", "assessable", "fraction"]].assign(model=atlas)
        x.loc[~x.assessable, "fraction"] = np.nan
        outputs.append(x)
        inputs_count[atlas.lower() + "_eligible"] = x.loc[x.assessable, "sample"].nunique()
    all_rows = pd.concat(outputs, ignore_index=True)
    assert not all_rows.duplicated(["sample", "model", "cell_type"]).any()
    np.testing.assert_allclose(
        all_rows[all_rows.assessable].groupby(["model", "sample"]).fraction.sum(), 1, atol=1e-6
    )
    all_rows.to_csv(OUT / "workflow_predictions.tsv", sep="\t", index=False, float_format="%.10g")
    values = {
        k: int(row[k])
        for k in [
            "profiles",
            "studies",
            "coverage_masks",
            "regions",
            "blood_types",
            "training_mixtures",
            "validation_mixtures",
            "tian_types",
            "zhou_types",
            "patients",
        ]
    }
    values.update(inputs_count)
    pd.DataFrame([values]).to_csv(OUT / "workflow_design.tsv", sep="\t", index=False)
    print("Cross-checked model training, held-out groups and clinical fractions", values)


if __name__ == "__main__":
    main()
