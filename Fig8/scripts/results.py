"""Map the paper's original tests to Figure 8. Selection never changes the FDR denominators."""

from pathlib import Path
import pandas as pd
import numpy as np

FIG = Path(__file__).resolve().parents[1]
DEST = FIG / "provenance"
PUBLIC = "GSE280090"
STUDIES = ["This Study", PUBLIC]


def read(name, folder="composition"):
    return pd.read_table(FIG / folder / "results" / (name + ".tsv"))


def stars(value):
    return "*" * sum(value < cutoff for cutoff in [0.05, 0.01, 0.001, 0.0001])


def contrast_data():
    all_tests = read("contrasts")
    sel = all_tests.query("study==@PUBLIC and scenario=='Binding regions'").copy()
    assert len(sel) == 294 and sel.factor.nunique() == 147
    keep = sel[sel.q < 0.05]
    both = keep.groupby("factor").size().eq(2)
    order = sel.query("contrast=='Observed'").sort_values("estimate").factor
    order = order[order.isin(keep.factor)].tolist()
    shared = keep.query("contrast=='Residual'").sort_values("estimate").factor
    shared = shared[shared.isin(both[both].index)].tolist()
    data = read("factor_values").query("scenario=='Binding regions'").copy()
    data = data[data.factor.isin(order)].copy()
    data["row"] = data.factor.map({s: i + 1 for i, s in enumerate(order)})
    data["violin"] = data.factor.map({s: i + 1 for i, s in enumerate(shared)})
    # Diagnosis sets the column blocks. Within each block, mix the cohorts by
    # estimated precursor DNA share. The public contrasts retain their original sign.
    data["group"] = data.diagnosis.map({"AML": 0, "ALL": 1, "Control": 2})
    precursor = read("coverage").set_index("unit").precursor_pct
    data["precursor_pct"] = data.unit.map(precursor)
    assert data.precursor_pct.notna().all()
    data = data.sort_values(["row", "group", "precursor_pct", "unit"])
    data["column"] = data.groupby("factor").cumcount() + 1
    assert data.groupby("unit").column.nunique().eq(1).all()
    assert data.groupby("factor").unit.nunique().eq(52).all()
    assert not data.duplicated(["factor", "unit"]).any()
    for value in ["observed", "residual"]:
        data[value + "_centered"] = data[value] - data.groupby(["study", "factor"])[
            value
        ].transform("mean")
    np.testing.assert_allclose(data.observed - data.expected, data.residual, atol=1e-7)
    return keep, shared, data


def figure_tests():
    rows = []

    def add(panel, study, endpoint, test, size, effect, p, q, family, source):
        value = p if pd.isna(q) else q
        assert value < 0.05 and p >= 0 and (pd.isna(q) or p <= q + 1e-12)
        rows.append(
            dict(
                panel=panel,
                study=study,
                endpoint=endpoint,
                test=test,
                n=size,
                estimate=effect,
                p=p,
                q=q,
                symbol=stars(value),
                family_size=family,
                source=source,
            )
        )

    chosen, shared, data = contrast_data()
    for t in chosen.itertuples():
        panels = "B"
        if t.factor in shared and t.contrast == "Residual":
            panels += "C"
        for panel in panels:
            add(
                panel,
                PUBLIC,
                t.factor + " " + t.contrast,
                "Site minus flank, B-ALL minus AML (pp)",
                t.n_all + t.n_aml,
                t.estimate,
                t.p,
                t.q,
                294,
                "B-C Subtype tests",
            )
    regions = read("context_tests")
    for t in regions.query("endpoint=='EB50 markers' and q<0.05").itertuples():
        add(
            "D",
            t.study,
            t.feature,
            "Marker modification, ALL minus AML (pp)",
            t.n_all + t.n_aml,
            t.all_minus_aml_pp,
            t.p,
            t.q,
            len(regions),
            "D-E Feature tests",
        )
    out = pd.DataFrame(rows).sort_values("panel", kind="stable")
    assert out.panel.value_counts().to_dict() == dict(B=35, C=8, D=4)
    assert not out.duplicated(["panel", "study", "endpoint"]).any()
    return out, data


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    tests, data = figure_tests()
    tests.to_csv(DEST / "panel_tests.tsv", sep="\t", index=False)
    print("Significant annotations by panel", tests.groupby("panel").size().to_dict())
