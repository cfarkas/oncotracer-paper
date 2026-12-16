"""Read the existing culture gates. The source FCS files are checked but never modified."""

from pathlib import Path
import os, hashlib
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = Path(
    os.environ.get(
        "PRIMARY_CYTOMETRY",
        "LocalDisk84a6b3205c64d291/Results_Fondecyt_2026/Cytometry/Primary_Leukemias/Cytometry_13-11-26-Leukemias",
    )
)
OUT = ROOT / "Fig6/source_data"
MARKERS = ["CD13", "CD11b", "CD34"]
PRIMARY = ["LocalStudy6f449086d666035d", "LocalLocal2a9e7f04d339fba9", "LocalStudy581b0c2270ee518b", "LocalStudy3298ea3d4d3e2f97", "LocalStudya5b177f093cfd0fa"]
LINES = ["KG1a", "MV-4-11", "THP1"]


def get(name):
    return pd.read_csv(RUN / "results/tables" / (name + ".csv"))


def write(d, name):
    d.to_csv(OUT / ("flow_" + name + ".tsv"), index=False, sep="\t", float_format="%.12g")


def main():
    manifest = get("input_files")
    assert len(manifest) == 13
    for f in manifest.itertuples():
        with (RUN / Path(f.file).name).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == f.sha256
    meta = get("viability")
    assert set(meta["sample"]) == set(PRIMARY + LINES) and meta["sample"].is_unique
    assert meta.n_live.isna().all() and meta.n_dead.isna().all()
    dx = pd.read_table(ROOT / "Fig5/source_data/tf_coverage.tsv").set_index("sample").group
    assert dx.loc[PRIMARY].tolist() == ["AML", "AML", "ALL", "ALL", "ALL"]
    source = meta[["sample", "n_acquired", "n_total_singlets"]].merge(
        manifest[["sample", "sha256"]], on="sample"
    )
    source["origin"] = source["sample"].map(dx).fillna("Reference line")
    gates = get("marker_threshold_sensitivity")
    gates = gates[gates.marker.isin(MARKERS) & gates.population.eq("Total")].copy()
    gates = gates[
        [
            "sample",
            "marker",
            "max_negative_positive_percent",
            "threshold_linear",
            "n_parent",
            "n_positive",
            "positive_percent_parent",
        ]
    ]
    assert len(gates) == 8 * 3 * 4
    np.testing.assert_allclose(gates.positive_percent_parent, 100 * gates.n_positive / gates.n_parent)
    write(gates, "sensitivity")
    data = gates[gates.max_negative_positive_percent.eq(0.05)].merge(source, on="sample", validate="m:1")
    assert (data.n_total_singlets == data.n_parent).all()
    # The original report suppressed a marker from the entire panel when any
    # sample failed its abundance rule. Preserve that decision and flag the
    # individual failed measurements for the separate descriptive display.
    mfi = get("mfi").query('population=="Total" and subset=="all"')
    data = data.merge(
        mfi[["sample", "marker", "stained_events", "median_fluorescence_linear", "complete_conditions"]],
        on=["sample", "marker"],
        validate="1:1",
    )
    assert (data.stained_events == data.n_positive).all()
    data["passes_abundance"] = (data.n_positive >= 100) & (data.positive_percent_parent >= 0.5)
    assert set(data.loc[data.complete_conditions, "marker"]) == {"CD13"}
    assert len(data) == 24
    write(data.drop(columns=["stained_events", "n_parent"]), "markers")
    pieces = []
    for marker in MARKERS:
        g = get("distribution_" + marker + "_samples").copy()
        assert g.bin.nunique() == 100 and len(g) == 800
        np.testing.assert_allclose(g.n_events / g.n_total_singlets * 100, g.percent_total_singlets)
        assert (g.groupby("sample").n_events.sum() == g.groupby("sample").n_total_singlets.first()).all()
        pieces.append(g.drop(columns=["batch", "group_code"]))
    write(pd.concat(pieces, ignore_index=True), "distribution")
    q = get("marker_pair_quadrants")
    q = q[q.x_marker.isin(MARKERS) & q.y_marker.isin(MARKERS) & q.parent.eq("Total")]
    cols = [
        "sample",
        "x_marker",
        "y_marker",
        "x_status",
        "y_status",
        "n_events",
        "n_total_singlets",
        "percent_total",
    ]
    q = q[cols]
    assert len(q) == 8 * 3 * 4
    np.testing.assert_allclose(q.groupby(["sample", "x_marker", "y_marker"]).percent_total.sum(), 100)
    for side in ["x", "y"]:
        a = (
            q[q[side + "_status"] == "high"]
            .groupby(["sample", "x_marker", "y_marker"])
            .n_events.sum()
            .reset_index()
        )
        d = a.merge(data, left_on=["sample", side + "_marker"], right_on=["sample", "marker"])
        assert (d.n_events == d.n_positive).all()
    write(q, "quadrants")
    print(data.pivot(index="sample", columns="marker", values="positive_percent_parent").round(2))
    print(
        q[
            (q.x_marker == "CD13") & (q.y_marker == "CD11b") & (q.x_status == "high") & (q.y_status == "high")
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
