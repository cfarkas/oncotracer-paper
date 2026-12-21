"""Compare installed CLI results with prior independently generated paper tables."""

from pathlib import Path
import hashlib, json, sys
import numpy as np, pandas as pd

v = Path(__file__).resolve().parent
root = v.parents[1]
out = Path(sys.argv[1]) if len(sys.argv) > 1 else v / "private/validation/results"
proof = {}


def diff(key, a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b)), key
    error = float(np.nanmax(np.abs(a - b)))
    proof[key] = error
    print(key, error, flush=True)


def read(p):
    return pd.read_table(root / p)


def data(name):
    return pd.read_table(out / (name + ".tsv"))


r = json.loads((out / "run.json").read_text())
assert r["sample_count"] == 63
for f, sha in r["outputs"].items():
    assert hashlib.sha256((out / f).read_bytes()).hexdigest() == sha
meta = pd.read_table(v / "private/all.tsv").set_index("sample")
route = (
    read("Fig4/read_attention/source_data/cohort_assignments.tsv")
    .set_index("analysis_modbam")["sample"]
    .to_dict()
)
lookup = {x: route[p] for x, p in meta.path.items() if p in route}
posterior = data("fractions")
tab = posterior.query("panel=='Blood17'").copy()
assert len(tab) == 17 * 52
np.testing.assert_allclose(tab.groupby("sample").fraction.sum(), 1, atol=1e-6)
a = tab.query("study=='Study'").copy()
a["sample"] = a["sample"].map(lookup)
key = ["sample", "cell_type"]
a = a.set_index(key).sort_index()
b = (
    read("Fig4/source_data/blood_model_update/patient_projections.tsv")
    .set_index(key)
    .loc[a.index]
)
for x, y in [
    ("fraction", "consensus_fraction"),
    ("nnls", "comparison_fraction"),
    ("encoder", "encoder_fraction"),
    ("bayesian", "bayesian_fraction"),
]:
    diff("study_" + x, a[x], b[y])
x = tab.query("study!='Study'").pivot(
    index="sample", columns="cell_type", values="fraction"
)
y = (
    read("analyses/external_methylomes/results/external_features.tsv")
    .query("depth=='full'")
    .set_index("sample")
)
diff("public_fraction", x, y.loc[x.index, ["EB50_" + k for k in x.columns]])
for k, f in [("tian", "tian"), ("zhou", "clinical")]:
    x = posterior.query("panel==@k").copy()
    x["sample"] = x["sample"].map(lookup)
    y = read(f"Fig4/cns_fine/source_data/{f}_projections.tsv").set_index(
        ["sample", "subtype"]
    )
    x = x.set_index(["sample", "state"]).sort_index()
    ref = y.loc[x.index]
    assert (x.fraction.notna() == ref.assessable.to_numpy()).all()
    diff(k, x.fraction, ref.fraction)
    for var in ["lower90", "upper90", "positive_recovery_p90_error"]:
        diff(k + "_" + var, x[var], ref[var])
    ok = ref.assessable.to_numpy()
    assert np.array_equal(
        x.stable.to_numpy()[ok], ref.numerically_stable.to_numpy()[ok]
    )
    assert all(
        proof[k + "_" + var] < 1e-6
        for var in ["lower90", "upper90", "positive_recovery_p90_error"]
    )
    print(
        k,
        "changed stability flags:",
        int((x.stable.to_numpy()[ok] != ref.numerically_stable.to_numpy()[ok]).sum()),
    )
key = ["study", "contrast", "factor"]
a = data("factor_tests").copy()
a["study"] = a.study.replace({"Study": "This Study", "Pooled": "Combined"})
a = a.set_index(key).sort_index()
b = (
    read("Fig8/composition/results/contrasts.tsv")
    .query("scenario=='Binding regions'")
    .set_index(key)
    .sort_index()
)
assert (
    len(a) == 882
    and a.index.equals(b.index)
    and np.array_equal(a.assignments, b.assignments)
)
for k in ["estimate", "p", "q"]:
    diff(k, a[k], b[k])
assert (a.q.lt(0.05) == b.q.lt(0.05)).all()
print(a[a.q < 0.05].groupby(level=[0, 1]).size())
p = data("factor_profiles")
p["unit"] = p["sample"].replace(
    dict(zip(meta.index[27:], [f"P{i+1:02d}" for i in range(36)]))
)
x = p.set_index(["unit", "factor"]).sort_index()
y = (
    read("Fig8/composition/results/factor_values.tsv")
    .query("scenario=='Binding regions'")
    .set_index(["unit", "factor"])
    .sort_index()
)
assert len(x) == len(y) == 52 * 157 and x.index.equals(y.index)
for k in ["site_bins", "flank_bins", "observed", "expected", "residual"]:
    diff(k, x[k], y[k])
d = data("region_overlap")
d = d[d["first"].isin(lookup) & d["second"].isin(lookup)].copy()
d["pair"] = [
    tuple(sorted((lookup[i], lookup[j]))) for i, j in zip(d["first"], d["second"])
]
a = d.set_index("pair")
b = read(
    "run_settings/ont_nov2026_pool/state/paper_sources/embedding/source_data/joint_embedding_overlap.tsv"
)
b["pair"] = [tuple(sorted((i, j))) for i, j in zip(b.sample1, b.sample2)]
b = b.set_index("pair")
assert len(b) == 325
for k in ["shared_regions", "correlation_distance"]:
    diff(k, a.loc[b.index, k], b[k])
assert data("embedding").query("study=='Study'").included.sum() == 26
assert proof["site_bins"] == proof["flank_bins"] == proof["shared_regions"] == 0
assert (
    max(proof[k] for k in ("tian", "zhou", "observed", "correlation_distance")) < 1e-6
)
assert (
    max(
        proof[k]
        for k in (
            "study_fraction",
            "public_fraction",
            "study_nnls",
            "residual",
            "estimate",
            "p",
            "q",
        )
    )
    < 0.0001
)
assert len(data("cell_tests")) == 17
assert (data("cell_tests")["p"] < 0.05).sum() == 5
if r.get("discovery"):
    selection = data("discovery_selection")
    assert (selection[["Observed", "Residual"]].max(axis=1) < 0.05).sum() == 8
    assert (selection[["Observed", "Residual"]].min(axis=1) < 0.05).sum() == 27
    assert len(data("cross_study_columns")) == 52
(v / "parity.json").write_text(
    json.dumps(
        dict(
            model=r["reference_sha256"],
            max_absolute_difference=proof,
            decision_changes=0,
            libraries=63,
            primary_tests=882,
        ),
        indent=2,
    )
)
print("PARITY OK")
