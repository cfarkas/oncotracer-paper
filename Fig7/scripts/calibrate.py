"""Transfer only measurement effects from paired sparse and dense external EB50 profiles."""

import numpy as np
import pandas as pd
from atlas import ROOT, save

PUBLIC = ROOT / "analyses/external_methylomes/results"
F5 = ROOT / "Fig5/source_data"


def project(x):
    # Euclidean projection to nonnegative fractions with a unit sum.
    y = np.sort(x, axis=1)[:, ::-1]
    t = (y.cumsum(1) - 1) / np.arange(1, y.shape[1] + 1)
    offset = t[np.arange(len(y)), (y > t).sum(1) - 1]
    v = np.maximum(0, x - offset[:, None])
    np.testing.assert_allclose(v.sum(1), 1, atol=1e-7)
    return v


def measure(truth, estimate):
    tv = 50 * np.abs(truth - estimate).sum(1)
    y = truth >= 0.05
    p = estimate >= 0.05
    tp = (y & p).sum(0)
    num = y.sum(0)
    signal = num > 0
    return dict(
        TV_pp=tv.mean(),
        macro_F1=(2 * tp[signal] / (num + p.sum(0))[signal]).mean(),
        precision=tp.sum() / p.sum(),
        recall=tp.sum() / y.sum(),
        absent_fpr=(p & ~y).sum() / (~y).sum(),
    )


def main():
    src = pd.read_table(PUBLIC / "external_features.tsv", dtype={"depth": str})
    known = pd.read_table(F5 / "mixture_depth.tsv")
    clinical = pd.read_table(F5 / "layer_inputs.tsv")
    labels = pd.read_table(F5 / "mixture_truth.tsv").set_index("replicate")
    cells = list(labels.columns)
    e = ["EB50_" + k for k in cells]
    estimates = ["estimate_" + k for k in cells]
    dense = src.query('depth=="full"').set_index("sample")[e].sort_index()
    local = pd.read_table(ROOT / "Fig4/source_data/blood_model_update/patient_projections.tsv")
    full = local.pivot(index="sample", columns="cell_type", values="consensus_fraction")[cells]
    assert len(dense) == 36 and len(full) == 16 and set(full.index).isdisjoint(dense.index)
    assert len(labels) == 48 and (labels.ge(0.05).sum() > 0).sum() == 5
    rows = []
    bias = []
    details = []
    summary = []
    for d in [0.01, 0.02, 0.03]:
        thin = src[src.depth == str(d)]
        assert thin.groupby("sample").size().eq(12).all()
        # Each public specimen contributes once. Diagnostic labels are never used.
        delta = dense - thin.groupby("sample")[e].mean().loc[dense.index]
        shift = np.median(delta.to_numpy(), axis=0)
        bias.extend(dict(depth=d, cell_type=c, shift_pp=100 * v) for c, v in zip(cells, shift))
        for dataset, table in [("Known mixtures", known), ("Clinical stability", clinical)]:
            table = table[table.depth == d]
            k = dataset == "Known mixtures"
            x = table[estimates if k else e].to_numpy()
            y = (labels.loc[table.replicate] if k else full.loc[table["sample"]]).to_numpy()
            assert len(x) == 16 * (48 if k else 12)
            if k:
                np.testing.assert_allclose(50 * np.abs(x - y).sum(1), table.TV_pp, atol=1e-4)
            for method, p in [("EB50", x), ("Coverage transfer", project(x + shift))]:
                metrics = measure(y, p)
                summary.append(
                    dict(
                        test=dataset,
                        depth=d,
                        method=method,
                        profiles=len(p),
                        **(metrics if k else {"TV_pp": metrics["TV_pp"]})
                    )
                )
                for sid, idx in table.groupby("sample").indices.items():
                    tv = 50 * np.abs(p[idx] - y[idx]).sum(1).mean()
                    rows.append(dict(test=dataset, sample=sid, depth=d, method=method, TV_pp=tv))
                    if not k:
                        for c, pred, actual in zip(cells, p[idx].mean(0), y[idx][0]):
                            details.append(
                                dict(
                                    sample=sid,
                                    cell_type=c,
                                    depth=d,
                                    method=method,
                                    sparse_fraction=pred,
                                    native_EB50=actual,
                                )
                            )
    save(pd.DataFrame(rows), "coverage_by_library")
    save(pd.DataFrame(summary), "coverage_test")
    save(pd.DataFrame(details), "blood_sensitivity")
    save(pd.DataFrame(bias), "coverage_bias")
    print(pd.DataFrame(summary).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
