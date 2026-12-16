"""Separate location effects from disease contrasts. Donors are the replicates."""

from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, spearmanr
from tf_common import META, load, save


def tests():
    x = load("tf_native").query("group!='CNS'")
    names = META.query("group!='CNS'").set_index("sample")
    labels = names.group.to_numpy()
    tf = load("tf_reference").query("hits>0").set_index("matrix")

    def block(k):
        return x.pivot(index="sample", columns="matrix", values=k).loc[names.index, tf.index].to_numpy()

    def rate(reg, states):
        n = block(reg + "_n")
        assert n.min() >= 20
        return sum(block(reg + "_" + s) for s in states) * 100 / n

    include = labels != "AML"
    group = labels[include] == "ALL"
    perm = np.zeros((1716, 13), bool)
    for i, chosen in enumerate(combinations(range(13), 6)):
        perm[i, list(chosen)] = True
    weights = perm / 6 - (~perm) / 7
    actual = (perm == group).all(1)
    pb = names.material.eq("Peripheral blood").to_numpy()
    result = []
    for state, mark in (("m", "5mC"), ("h", "5hmC"), ("mh", "pooled")):
        center = rate("center", state)
        flank = rate("flank", state)
        delta = center - flank
        # Enumerate every within-donor sign flip, including zero and tied differences.
        count = np.zeros(delta.shape[1], int)
        for k in range(0, 2**16, 2048):
            signs = 2 * ((np.arange(k, k + 2048)[:, None] >> np.arange(16)) & 1) - 1
            count += (abs(signs @ delta) >= abs(delta.sum(0)) - 1e-10).sum(0)
        out = (
            tf[["tf"]]
            .reset_index()
            .assign(
                mark=mark,
                comparison="Center vs flank",
                effect_pp=delta.mean(0),
                p=count / 65536,
                donors=16,
                control_mean=center[labels == "Control"].mean(0),
                ALL_mean=center[labels == "ALL"].mean(0),
                AML_mean=center[labels == "AML"].mean(0),
                flank_mean=flank.mean(0),
                positive_donors=(delta > 0).sum(0),
            )
        )
        result.append(out)
        for key, values in (("ALL vs control", center), ("ALL vs control, flank corrected", delta)):
            contrasts = weights @ values[include]
            diff = contrasts[actual].ravel()
            p = (abs(contrasts) >= abs(diff) - 1e-10).mean(0)
            sensitivity = values[pb & (labels == "ALL")].mean(0) - values[pb & (labels == "Control")].mean(
                0
            )
            result.append(
                tf[["tf"]]
                .reset_index()
                .assign(
                    mark=mark,
                    comparison=key,
                    effect_pp=diff,
                    p=p,
                    donors=13,
                    control_mean=values[labels == "Control"].mean(0),
                    ALL_mean=values[labels == "ALL"].mean(0),
                    blood_only_pp=sensitivity,
                )
            )
    out = pd.concat(result, ignore_index=True)
    # One multiplicity family for location. Both disease contrasts share the second.
    out["family"] = np.where(out.comparison == "Center vs flank", "location", "diagnosis")
    out["q"] = out.groupby("family").p.transform(lambda p: false_discovery_control(p.to_numpy()))
    save(out, "tf_tests")
    print(out.groupby(["comparison", "mark"]).q.agg(["min", lambda s: (s < 0.05).sum()]))
    print(
        out.query("matrix in ['MA0139.1','MA1930.1','MA0506.2','MA0729.1'] and mark=='pooled'")[
            ["matrix", "comparison", "effect_pp", "p", "q"]
        ].to_string(index=False)
    )
    print(
        out.query("comparison=='Center vs flank' and mark=='pooled'").nsmallest(5, "effect_pp")[
            ["matrix", "tf", "effect_pp", "q"]
        ]
    )


def coverage():
    win = load("tf_windows")
    x = META[["sample", "donor", "group", "material", "mean_depth_x"]].copy()
    totals = win.groupby("sample").sum(numeric_only=True).filter(regex="core_|genome_")
    x = x.join(totals, on="sample")
    for mode in ["core", "genome"]:
        x[mode + "_breadth_pct"] = 100 * x[mode + "_covered"] / x[mode + "_possible"]
        for state in ["m", "h"]:
            x[mode + "_" + state + "_pct"] = 100 * x[mode + "_" + state] / x[mode + "_n"]
    x = x.merge(load("tf_variants").drop(columns=["group", "mean_depth_x"]), on="sample", validate="1:1")
    save(x, "tf_coverage")
    print(x.groupby("group").core_breadth_pct.agg(["min", "median", "max"]))
    print("SNV counts vs depth", spearmanr(x.snvs, x.mean_depth_x))
    print("Median covered", x.core_covered.median(), x.core_breadth_pct.median())


if __name__ == "__main__":
    tests()
    coverage()
