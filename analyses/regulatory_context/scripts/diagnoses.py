"""Keep AML, ALL and CNS donors distinct. Pool only replicate libraries within each donor."""

from pathlib import Path
from itertools import combinations
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

HOME = Path(__file__).resolve().parents[1]
SOURCE = HOME.parents[1] / "Fig5/source_data"


@lru_cache(None)
def assignments(n, k):
    ids = np.array(list(combinations(range(n), k)))
    group = np.zeros((len(ids), n), bool)
    group[np.arange(len(ids))[:, None], ids] = True
    return group / k - (~group) / (n - k)


def screen(x, one, two):
    a = x.loc[one]
    b = x.loc[two]
    y = pd.concat([a, b])
    effect = a.mean() - b.mean()
    result = []
    # Keep sparse estimates missing. Enumerate labels only among measured donors.
    for missing, cols in y.isna().T.groupby(list(y.index)):
        z = y.loc[:, cols.index].dropna()
        k = a[cols.index[0]].count()
        assert k >= 3 and len(z) - k >= 3
        weights = assignments(len(z), k)
        p = (np.abs(weights @ z.to_numpy()) >= abs(effect.loc[cols.index].to_numpy()) - 1e-10).mean(
            0
        )
        result.append(
            pd.DataFrame(
                dict(
                    first=one,
                    second=two,
                    n1=k,
                    n2=len(z) - k,
                    assignments=len(weights),
                    avg1=a[cols.index].mean(),
                    avg2=b[cols.index].mean(),
                    delta_pp=effect.loc[cols.index],
                    p=p,
                )
            )
        )
    return pd.concat(result).reset_index()


def main():
    df = pd.read_table(SOURCE / "tf_native.tsv")
    donors = pd.read_table(SOURCE / "tf_coverage.tsv").set_index("sample").donor
    df["donor"] = df["sample"].map(donors)
    df = df[df.group.isin(["CNS", "ALL", "AML"])]
    levels = ["group", "donor", "matrix", "tf"]
    g = df.groupby(levels).sum(numeric_only=True)
    for region in ["center", "flank"]:
        n = g[region + "_n"]
        for mark, k in [("5mC", "m"), ("5hmC", "h")]:
            g[region + mark] = 100 * g[region + "_" + k] / n.where(n >= 20)
    blocks = []
    for mark in ["5mC", "5hmC"]:
        base = g["center" + mark]
        for scope, v in [("Center", base), ("Center minus flanks", base - g["flank" + mark])]:
            values = v.unstack(["matrix", "tf"])
            for a, b in [("CNS", "ALL"), ("CNS", "AML"), ("ALL", "AML")]:
                blocks.append(screen(values, a, b).assign(mark=mark, scope=scope))
    out = pd.concat(blocks, ignore_index=True)
    assert len(out) == 754 * 12
    out["q"] = false_discovery_control(out.p)
    out.to_csv(HOME / "results/diagnoses.tsv", sep="\t", index=False, float_format="%.11g")
    print(
        out.groupby(["scope", "first", "second", "mark"]).q.agg(["min", lambda x: (x < 0.05).sum()])
    )
    print(out[out.scope == "Center minus flanks"].nsmallest(5, "q").to_string(index=False))


if __name__ == "__main__":
    main()
