"""Rank site summaries for secondary checks and compute the EBF1 site-only estimates."""

import numpy as np
import pandas as pd
from score import save, load
from contrasts import estimate


def main():
    r = load("methylation")
    r["score_group"] = ""
    r["flow_group"] = ""
    pub = r.study == "GSE280090"
    g = r[pub].groupby(["diagnosis", "factor"]).score.transform("median")
    r.loc[pub, "score_group"] = np.where(r.loc[pub, "score"] >= g, "At or above median", "Below median")
    ok = r.flow.notna()
    r.loc[ok, "flow_group"] = np.where(r.loc[ok, "flow"] >= 50, "At least 50%", "Below 50%")
    t = load("factor_tests")
    targets = []
    for name in ["flow", "score"]:
        data = t[(t.signal == "Measured") & (t.test == name)]
        targets.append(
            [*data.nlargest(5, "median_high").factor, *data.nsmallest(5, "median_high").factor]
        )
    # Use the flow ranking and keep that order for the score and the study.
    assert targets[0][:5] == targets[1][:5] and set(targets[0][5:]) == set(targets[1][5:])
    r["order"] = r.factor.map({v: i + 1 for i, v in enumerate(targets[0])})
    save("ranked_sites", r[r.order.notna()].sort_values(["order", "unit"]))
    # Whole-person resampling within diagnosis and specimen. Use the original overlap weights.
    ef = r[pub & r.factor.eq("EBF1")].reset_index(drop=True)
    y = ef[["measured", "expected", "residual"]].values
    effect, w = estimate(ef, y)
    rng = np.random.default_rng(27649)
    draws = np.zeros((20000, 3))
    for ix in ef.groupby(["tissue", "diagnosis"]).indices.values():
        draws += rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=len(draws)) @ (
            y[ix] * w[ix, None]
        )
    bounds = np.percentile(draws / (w @ w), [2.5, 97.5], axis=0)
    save(
        "example",
        pd.DataFrame(
            dict(
                factor="EBF1",
                component=["Measured", "Expected", "Residual"],
                effect=effect,
                low=bounds[0],
                high=bounds[1],
            )
        ),
    )
    print(effect, bounds)


if __name__ == "__main__":
    main()
