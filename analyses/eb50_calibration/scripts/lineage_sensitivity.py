"""Test two post hoc ways of using ED for B cells without changing the display rule."""

import numpy as np
import pandas as pd
from tune import OUT, score

B_CELLS = ["Naive B cell", "Memory B cell"]


def hybrid(ed, eb, b, split_with_ed):
    """Keep ED B mass, distribute the complement by EB50 conditional proportions."""
    result = np.asarray(eb, dtype=float).copy()
    total = ed[:, b].sum(1)
    for mask, mass in [(b, total), (~b, 1 - total)]:
        weights = eb[:, mask]
        denom = weights.sum(1, keepdims=True)
        if ((denom[:, 0] == 0) & (mass > 1e-7)).any():
            raise ValueError("No EB50 support for a required conditional distribution")
        result[:, mask] = np.divide(
            weights * mass[:, None], denom, out=np.zeros_like(weights), where=denom > 0
        )
    if split_with_ed:
        result[:, b] = ed[:, b]
    np.testing.assert_allclose(result[:, b].sum(1), total, atol=1e-7)
    np.testing.assert_allclose(result.sum(1), 1, atol=1e-7)
    return result


def evaluate():
    rows = []
    for partition in ["outer_pooled", score.EXTERNAL, score.UNSEEN]:
        with np.load(OUT / (partition + ".npz")) as z:
            truth, classes, ed, eb = [
                z[k].astype(float if k != "classes" else str) for k in ["truth", "classes", "ED", "EB50"]
            ]
        b = np.isin(classes, B_CELLS)
        assert b.sum() == 2 and np.isfinite([ed, eb]).all()
        for name, x in [
            ("EB50", eb),
            ("ED", ed),
            ("ED B subtypes", hybrid(ed, eb, b, True)),
            ("ED B total", hybrid(ed, eb, b, False)),
        ]:
            stats, cells = score.metrics(truth, x, classes)
            yb = truth[:, b].sum(1)
            xb = x[:, b].sum(1)
            tp = np.count_nonzero((xb >= 0.05) & (yb >= 0.05))
            denom = np.count_nonzero(xb >= 0.05) + np.count_nonzero(yb >= 0.05)
            rows.append(
                dict(
                    partition=partition,
                    method=name,
                    mixtures=len(x),
                    macro_f1=stats["macro_f1"],
                    mean_TV_pp=stats["mean_TV_pp"],
                    B_MAE_pp=100 * np.abs(yb - xb).mean(),
                    B_presence_F1=2 * tp / denom if np.any(yb >= 0.05) else np.nan,
                    known_B_mixtures=int((yb >= 0.05).sum()),
                    known_memory_B_mixtures=int((truth[:, classes == "Memory B cell"] >= 0.05).sum()),
                    other_types_macro_F1=np.nanmean(
                        [r["f1"] for r in cells if r["cell_type"] not in B_CELLS]
                    ),
                )
            )
    data = pd.DataFrame(rows)
    data.to_csv(OUT / "lineage_sensitivity.tsv", index=False, sep="\t", float_format="%.10g")
    print(data.round(4).to_string(index=False))


if __name__ == "__main__":
    evaluate()
