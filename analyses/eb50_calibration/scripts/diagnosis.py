"""Paired comparison of B-lineage ranks in the 13 ALL and control donors."""

from math import factorial, prod
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PAPER = Path(__file__).resolve().parents[3]
OUT = PAPER / "analyses/eb50_calibration/source_data"
from b_lineage import FIELDS, donor_scores


def bootstrap(n):
    """Enumerate count vectors, weighting each by its multinomial probability."""

    def counts(total, k):
        if k == 1:
            yield [total]
        else:
            for i in range(total + 1):
                for rest in counts(total - i, k - 1):
                    yield [i] + rest

    w = np.asarray(list(counts(n, n)))
    probabilities = np.array([factorial(n) / prod(factorial(i) for i in v) / n**n for v in w])
    np.testing.assert_allclose(probabilities.sum(), 1.0)
    return w, probabilities


def compare():
    folder = PAPER / "Fig4/source_data"
    frame = donor_scores(pd.read_csv(folder / "all_vs_controls_donor_fractions.tsv", sep="\t"))
    frame.to_csv(OUT/"b_lineage_scores.tsv",sep="\t",index=False,float_format="%.12g")
    case = frame.group.eq("ALL")
    n, m = int(case.sum()), int((~case).sum())
    a, p = bootstrap(n)
    b, q = bootstrap(m)
    probs = np.outer(p, q).ravel()
    estimates = {}
    dist = {}
    records = []
    # Each resample uses the same donors for every method. Count ties as half.
    for method in FIELDS.values():
        scores = frame[method].to_numpy()
        delta = scores[case, None] - scores[~case][None, :]
        wins = 2 * (delta > 0) + (delta == 0)
        estimates[method] = int(wins.sum())
        dist[method] = (a @ wins @ b.T).ravel()
        np.testing.assert_allclose(estimates[method] / (2 * n * m), roc_auc_score(case, scores))
    for method in ["ED", "EB50", "NNLS", "ED minus EB50", "ED minus NNLS"]:
        first, _, second = method.partition(" minus ")
        value = estimates[first] - estimates.get(second, 0)
        stats = dist[first] - dist.get(second, 0)
        # Integer half-pair units prevent floating point errors at the quantiles.
        support, ix = np.unique(stats, return_inverse=True)
        cdf = np.cumsum(np.bincount(ix.ravel(), weights=probs))
        low, high = support[np.searchsorted(cdf, [0.025, 0.975])]
        records.append(
            dict(
                contrast=method,
                endpoint="ALL vs control B-lineage rank",
                cases=n,
                controls=m,
                case_control_pairs=n * m,
                concordant_pairs=value / 2 if not second else None,
                estimate=value / (2 * n * m),
                lower_95=low / (2 * n * m),
                upper_95=high / (2 * n * m),
                interval="Paired stratified donor bootstrap, percentile",
                resample_patterns=len(probs),
                analysis="Retrospective, conditional on the three fixed methods, no selection correction",
            )
        )
    # Count where the ranking difference arose, retaining all six cases above.
    # These cells are descriptive; two blood cases cannot support new fitting.
    strata = []
    for spec, cases in frame.loc[case].groupby("specimen_compartment"):
        for method in FIELDS.values():
            delta = cases[method].to_numpy()[:, None] - frame.loc[~case, method].to_numpy()[None, :]
            credit = (delta > 0) + 0.5 * (delta == 0)
            strata.append(
                dict(
                    method=method,
                    case_specimen=spec,
                    cases=len(cases),
                    controls=m,
                    case_control_pairs=credit.size,
                    concordant_pairs=credit.sum(),
                    estimate=credit.mean(),
                    endpoint="ALL vs peripheral-blood controls, case compartment subgroup",
                )
            )
    counts = pd.DataFrame(strata)
    for name, credit in estimates.items():
        assert counts.loc[counts.method.eq(name), "concordant_pairs"].sum() == credit / 2
    counts.to_csv(OUT / "ranking_by_specimen.tsv", sep="\t", index=False, float_format="%.10g")
    result = pd.DataFrame(records)
    result.to_csv(OUT / "diagnosis_associations.tsv", sep="\t", index=False, float_format="%.10g")
    return frame, result


if __name__ == "__main__":
    print(compare()[1][["contrast", "estimate", "lower_95", "upper_95"]].round(3).to_string(index=False))
