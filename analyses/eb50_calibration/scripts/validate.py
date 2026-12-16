"""Check calibration and B-lineage rankings independently of figure rendering."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from tune import ID, OUT, ROOT, digest, score

def verify_predictions(performance):
    """Recalculate both scores from the three sets of predictions for every partition."""
    selection = json.loads((ROOT / "provenance/selection.json").read_text())
    if (
        selection["parameters_sha256"] != digest(ROOT / "provenance/parameters.json")
        or len(performance) != 18
    ):
        raise ValueError("Calibration parameters or evaluation partitions differ from the locked analysis")
    for partition in performance.index.unique("partition"):
        with np.load(OUT / (partition + ".npz")) as data:
            truth = data["truth"].astype(float)
            positive = truth >= 0.05
            represented = positive.any(axis=0)
            for key, method in [("EB50", score.CONSENSUS), ("tuned", ID), ("ED", score.DEFAULT)]:
                estimates = data[key]
                valid = np.isfinite(estimates).all(axis=1)
                calls = (estimates >= 0.05) & valid[:, None]
                macro_f1 = f1_score(
                    positive[:, represented], calls[:, represented], average="macro", zero_division=0
                )
                # A failed library has the maximum composition error, 100 percentage points.
                error = np.where(valid, 50 * np.abs(truth - estimates).sum(axis=1), 100).mean()
                reported = performance.loc[(partition, method), ["macro_f1", "mean_TV_pp"]]
                np.testing.assert_allclose([macro_f1, error], reported.astype(float))
    print("Verified both metrics for all eighteen method-by-partition comparisons.")



if __name__ == "__main__":
    verify_predictions(pd.read_table(OUT/"performance.tsv").set_index(["partition","method"]))
    grid = pd.read_table(OUT/"calibration_grid.tsv")
    recipes = json.loads((ROOT/"provenance/parameters.json").read_text())["recipes"]
    for name, recipe in recipes.items():
        fit = grid[grid.partition==name]
        assert len(fit)==49 and fit.macro_f1.max()==fit.loc[(fit.t_ed==recipe["t_ed"]) & (fit.t_brm==recipe["t_brm"]),"macro_f1"].item()
    frame = pd.read_table(OUT/"b_lineage_scores.tsv")
    stats = pd.read_table(OUT/"diagnosis_associations.tsv").set_index("contrast")
    assert len(frame)==frame["sample"].nunique()==13
    for model in ["ED","EB50","NNLS"]:
        np.testing.assert_allclose(roc_auc_score(frame.group=="ALL",frame[model]),stats.loc[model,"estimate"])
    print("Verified four calibration grids and all three retrospective AUCs.")
