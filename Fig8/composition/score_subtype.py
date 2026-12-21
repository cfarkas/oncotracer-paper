"""Apply Figure 8E to research profiles of known acute leukemia.

Input is a tab-separated table with sample, state and modified_pct, one row
per specimen and EB50 marker set. Use the same marker regions and scale as
Figure 8D. An ALL score is a class score, not a calibrated diagnostic risk.
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd

DEFAULT = Path(__file__).resolve().parents[1] / "work/subtype/network.npz"


def predict(frame, path=DEFAULT):
    model = dict(np.load(path, allow_pickle=False))
    names = model["states"].tolist()
    cols = ["sample", "state", "modified_pct"]
    if frame.empty or frame[cols].isna().any().any() or set(frame.state) != set(names):
        raise ValueError("Each sample needs all 17 EB50 marker sets.")
    raw = frame.pivot(index="sample", columns="state", values="modified_pct")
    x = raw[names].to_numpy(dtype=float)
    if not np.all((x >= 0) & (x <= 100)):
        raise ValueError(
            "Provide one measured percentage from 0 to 100 per marker set."
        )
    x = (x - model["mean"]) / model["sd"]
    for i in (0, 2, 4):
        key = f"layers.{i}."
        x = (
            x @ model[key + "weight"].transpose(0, 2, 1)
            + model[key + "bias"][:, None, :]
        )
        x = np.tanh(x) if i != 4 else 1 / (1 + np.exp(-x))
    scores = x.mean(axis=0).ravel()
    return pd.DataFrame(
        {
            "sample": raw.index,
            "score": scores,
            "call": np.where(scores >= 0.5, "ALL", "AML"),
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--weights", type=Path, default=DEFAULT)
    args = parser.parse_args()
    table = pd.read_table(args.input, dtype={"sample": str})
    print(predict(table, args.weights).to_csv(sep="\t", index=False), end="")
