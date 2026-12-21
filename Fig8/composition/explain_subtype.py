"""Exact empirical interventional SHAP for the frozen ensemble's ALL score.

For each of the 2^17 coalitions, fill the unselected columns with one entire
public row at a time. This retains their dependence within each background.
"""

from math import comb

import numpy as np
import pandas as pd
import torch

from subtype import MAIN, PUBLIC, SEEDS, TRANSFER, WORK, design, read, save


def load_network():
    data = dict(np.load(WORK / "network.npz", allow_pickle=False))
    mean, sd = data.pop("mean"), data.pop("sd")
    weights = []
    for i in (0, 2, 4):
        key = f"layers.{i}."
        w = torch.from_numpy(data[key + "weight"]).transpose(1, 2).contiguous()
        b = torch.from_numpy(data[key + "bias"])[:, None, :]
        assert w.size(0) == len(SEEDS)
        weights.append((w, b))

    def scores(x):
        x = torch.as_tensor((x - mean) / sd, dtype=torch.float64)
        for level, (w, b) in enumerate(weights):
            x = torch.matmul(x, w) + b
            x = torch.tanh(x) if level < 2 else torch.sigmoid(x)
        return x.mean(0).squeeze(-1).numpy()

    return scores


def shapley_game(values, n):
    mask = np.arange(1 << n)
    size = np.array([x.bit_count() for x in range(1 << n)])
    weights = 1 / np.array([n * comb(n - 1, j) for j in range(n)])
    terms = []
    for j in range(n):
        before = mask[mask & (1 << j) == 0]
        after = before | (1 << j)
        terms.append(weights[size[before]] @ (values[after] - values[before]))
    np.testing.assert_allclose(sum(terms), values[-1] - values[0], atol=1e-10)
    return np.array(terms)


def explain():
    torch.set_num_threads(4)
    meta, x, _ = design()
    pred = (
        read("subtype_predictions")
        .query("evaluation==@TRANSFER and model==@MAIN")
        .set_index("sample")
    )
    background = x.loc[meta.study == PUBLIC].to_numpy()
    score = load_network()
    base = score(background).mean()
    n = x.shape[1]
    masks = (np.arange(1 << n)[:, None] & (1 << np.arange(n))) != 0
    records = []
    for code in pred.index:
        profile = x.loc[code].values
        values = np.empty(len(masks))
        for i in range(0, len(masks), 1024):
            hybrids = np.where(masks[i : i + 1024, None, :], profile, background)
            values[i : i + 1024] = (
                score(hybrids.reshape(-1, n)).reshape(-1, len(background)).mean(1)
            )
        np.testing.assert_allclose(
            values[[0, -1]], [base, pred.loc[code, "score"]], atol=1e-9
        )
        terms = shapley_game(values, n)
        for j, state in enumerate(x.columns):
            records.append(
                dict(
                    sample=code,
                    state=state,
                    modified_pct=profile[j],
                    baseline=base,
                    shap_all_score=terms[j],
                    all_score=values[-1],
                    background_n=len(background),
                )
            )
        print(len(records) // n, "of", len(pred), flush=True)
    df = pd.DataFrame(records)
    save("shap", df)
    groups = df["sample"].map(meta.diagnosis)
    summary = df.groupby(["state", groups]).shap_all_score.mean().unstack()
    summary = summary.rename(columns={"AML": "mean_in_aml", "ALL": "mean_in_all"})
    summary["mean_abs_shap"] = df.shap_all_score.abs().groupby(df.state).mean()
    ranked = summary.sort_values("mean_abs_shap", ascending=False).reset_index()
    save("importance", ranked)
    print(ranked.head().to_string(index=False))


if __name__ == "__main__":
    explain()
