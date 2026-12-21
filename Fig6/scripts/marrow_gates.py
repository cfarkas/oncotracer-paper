"""Estimate scan-specific brightness groups in the LocalStudy6f449086d666035d culture.

The two-level split describes the spread within a scan. The CD20 mixture
fit below provides a separate check of the CD20 split.
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.mixture import GaussianMixture

POSTERIOR = 0.95

# One acquisition per stain. The MYC scan contributes MYC alone, although
# its paired ZEB2 channel remains visible alongside the other images.
PANEL_MARKERS = (("CD20-ZEB2", "CD20"), ("CD3-Ki67", "CD3"),
                 ("CD20-ZEB2", "ZEB2"), ("ZEB1-actin", "ZEB1"),
                 ("MYC-ZEB2", "MYC"), ("CD3-Ki67", "Ki-67"))


def split_mfi(values):
    """Find the gap giving the smallest sum of within-group squared errors."""
    x = np.sort(np.asarray(values, dtype=float))
    if not np.isfinite(x).all() or x.size < 2 or x[0] == x[-1]:
        raise ValueError("A split requires at least two distinct finite intensities")
    # Total sum of squares is constant. Maximize the sum of n * mean**2
    # over both groups, restricting cuts to gaps between distinct values.
    counts = np.arange(1, x.size)
    left = np.cumsum(x)[:-1] ** 2 / counts
    right = (np.cumsum(x[::-1])[:-1] ** 2 / counts)[::-1]
    score = np.where(np.diff(x) > 0, left + right, -np.inf)
    i = score.argmax()
    return (x[i] + x[i + 1]) / 2


def intensity_groups(cells):
    """Count high and low signals, and check sensitivity to each field."""
    rows, checks = [], []
    panel = pd.MultiIndex.from_frame(cells[["series", "marker"]]).isin(PANEL_MARKERS)
    keep = cells.loc[cells.status.eq("included") & panel]
    if keep[["dapi_clipped", "marker_clipped"]].any().any():
        raise ValueError("Saturated measurements in the eligible population")
    for key, g in keep.groupby(["sample", "series", "marker", "roi"], sort=False):
        ids = dict(zip(["sample", "series", "marker", "roi"], key))
        x = g.corrected_mfi
        cut = split_mfi(x)
        high = x.ge(cut)
        refits = []
        for tile in sorted(g.field.unique()):
            omit = g.field.eq(tile)
            updated = split_mfi(x[~omit])
            new = x.ge(updated)
            refits.append(dict(**ids, omitted_tile=tile, threshold_mfi=updated,
                               high_all_n=new.sum(), held_out_n=omit.sum(),
                               held_out_high_n=new[omit].sum(),
                               held_out_agree_n=(new[omit] == high[omit]).sum()))
        checks.extend(refits)
        counts = [r["high_all_n"] for r in refits]
        rows.append(dict(**ids, n=len(g), tiles=len(refits), median_mfi=x.median(), high_n=high.sum(),
                         low_n=(~high).sum(), high_pct=100 * high.mean(),
                         low_pct=100 * (~high).mean(), threshold_mfi=cut,
                         refit_high_min_n=min(counts), refit_high_max_n=max(counts),
                         held_out_agree_n=sum(r["held_out_agree_n"] for r in refits)))
    summary = pd.DataFrame(rows).set_index(["series","marker"])
    if not summary.index.is_unique or set(summary.index) != set(PANEL_MARKERS):
        raise ValueError("Missing or duplicate microscopy measurement groups")
    # Keep the displayed marker, its measurements and both percentages together.
    ordered = summary.reset_index().sort_values(["median_mfi", "marker"], ignore_index=True)
    return ordered, pd.DataFrame(checks)


def fit_brightness(cd20, withheld=None):
    train = cd20 if withheld is None else cd20[cd20.field != withheld]
    x = train.corrected_mfi.to_numpy()[:, None]
    # Use the original intensity scale. One squared detector unit is the variance floor.
    fits = [GaussianMixture(k, n_init=20, random_state=182, reg_covar=1).fit(x) for k in (1, 2, 3)]
    scores = [model.bic(x) for model in fits]
    model = fits[1]
    low, high = np.argsort(model.means_.ravel())
    dim, bright = model.means_.ravel()[[low, high]]

    def crossing(value):
        return model.predict_proba([[value]])[0, high] - POSTERIOR

    # Take the crossing between peaks, excluding the low tail of a wider component.
    threshold = brentq(crossing, dim, bright)
    intensity = cd20.corrected_mfi.to_numpy()
    probability = model.predict_proba(intensity[:, None])[:, high]
    call = cd20.above_p99 & (intensity >= threshold) & (probability >= POSTERIOR)
    held = cd20.field == withheld
    data = dict(series="CD20-ZEB2", marker="CD20", omitted_tile=withheld or 0, fit_n=len(train),
                bic_one=scores[0], bic_two=scores[1], bic_three=scores[2],
                mean_dim=dim, mean_bright=bright, membership_min=POSTERIOR, threshold_mfi=threshold,
                n_scored=len(cd20), n_bright=int(call.sum()), held_out_n=int(held.sum()),
                held_out_bright=int(call[held].sum()))
    return data, probability, call


def classify(cells):
    """Use only eligible regions. A missing call is distinct from a negative call."""
    keep = cells.status.eq("included")
    cd20 = cells[keep & cells.marker.eq("CD20")]
    primary, probability, bright = fit_brightness(cd20)
    if primary["bic_two"] >= min(primary["bic_one"], primary["bic_three"]):
        raise ValueError("CD20 does not support the two-component brightness rule. Review the scan.")
    records = [primary]
    cells["bright_probability"] = np.nan
    cells["image_positive"] = pd.Series(pd.NA, dtype="boolean", index=cells.index)
    cells.loc[keep,"image_positive"] = cells.loc[keep,"above_p99"].to_numpy()
    cells.loc[cd20.index,"bright_probability"] = probability
    cells.loc[cd20.index,"image_positive"] = bright.to_numpy()
    # Every eligible cell is scored once without using its own tile to place the threshold.
    for tile in sorted(cd20.field.unique()):
        record, _, call = fit_brightness(cd20, tile)
        held = cd20.field.eq(tile)
        record["held_out_matches"] = int((call[held] == bright[held]).sum())
        records.append(record)
    return pd.DataFrame(records)
