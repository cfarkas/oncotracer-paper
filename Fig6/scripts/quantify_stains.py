"""Measure fluorescence per DAPI object in the full merged fields, before display scaling."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from slides import HERE, SERIES, data

OUT = HERE / "source_data"
MASKS = OUT / "dapi_masks"
MARKERS = {"ZEB1-Iba1": ("ZEB1", "IBA-1"), "GFAP": ("ZEB2", "GFAP"), "Iba1": ("ZEB2", "IBA-1")}
GENE = {"ZEB1": "ZEB1", "ZEB2": "ZEB2", "IBA-1": "AIF1", "GFAP": "GFAP"}
QUANTILES = [0.975, 0.99, 0.995]


def background(image, blank, size):
    """Reference distribution of mean intensities in nucleus-distant, fully acquired windows."""
    means = ndi.uniform_filter(image.astype(float), size)
    # A single missing pixel or a nearby nucleus disqualifies the whole patch.
    valid = ndi.minimum_filter(blank, size, mode='constant', cval=0)
    values = means[valid]
    assert values.size > 1000
    return np.median(values), np.quantile(values, QUANTILES), len(values)


def measure(pair, field, raw, um, provenance):
    masks = np.load(MASKS / f"{pair}_{field}.npz")["labels"].astype(np.int32)
    dapi = raw[:, :, 2]
    assert hashlib.sha256(dapi.tobytes()).hexdigest() == provenance['dapi_sha256']
    assert masks.shape == dapi.shape and masks.max() == provenance['instances']
    ids = np.arange(1, masks.max() + 1)
    area = np.bincount(masks.ravel())[1:]
    centers = np.array(ndi.center_of_mass(np.ones_like(dapi, dtype=np.uint8), masks, ids))
    # An isolated zero in a fluorescence channel is a real observation.
    # Exclude only sustained all-channel padding between Leica tiles.
    valid = ndi.binary_closing(raw.any(axis=2), iterations=2)
    distances, nn = ndi.distance_transform_edt(masks == 0, return_indices=True)
    # Voronoi assignment keeps neighbours' rings disjoint. All nuclei, including
    # those later rejected, remain obstacles so their signal is never reassigned.
    ring = np.where((distances > 0) & (distances * um <= 3) & valid, masks[tuple(nn)], 0)
    del nn
    ring_area = np.bincount(ring.ravel(), minlength=len(ids)+1)[1:]
    blank = (distances * um >= 20) & valid
    patch = 2 * round(3.5 / um) + 1
    at_edge = ndi.binary_dilation(~valid, iterations=int(np.ceil(3/um)), border_value=1)
    edge = ndi.maximum(at_edge, masks, ids).astype(bool)
    bg_dapi, cut_dapi, _ = background(dapi, blank, patch)
    nuclear_dapi = ndi.mean(dapi, masks, ids)
    denominator = nuclear_dapi - bg_dapi
    area_um = area * um**2
    status = np.select([edge, (area_um < 20) | (area_um > 400), nuclear_dapi <= cut_dapi[1],
                        ring_area * um**2 < 10],
                       ['edge', 'area', 'weak_DAPI', 'small_ring'], default='included')
    result = []
    for c, marker in zip((1, 0), MARKERS[pair]):
        layer = raw[:, :, c]
        roi = masks if c == 1 else ring
        bg, cuts, n = background(layer, blank, patch)
        measured = ndi.mean(layer, roi, ids)
        ratio = np.divide(measured-bg, denominator, out=np.full(len(ids), np.nan), where=denominator > 0)
        # Retain signed corrected values and direct nuclear scores for both dyes.
        nuclear = ndi.mean(layer, masks, ids)
        sat = ndi.mean(layer == 65535, roi, ids)
        dapi_sat = ndi.mean(dapi == 65535, masks, ids)
        result.append(pd.DataFrame(dict(sample="LocalStudya2d6a6a8276176f8", series=pair, field=field, nucleus_id=ids,
            x_px=centers[:, 1], y_px=centers[:, 0], nuclear_area_um2=area_um, ring_area_um2=ring_area*um**2,
            status=status, gene=GENE[marker], marker=marker, roi="nucleus" if c == 1 else "perinuclear",
            mean_dapi=nuclear_dapi, background_dapi=bg_dapi, dapi_cutoff=cut_dapi[1],
            mean_marker=measured, background_marker=bg, marker_dapi_ratio=ratio,
            marker_clipped_fraction=sat, dapi_clipped_fraction=dapi_sat, background_patches=n,
            cutoff_p975=cuts[0], cutoff_p99=cuts[1], cutoff_p995=cuts[2],
            above_p975=measured>cuts[0], above_background=measured>cuts[1], above_p995=measured>cuts[2],
            nuclear_mean_marker=nuclear, nuclear_above_background=nuclear>cuts[1],
            nuclear_marker_dapi_ratio=np.divide(nuclear-bg, denominator, out=np.full(len(ids), np.nan), where=denominator > 0))))
    return pd.concat(result, ignore_index=True)


def eligible_stains():
    """Each antibody is measured separately. DAPI serves only to locate eligible nuclei."""
    raw = pd.read_table(OUT / "stain_nuclei.tsv")
    usable = raw.status.eq("included") & raw.marker_clipped_fraction.eq(0)
    d = raw.loc[usable].copy()
    d["stain_pair"] = d.series.map({s: " / ".join(m) for s, m in MARKERS.items()})
    # Keep signed intensities even when the estimated background exceeds the signal.
    d["corrected_mfi"] = d.mean_marker - d.background_marker
    assert d.stain_pair.notna().all() and np.isfinite(d.corrected_mfi).all()
    return d


def paired_fields(d):
    """Only match two unsaturated measurements of the same nucleus and ring."""
    if not d.marker_clipped_fraction.eq(0).all():
        raise ValueError("A saturated region reached the paired analysis")
    for key, group in d.groupby(["sample", "series", "field"], sort=False):
        for marker, roi in zip(MARKERS[key[1]], ("nucleus", "perinuclear")):
            assert set(group.loc[group.roi == roi, "marker"]) == {marker}
        # Mask IDs restart in each scan. Omit a pair if either measurement was excluded.
        wide = group.pivot(index="nucleus_id", columns="roi", values="corrected_mfi")
        yield key, wide.dropna(subset=["nucleus", "perinuclear"])


def associations(d):
    """Rank complete pairs within each field of the same culture."""
    for (sample, series, field), pair in paired_fields(d):
        nuclear, ring = MARKERS[series]
        x, y = pair.nucleus, pair.perinuclear
        lo, hi = x.quantile([.25, .75])
        low, high = y[x <= lo], y[x >= hi]
        yield dict(sample=sample, series=series, field=field, stain_pair=f"{nuclear} / {ring}",
                   nuclear_marker=nuclear, ring_marker=ring, nuclei=len(pair),
                   spearman_rho=x.rank().corr(y.rank()), nuclear_q25=lo, nuclear_q75=hi,
                   low_n=len(low), high_n=len(high), low_ring_median=low.median(),
                   high_ring_median=high.median(), ring_median_difference=high.median()-low.median())


def summarize_pairs():
    """Field medians normalize individual values. Chart medians pool fields by stain pair."""
    d = eligible_stains()
    keys = ["sample", "series", "stain_pair", "marker", "gene", "roi"]
    fields = d.groupby(keys + ["field"], as_index=False).agg(
        nuclei=("nucleus_id", "size"), field_median_mfi=("corrected_mfi", "median"))
    if not fields.field_median_mfi.gt(0).all():
        raise ValueError("Nonpositive field median for an antibody")
    pairs = d.groupby(keys, as_index=False).agg(
        fields=("field", "nunique"), nuclei=("nucleus_id", "size"),
        median_mfi=("corrected_mfi", "median"),
        q05_mfi=("corrected_mfi", lambda x: x.quantile(.05)),
        q25_mfi=("corrected_mfi", lambda x: x.quantile(.25)),
        q75_mfi=("corrected_mfi", lambda x: x.quantile(.75)),
        q95_mfi=("corrected_mfi", lambda x: x.quantile(.95)),
    )
    assert len(pairs) == 6 and len(fields) == 8
    for name, frame in [("stain_summary", fields), ("stain_pairs", pairs),
                        ("stain_associations", pd.DataFrame(associations(d)))]:
        frame.to_csv(OUT / (name + ".tsv"), sep="\t", index=False, float_format="%.12g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs-only", action="store_true", help="Reuse verified per-nucleus measurements")
    if parser.parse_args().pairs_only:
        summarize_pairs()
        return
    info=json.loads((MASKS/'segmentation.json').read_text())
    fields={(s["series"],s["field"]):s for s in info["fields"]}
    measured=[]
    for pair in SERIES:
        for field, (obj, raw) in enumerate(data(pair),1):
            measured.append(measure(pair,field,raw,1/obj.scale[0],fields[pair,field]))
    df=pd.concat(measured,ignore_index=True)
    assert len(measured)==len(fields)==4
    df.to_csv(OUT / "stain_nuclei.tsv", sep="\t", index=False, float_format="%.12g")
    summarize_pairs()
    print(df.groupby("status").size()//2)


if __name__ == "__main__":
    main()
