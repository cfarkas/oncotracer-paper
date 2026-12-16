"""Measure stain patterns over all eligible H&E fields before looking at any clinical label."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import cv2
import openslide
import numpy as np
import pandas as pd
from PIL import Image
from skimage.color import rgb2hed
from skimage.feature import graycomatrix, graycoprops

HERE = Path(__file__).resolve().parents[1]
DEST = Path(os.environ.get("CLINICAL_RESULTS_DIR", HERE / "results"))
DEST.mkdir(parents=True, exist_ok=True)
DATA = HERE.parents[1] / "Fig3/source_data"
cv2.setNumThreads(1)


def read_slide(task):
    path, rows = task
    out = []
    with openslide.OpenSlide(path) as slide:
        level = slide.get_best_level_for_downsample(4)
        for r in rows:
            size = int(round(r["span"] / slide.level_downsamples[level]))
            image = slide.read_region((r["x"], r["y"]), level, (size, size)).convert("RGB")
            rgb = np.asarray(image.resize((512, 512), Image.Resampling.BILINEAR))
            gray = rgb.mean(axis=2)
            sat = np.ptp(rgb, axis=2) / np.maximum(rgb.max(2), 1)
            tissue = (gray < 235) & (gray > 20) & (sat > 0.06)
            # Enforce parity with the section and the quality mask from the collage.
            assert abs(tissue.mean() - r["tissue_fraction"]) < 1e-6
            h, e, _ = rgb2hed(rgb).transpose(2, 0, 1)
            stain = h[tissue]
            # Use four directions and four-pixel spacing. Pairs involving background are removed.
            code = np.where(tissue, np.minimum(h * 80, 15).astype("u1"), 16).astype("u1")
            pairs = graycomatrix(code, [4], np.arange(4) * np.pi / 4, levels=17, symmetric=True)[:16, :16]
            contrast = float(graycoprops(pairs, "contrast").mean())
            tiled = tissue.reshape(8, 64, 8, 64).sum((1, 3))
            signal = (h * tissue).reshape(8, 64, 8, 64).sum((1, 3))
            good = tiled >= 0.60 * 4096
            variation = np.std(signal[good] / tiled[good])
            out.append(
                dict(
                    sample=r["sample"],
                    slide=r["slide_id"],
                    x=r["x"],
                    y=r["y"],
                    nuclear_color_pct=100 * r["nuclear_color_fraction"] / r["tissue_fraction"],
                    hematoxylin=stain.mean(),
                    eosin=e[tissue].mean(),
                    stain_spread=np.ptp(np.quantile(stain, [0.25, 0.75])),
                    tile_heterogeneity=variation,
                    texture_contrast=contrast,
                )
            )
    print(rows[0]["sample"], len(rows), flush=True)
    return out


if __name__ == "__main__":
    candidates = pd.read_table(DATA / "field_candidates.tsv")
    # One aggregate per recorded case. The illustrative image is not the sampling unit.
    keep = (
        (candidates.tissue_fraction >= 0.75)
        & (candidates.nuclear_color_fraction >= 0.08)
        & (candidates.dark_fraction < 0.12)
        & (candidates.sharpness >= 15)
    )
    a = candidates[keep].merge(
        pd.read_table(DATA / "case_slide_pairs.tsv")[["sample", "slide_id", "image"]],
        on=["sample", "slide_id"],
        validate="many_to_one",
    )
    assert len(a) == keep.sum() and a["sample"].nunique() == 17
    with ProcessPoolExecutor(5) as pool:
        fields = pd.DataFrame(
            [
                r
                for group in pool.map(
                    read_slide, [(p, x.to_dict("records")) for p, x in a.groupby("image")]
                )
                for r in group
            ]
        )
    assert len(fields) == len(a) and not fields.duplicated(["slide", "x", "y"]).any()
    fields.to_csv(DEST / "fields.tsv", sep="\t", index=False)
    numeric = fields.columns[4:].tolist()
    # Weight sections equally within each case, irrespective of section area.
    cases = fields.groupby(["sample", "slide"])[numeric].median().groupby("sample").median()
    cases["sections"] = fields.groupby("sample").slide.nunique()
    cases["fields"] = fields.groupby("sample").size()
    cases.to_csv(DEST / "stains.tsv", sep="\t")
