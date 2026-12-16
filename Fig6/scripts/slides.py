"""Quantitative display of the original merged Leica fields. Retain native detector assignments."""

from pathlib import Path
import sys
import os
import hashlib
import numpy as np
import pandas as pd

sys.path.append(
    os.environ.get(
        "READLIF_SITE", "LocalDisk66e19dbc80814b23/anaconda3/envs/microscopy_extract/lib/python3.10/site-packages"
    )
)
from readlif.reader import LifFile

HERE = Path(__file__).resolve().parents[1]
ACQ = HERE / "raw_data_microscopy"
SERIES = {
    "ZEB1-Iba1": "ZEB1 IBA1 LocalStudyc2035464fa0900af.lif",
    "GFAP": "zeb2 GFAP LocalStudyd8489d189f04c2f0.lif",
    "Iba1": "zeb2 iba1 LocalStudyd8489d189f04c2f0_1.lif",
}
COLORS = {0: "Blue", 1: "Green", 3: "Red"}


def data(key):
    file = ACQ / SERIES[key]
    src = LifFile(file)
    # Use the instrument's merged acquisition, excluding the individual
    # component tiles and the separate Leica Lightning reconstruction.
    lut = [s.get("LUTName") for s in src.xml_root.iter("ChannelDescription")]
    assert all(lut[i : i + 4] == ["Blue", "Green", "Gray", "Red"] for i in range(0, len(lut), 4))
    assert max(o + n for o, n in src.offsets) <= file.stat().st_size
    for k, entry in enumerate(src.image_list):
        if not entry["name"].endswith(" Merged"):
            continue
        a = src.get_image(k)
        assert a.dims.t == a.dims.m == 1 and a.channels == 4
        assert abs(a.scale[0] - a.scale[1]) < 0.001
        frame = np.zeros((a.dims.y, a.dims.x, 3), dtype=np.uint16)
        for c, i in [(0, 2), (1, 1), (3, 0)]:
            for z in range(a.dims.z):
                r = np.array(a.get_frame(z=z, c=c))
                assert r.dtype == np.uint16
                np.maximum(frame[:, :, i], r, out=frame[:, :, i])
        yield a, frame


def collect():
    out = HERE / "source_data"
    meta = []
    for key, file in SERIES.items():
        with (ACQ / file).open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        for i, (a, frame) in enumerate(data(key), start=1):
            record = dict(
                sample="LocalStudya2d6a6a8276176f8",
                series=key,
                field=i,
                acquisition=a.name,
                width_px=a.dims.x,
                height_px=a.dims.y,
                planes=a.dims.z,
                um_per_px=1 / a.scale[0],
                z_step_um=1 / a.scale[2],
                sha256=digest,
            )
            print(record, flush=True)
            for c, j in [(0, 2), (1, 1), (3, 0)]:
                plane = frame[:, :, j]
                meta.append(
                    dict(
                        **record,
                        channel=c,
                        detector=COLORS[c],
                        median=np.median(plane),
                        p99=np.quantile(plane, 0.99),
                        saturated_pct=100 * np.mean(plane == 65535)
                    )
                )
    pd.DataFrame(meta).to_csv(out / "microscopy.tsv", sep="\t", index=False, float_format="%.10g")


def display_fields():
    """Record the selected fields in native zero-based Leica coordinates."""
    path = HERE / "source_data"
    meta = pd.read_table(path / "microscopy.tsv")
    cases = [
        ("ZEB1-Iba1", 1, "ZEB1 / Iba1", 210, 438, 632, 745),
        ("Iba1", 2, "ZEB2 / Iba1", 0, 865, 396, 1164),
        ("GFAP", 1, "ZEB2 / GFAP", 146, 293, 363, 574),
    ]
    fields = []
    for key, index, stains, x, y, cx, cy in cases:
        sel = meta[(meta.series == key) & (meta.field == index)]
        assert len(sel) == 3
        r = sel.iloc[0]
        w, h, size = 960, 900, 196
        y = max(0, y - 110)
        assert x + w <= r.width_px and y + h <= r.height_px
        assert x <= cx - size // 2 < cx + size // 2 <= x + w and y <= cy - size // 2 < cy + size // 2 <= y + h
        fields.append(
            dict(
                sample=r["sample"],
                series=key,
                field=index,
                stain_pair=stains.replace("Iba1", "IBA-1"),
                sha256=r.sha256,
                left=x,
                top=y,
                width=w,
                height=h,
                inset_left=cx - size // 2,
                inset_top=cy - size // 2,
                inset_size=size,
                um_per_px=r.um_per_px,
                overview_scale_um=100,
                inset_scale_um=25,
                zoom=75 * w / (164 * size),
                green=stains.split(" / ")[0],
                red=stains.split(" / ")[1].replace("Iba1", "IBA-1"),
                blue="DAPI",
            )
        )
    pd.DataFrame(fields).to_csv(path / "microscopy_fields.tsv", index=False, sep="\t", float_format="%.12g")


if __name__ == "__main__":
    collect()
    display_fields()
