"""Read native SP8 tiles from the LocalStudy6f449086d666035d culture without resampling pixels.

The MYC acquisition contains a stitched Lightning reconstruction but no original
stitched stack. Use the same pre-reconstruction detector data for every stain.
"""
from pathlib import Path
import hashlib
import os
from xml.etree import ElementTree

import numpy as np

from marrow_channels import SERIES

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw_data_microscopy" / "LocalStudy6f449086d666035d"
OUT = ROOT / "source_data"
MASKS = OUT / "dapi_masks" / "marrow"
BORDER = 64


def source(series):
    file=RAW / ("LocalStudy64646fab6e6efb62_" + SERIES[series][0] + ".lif")
    if file.is_file() or not os.environ.get("LEICA_NATIVE_ONLY"):
        return file
    # A native memory block is contiguous and precedes all derived images.
    # Only allow a staged read after every native tile is present.
    path=next(p for p in (file.with_suffix(".lif.part"),file.with_suffix(".lif.parallel")) if p.exists())
    info=acquisition(path)
    if path.stat().st_size < info["offset"] + info["tile_bytes"]*info["tiles"]:
        raise EOFError("Native memory block has not finished transferring")
    return path


def acquisition(path):
    """Locate the native image by Leica memory ID, checking axis and channel strides."""
    with path.open("rb") as f:
        head = f.read(13)
        n = int.from_bytes(head[9:], "little")
        xml = ElementTree.fromstring(f.read(2 * n).decode("utf-16le"))
        scan, = (node for node in xml.iter("Element") if node.get("Name") == "TileScan 1")
        mem = scan.find("Memory")
        desc = scan.find("Data/Image/ImageDescription")
        channels = list(desc.iter("ChannelDescription"))
        assert [c.get("LUTName") for c in channels] == ["Blue", "Green", "Red"]
        assert all(c.get("Resolution") == "16" for c in channels)
        dim = {int(c.get("DimID")): c for c in desc.iter("DimensionDescription")}
        w, h, z, nt = (int(dim[i].get("NumberOfElements")) for i in (1, 2, 3, 10))
        assert w == h == 1024 and nt == 16 and z in (19, 20)
        size = w * h * z * 2
        assert [int(c.get("BytesInc")) for c in channels] == [0, size, 2 * size]
        assert [int(dim[i].get("BytesInc")) for i in (1, 2, 3, 10)] == [2, 2*w, 2*w*h, 3*size]
        assert dim[1].get("Length") == dim[2].get("Length") and dim[1].get("Unit") == "m"
        um = float(dim[1].get("Length")) * 1e6 / (w - 1)
        # Adjacent tile centres are separated by more than the retained width.
        pos = np.array([[float(t.get("PosX")), float(t.get("PosY"))] for t in scan.iter("Tile")])*1e6
        assert pos.shape == (nt, 2) and len(np.unique(pos, axis=0)) == nt
        for axis in pos.T:
            coords = np.unique(axis)
            assert len(coords) == 4 and np.diff(coords).min() > (w - 2 * BORDER) * um
        while True:
            block = f.read(22)
            if len(block) != 22 or block[:4] != b"p\0\0\0" or block[8] != 42 or block[17] != 42:
                raise ValueError("No valid native Leica memory block")
            length = int.from_bytes(block[9:17], "little")
            tag = f.read(int.from_bytes(block[18:22], "little") * 2).decode("utf-16le")
            if tag == mem.get("MemoryBlockID"):
                assert length == int(mem.get("Size")) == nt * 3 * size
                return dict(offset=f.tell(), tile_bytes=3*size, planes=z, um_per_px=um,
                            tiles=nt, width_px=w, height_px=h, block=tag)
            f.seek(length, 1)


def projection(path, meta, tile):
    """Compute the maximum at each pixel over all recorded focal planes."""
    assert 1 <= tile <= meta["tiles"]
    offset = meta["offset"] + (tile-1)*meta["tile_bytes"]
    if path.stat().st_size < offset + meta["tile_bytes"]:
        raise EOFError("Incomplete native tile")
    shape = (3, meta["planes"], meta["height_px"], meta["width_px"])
    data = np.memmap(path, dtype="<u2", offset=offset, mode="r", shape=shape)
    return data.max(axis=1)


def checksum(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def segment(series_list):
    """Segment DAPI alone and bind the saved masks to all three measured channels."""
    import torch
    from importlib.metadata import version
    from cellpose import models
    MASKS.mkdir(parents=True, exist_ok=True)
    weights = Path.home() / ".cellpose/models/cpsam_v2"
    weights_sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    torch.manual_seed(0)
    model = models.CellposeModel(gpu=torch.cuda.is_available(), pretrained_model=str(weights))
    for series in series_list:
        path = source(series)
        meta = acquisition(path)
        for t in range(1, meta["tiles"] + 1):
            frame = projection(path, meta, t)
            target = MASKS / f"{series}_{t:02d}.npz"
            digest = checksum(frame)
            if target.exists():
                with np.load(target) as m:
                    if (m["projection"].item() == digest and m["weights"].item() == weights_sha
                            and m["cellpose"].item() == version("cellpose")):
                        continue
            mask, *_ = model.eval(frame[0].copy(), batch_size=8, normalize=True,
                                  flow_threshold=.4, cellprob_threshold=0, min_size=15)
            np.savez_compressed(target, labels=mask.astype(np.uint32), projection=digest,
                                cellpose=version("cellpose"), weights=weights_sha)
            print(series, t, int(mask.max()), flush=True)


if __name__ == "__main__":
    segment(SERIES)
