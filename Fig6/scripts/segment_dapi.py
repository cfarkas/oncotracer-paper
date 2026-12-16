"""Segment DAPI independently of the antibody channels, once per Leica mosaic."""
from pathlib import Path
from importlib.metadata import version
import hashlib
import json

import numpy as np
import torch
from cellpose import models
from slides import SERIES, ACQ, HERE, LifFile, data

OUT = HERE / 'source_data' / 'dapi_masks'


def tile_bounds(path):
    """Footprint in stage coordinates of each raw scan, before merging."""
    fields = []
    for raw in LifFile(path).image_list:
        if not raw['mosaic_position']:
            continue
        xy = np.array([p[-2:] for p in raw['mosaic_position']]) * 1e6
        half = np.array(raw['dims'][:2]) / np.array(raw['scale'][:2]) / 2
        fields.append((xy.min(0) - half, xy.max(0) + half))
    for i, (lo, hi) in enumerate(fields):
        for other_lo, other_hi in fields[:i]:
            if np.all(np.minimum(hi, other_hi) > np.maximum(lo, other_lo)):
                raise ValueError('Overlapping scan bounds. Register before counting nuclei.')
    return fields


def main():
    OUT.mkdir(exist_ok=True)
    weights = Path.home() / '.cellpose/models/cpsam_v2'
    assert weights.is_file()
    torch.manual_seed(0)
    model = models.CellposeModel(gpu=torch.cuda.is_available(), pretrained_model=str(weights))
    info = dict(cellpose=version("cellpose"), weights=weights.name, fields=[])
    with weights.open('rb') as fh:
        info["weights_sha256"] = hashlib.sha256(fh.read()).hexdigest()
    for pair, filename in SERIES.items():
        bounds = tile_bounds(ACQ / filename)
        for i, (source, frame) in enumerate(data(pair), 1):
            # The original 16-bit DAPI maximum is the only model input.
            dapi = frame[:, :, 2].copy()
            assert source.dims.z == 20
            masks, *_ = model.eval(dapi, batch_size=8, normalize=True, flow_threshold=.4,
                                   cellprob_threshold=0, min_size=15)
            np.savez_compressed(OUT / f"{pair}_{i}.npz", labels=masks.astype(np.uint32))
            entry = dict(series=pair, field=i, name=source.name, instances=int(masks.max()),
                         dapi_sha256=hashlib.sha256(dapi.tobytes()).hexdigest(),
                         stage_bounds_um=np.round(bounds[i-1], 2).tolist())
            info["fields"].append(entry)
            print(entry, flush=True)
        assert len(bounds) == i
    (OUT / 'segmentation.json').write_text(json.dumps(info, indent=2)+'\n')


if __name__ == '__main__':
    main()
