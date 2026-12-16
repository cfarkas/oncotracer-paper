#!/usr/bin/env python3
"""Re-read every displayed field from the original WSI and check pixel identity."""
import openslide
import numpy as np
from PIL import Image
from common import *
rows=read(ROOT/'source_data/representative_fields.tsv')
for r in rows:
    slide=openslide.OpenSlide(r['image']);span=int(r['source_span_px']);x=int(r['x']);y=int(r['y'])
    w,h=slide.dimensions
    assert 0<=x<=w-span and 0<=y<=h-span
    im=slide.read_region((x,y),0,(span,span)).convert('RGB').resize((1024,1024),Image.Resampling.LANCZOS)
    saved=Image.open(ROOT/'histology'/f"{r['sample']}_context.png")
    assert np.array_equal(np.asarray(im),np.asarray(saved)),f"Context pixels differ: {r['sample']}"
    ds=int(r['detail_span_px']);dx=int(r['detail_x']);dy=int(r['detail_y'])
    assert dx==x+(span-ds)//2 and dy==y+(span-ds)//2
    detail=slide.read_region((dx,dy),0,(ds,ds)).convert('RGB')
    assert np.array_equal(np.asarray(detail),np.asarray(Image.open(ROOT/'histology'/f"{r['sample']}_detail.png"))),f"Detail pixels differ: {r['sample']}"
    assert abs(span*float(r['source_mpp'])-600)<1 and abs(ds*float(r['source_mpp'])-150)<1
    slide.close()
dump('provenance/slide_pixel_validation.json',dict(n_context_fields=len(rows),n_detail_fields=len(rows),raw_pixel_identity=True,
    interpretation='Every displayed crop matches a fresh level-0 read at the recorded WSI coordinates (context resized with the documented Lanczos interpolation). This verifies image provenance, not tumor representativeness.'))
print(f'All {len(rows)} context and {len(rows)} detail fields match their original WSI pixels.')
