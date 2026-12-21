"""Measure fluorescence in the LocalStudy6f449086d666035d culture on unsaturated native pixels.

A background exceedance is a technical measurement, not a positive-cell gate.
Different stains on separate fields cannot establish same-cell expression.
"""
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from marrow_tiles import BORDER, MASKS, OUT, SERIES, acquisition, checksum, projection, source
from quantify_stains import background
from marrow_gates import classify

SAMPLE = "LocalStudy6f449086d666035d"
NEAR_NUCLEUS = {"Actin", "CD3", "CD20"}
CUTS = ("p975","p99","p995")


def tile_measurements(path, meta, series, tile):
    _, green, red = SERIES[series]
    frame = projection(path,meta,tile)
    with np.load(MASKS / f"{series}_{tile:02d}.npz") as record:
        labels=record["labels"].astype(np.int32)
        digest=record["projection"].item()
        assert digest == checksum(frame), "Cellpose mask and source data differ"
        provenance={k:record[k].item() for k in ("weights","cellpose")}
    assert labels.shape == frame.shape[1:]
    um=meta["um_per_px"]
    dapi=frame[0]
    ids=np.arange(1,labels.max()+1)
    xy=np.array(ndi.center_of_mass(np.ones_like(labels,dtype=np.uint8),labels,ids)).reshape(-1,2)
    nuclear_area=np.bincount(labels.ravel())[1:]*um**2
    distance, nearest=ndi.distance_transform_edt(labels==0,return_indices=True)
    # Every nucleus is a barrier, even if its own signal will be rejected.
    ring=np.where((distance>0)&(distance*um<=3), labels[tuple(nearest)],0)
    ring_area=np.bincount(ring.ravel(),minlength=len(ids)+1)[1:]*um**2
    # Native tiles have no synthetic padding. True zero intensities are retained.
    blank=distance*um>=20
    window=2*round(3.5/um)+1
    cutoff={}
    for channel, marker in enumerate(("DAPI",green,red)):
        pix=frame[channel]
        centre,quantiles,patches=background(pix,blank & (pix<65535),window)
        cutoff[marker]=dict(background=centre,windows=patches,**dict(zip(CUTS,quantiles)))
    common=dict(sample=SAMPLE,series=series,field=tile)
    details=dict(**common,**meta,**provenance,projection_sha256=digest,objects=len(ids),
                 green=green,red=red,margin_px=BORDER,patch_px=window)
    if not len(ids):
        return details,pd.DataFrame()
    # Reject border centroids and any cut-off nucleus, then apply the same
    # area and DAPI-intensity rules to both markers before looking at signal.
    y,x=xy.T
    edges=np.minimum.reduce((y,x,labels.shape[0]-1-y,labels.shape[1]-1-x))<BORDER
    boundary=np.ones_like(labels,dtype=bool)
    k=int(np.ceil(3/um))+1
    boundary[k:-k,k:-k]=False
    edges |= ndi.maximum(boundary,labels,ids).astype(bool)
    mean_dapi=ndi.mean(dapi,labels,ids)
    clipped_dapi=ndi.maximum(dapi,labels,ids)==65535
    results=[]
    for channel,marker in [(1,green),(2,red)]:
        pix=frame[channel]
        peri=marker in NEAR_NUCLEUS
        roi=ring if peri else labels
        clipped=ndi.maximum(pix,roi,ids)==65535
        signal=ndi.mean(pix,roi,ids)
        status=np.select([edges,(nuclear_area<20)|(nuclear_area>400),
                          mean_dapi<=cutoff["DAPI"]["p99"],(ring_area<10)&peri,
                          clipped_dapi,clipped],
                         ["border","area","low_dapi","small_ring","clipped_dapi","clipped_marker"],
                         default="included")
        bg=cutoff[marker]
        record=dict(**common,nucleus_id=ids,x_px=x,y_px=y,area_um2=nuclear_area,ring_area_um2=ring_area,
                    status=status,marker=marker,detector="green" if channel==1 else "red",
                    roi="perinuclear" if peri else "nucleus",
                    mean_dapi=mean_dapi,dapi_cutoff=cutoff["DAPI"]["p99"],dapi_clipped=clipped_dapi,
                    marker_clipped=clipped,mean_marker=signal,background_marker=bg["background"],
                    background_windows=bg["windows"],corrected_mfi=signal-bg["background"])
        for cut in CUTS:
            record["cutoff_"+cut]=bg[cut]
            record["above_"+cut]=signal>bg[cut]
        results.append(pd.DataFrame(record))
    return details,pd.concat(results,ignore_index=True)


def report(d):
    for (s,marker,roi),all_cells in d.groupby(["series","marker","roi"],sort=False):
        good=all_cells[all_cells.status=="included"]
        assert not good.empty and not (good.marker_clipped|good.dapi_clipped).any()
        q=good.corrected_mfi.quantile([.05,.25,.5,.75,.95])
        detector, = good.detector.unique()
        yield dict(sample=SAMPLE,series=s,marker=marker,detector=detector,roi=roi,tiles=good.field.nunique(),
                   total_objects=len(all_cells),n=len(good),
                   dapi_excluded=(all_cells.status=="clipped_dapi").sum(),
                   marker_excluded=(all_cells.status=="clipped_marker").sum(),
                   above_count=good.above_p99.sum(),pct_above=100*good.above_p99.mean(),
                   image_rule="CD20 bright" if marker=="CD20" else "above background p99",
                   positive_count=good.image_positive.sum(),positive_pct=100*good.image_positive.mean(),
                   pct_p975=100*good.above_p975.mean(),pct_p995=100*good.above_p995.mean(),
                   q05_mfi=q.iloc[0],q25_mfi=q.iloc[1],median_mfi=q.iloc[2],q75_mfi=q.iloc[3],q95_mfi=q.iloc[4])


def main():
    details, cells = [], []
    for series in SERIES:
        path=source(series)
        meta=acquisition(path)
        for i in range(1,meta["tiles"]+1):
            info,measures=tile_measurements(path,meta,series,i)
            details.append(info)
            if len(measures):
                cells.append(measures)
    d=pd.concat(cells,ignore_index=True)
    gates=classify(d)
    summary=pd.DataFrame(report(d))
    assert len(summary)==8 and len(details)==64
    for name,table in [("marrow_cd20_fit",gates),("marrow_fields",pd.DataFrame(details)),("marrow_objects",d),("marrow_signals",summary)]:
        table.to_csv(OUT/(name+".tsv"),sep="\t",index=False,float_format="%.12g")
    print(summary[["series","marker","n","positive_count","positive_pct","above_count","pct_above","pct_p995","pct_p975","median_mfi"]].round(2).to_string(index=False))


if __name__=="__main__":
    main()
