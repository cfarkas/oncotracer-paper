"""Rank mask geometries independently in H&E and DAPI. Do not infer lineage."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from skimage.measure import regionprops

from marrow_tiles import OUT, RAW, MASKS, acquisition, checksum, projection, source, BORDER

INPUTS = OUT
RES = INPUTS.parent / "morphology/results"
OUT = RES.parent / "retired"
SAMPLE = "LocalStudy6f449086d666035d"
# A concave contour takes precedence over axis length. Diameter is relative
# to each preparation because the masks represent different structures.
MIN_SOLIDITY = .90
MAX_ROUND_ASPECT = 1.30
SIZES = ["Small", "Medium", "Large"]


def geometry(cell, scale):
    return dict(diameter=cell.equivalent_diameter_area * scale,
                aspect=cell.axis_major_length / cell.axis_minor_length, solidity=cell.solidity)


def he_objects():
    records = pd.read_table(RES/"objects.tsv").query("reason == 'retained'")
    with np.load(RES/"he_masks.npz") as masks:
        for field, frame in records.groupby("field"):
            parts = {p.label:p for p in regionprops(masks[str(field)])}
            for row in frame.itertuples():
                part = parts[row.object_id]
                geo = geometry(part, 4)
                np.testing.assert_allclose(geo["diameter"], row.diameter_px)
                x, y = np.rint((np.array(part.centroid[::-1])+.5)*4-.5).astype(int)
                assert (x, y) == (row.x, row.y)
                yield dict(stain="H&E", series="H&E", field=field, label=row.object_id, x=x, y=y,
                           unit="pixels", **geo)


def nuclei():
    """Check every unique nuclear mask against its original native DAPI plane."""
    measure = pd.read_table(INPUTS/"marrow_objects.tsv")
    fields = pd.read_table(INPUTS/"marrow_fields.tsv")
    for series, block in fields.groupby("series"):
        path = source(series)
        meta = acquisition(path)
        for row in block.itertuples():
            with np.load(MASKS/f"{series}_{row.field:02d}.npz") as rec:
                image = projection(path, meta, row.field)
                assert checksum(image) == row.projection_sha256 == rec["projection"].item()
                mask = rec["labels"]
            data = measure[(measure.series==series) & (measure.field==row.field)]
            assert data.groupby("nucleus_id").size().eq(2).all()
            data = data.drop_duplicates("nucleus_id").set_index("nucleus_id")
            parts = regionprops(mask, intensity_image=image[0])
            assert len(parts) == len(data) == row.objects
            pad = int(np.ceil(3 / row.um_per_px)) + 1
            for part in parts:
                entry = data.loc[part.label]
                y, x = part.centroid
                top, left, bottom, right = part.bbox
                border = (min(x,y,mask.shape[1]-1-x,mask.shape[0]-1-y)<BORDER or
                          min(top,left,mask.shape[0]-bottom,mask.shape[1]-right)<pad)
                area = part.area*row.um_per_px**2
                np.testing.assert_allclose([area,x,y,part.intensity_mean],
                                           [entry.area_um2,entry.x_px,entry.y_px,entry.mean_dapi])
                clipped = part.intensity_max == 65535
                assert clipped == entry.dapi_clipped
                # Apply only DAPI criteria. An antibody can saturate independently.
                status = ("border" if border else "area" if not 20 <= area <= 400 else
                          "low_dapi" if part.intensity_mean<=entry.dapi_cutoff else
                          "clipped_dapi" if clipped else "eligible")
                assert status == entry.status or (status=="eligible" and entry.status in
                                                  ["included", "clipped_marker", "small_ring"])
                obj = dict(stain="DAPI", series=series, field=row.field, label=part.label, x=x, y=y,
                           status=status, unit="µm")
                if status=="eligible":
                    obj.update(geometry(part, row.um_per_px))
                yield obj


def summarize(frame):
    d = frame.copy().sort_values(["series","field","label"]).reset_index(drop=True)
    edges = d.diameter.quantile([1/3,2/3]).values
    d["size_group"] = pd.cut(d.diameter, [-np.inf,*edges,np.inf], labels=SIZES).astype(str)
    d["shape"] = np.select([d.solidity<MIN_SOLIDITY,d.aspect>MAX_ROUND_ASPECT],
                           ["Irregular","Oval"], default="Round")
    assert d.unit.nunique() == 1
    numbers = (d.groupby(["size_group","shape"]).size().rename("n").reset_index()
               .sort_values(["n","size_group","shape"],ascending=[False,True,True]))
    # The medoid is the actual object minimizing distances to all members.
    # Standardize on every eligible object before computing within-group distances.
    features = d[["diameter","aspect","solidity"]]
    z = (features-features.mean())/features.std()
    out = []
    for rank, group in enumerate(numbers.itertuples(),1):
        sel = d.size_group.eq(group.size_group) & d["shape"].eq(group.shape)
        local = z.loc[sel]
        medoid = local.index[cdist(local,local).sum(1).argmin()]
        d.loc[sel,"frequency_rank"] = rank
        d.loc[sel,"medoid"] = d.index[sel] == medoid
        row = d.loc[medoid].to_dict()
        out.append(dict(sample=SAMPLE,**row,n=group.n,total=len(d),percent=100*group.n/len(d),
                        fields=d.loc[sel,["series","field"]].drop_duplicates().shape[0],
                        diameter_tertile1=edges[0],diameter_tertile2=edges[1]))
    assert sum(r["n"] for r in out)==len(d)
    return pd.DataFrame(out).drop(columns="medoid"), d


def main():
    he = pd.DataFrame(he_objects())
    dapi = pd.DataFrame(nuclei())
    qc = dapi.groupby(["series","status"],as_index=False).size().rename(columns={"size":"nuclei"})
    qc.to_csv(OUT/"marrow_dapi_qc.tsv", sep="\t",index=False)
    print(qc.pivot(index="series",columns="status",values="nuclei"))
    stats, measurements = zip(*(summarize(frame) for frame in [he,dapi.query("status == 'eligible'").drop(columns="status")]))
    table = pd.concat(stats, ignore_index=True)
    table["frequency_rank"] = table.frequency_rank.astype(int)
    print(table[["stain","frequency_rank","size_group","shape","n","percent","fields","diameter","aspect","solidity"]].round(2).to_string(index=False))
    table.to_csv(OUT/"marrow_morphology.tsv",sep="\t", index=False,float_format="%.12g")
    pd.concat(measurements).to_csv(RES/"segmentation_geometry.tsv",sep="\t",index=False,float_format="%.12g")
    crops = table.query("stain == 'H&E' and frequency_rank <= 6").copy()
    crops.rename(columns={"frequency_rank":"image_order"},inplace=True)
    # Equal physical crop windows preserve relative size within this preparation.
    crops["width_px"] = crops["height_px"] = 224
    crops["left"] = (crops.x.round().astype(int)-112).clip(0,1636-224)
    crops["top"] = (crops.y.round().astype(int)-112).clip(0,1088-224)
    crops["magnification"] = 100
    crops.to_csv(OUT/"marrow_he_crops.tsv",sep="\t",index=False,float_format="%.12g")


if __name__ == "__main__":
    main()
