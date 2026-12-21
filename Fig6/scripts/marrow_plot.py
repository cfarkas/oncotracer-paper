"""Single-channel projections and within-scan fluorescence in cultured marrow cells."""
import numpy as np
import pandas as pd
from matplotlib import ticker

from marrow_tiles import MASKS, OUT, source, acquisition, projection, checksum
from marrow_gates import intensity_groups, split_mfi
from fluorescence_channels import draw_channel

CROPS = [("CD3-Ki67","Ki-67"),("CD20-ZEB2","CD20"),("ZEB1-actin","ZEB1"),("MYC-ZEB2","MYC")]
HIGH, LOW = "#00776f", "#9aafc5"
LOW_INK = "#435e7c"


def isolated_pair(cell, side=96):
    """Require a single segmented nucleus in the centered view."""
    with np.load(MASKS / f"{cell.series}_{cell.field:02d}.npz") as record:
        labels = record["labels"]
    x, y = round(cell.x_px) - side//2, round(cell.y_px) - side//2
    crop = labels[y:y+side, x:x+side]
    return crop.shape == (side, side) and set(np.unique(crop)) == {0, cell.nucleus_id}


def choose_fields(d, fields):
    # Prefer cells with both channels unsaturated and a primary signal near
    # the median, then break ties by tile and mask ID.
    choices=[]
    for series,marker in CROPS:
        valid = d[(d.series==series)&(d.status=="included")].copy()
        valid["paired"]=valid.duplicated(["field","nucleus_id"],keep=False)
        frame=valid[valid.marker==marker].copy()
        if marker == "CD20":
            # Illustrate the bright group. Retain all eligible rings in the MFI plot.
            frame=frame[frame.image_positive.eq(True)].copy()
        if marker == "Ki-67":
            # Use the same high group as the plot, then select near its median.
            threshold = split_mfi(frame.corrected_mfi.to_numpy())
            frame = frame.loc[frame.corrected_mfi >= threshold].copy()
        frame["deviation"]=(frame.corrected_mfi-frame.corrected_mfi.median()).abs()
        if marker == "Ki-67":
            # A neighboring nucleus can dominate the displayed crop after rescaling.
            frame = frame.loc[frame.paired].copy()
            frame = frame.loc[[isolated_pair(cell) for cell in frame.itertuples()]]
            if frame.empty:
                raise ValueError("No isolated high Ki-67 cell with an eligible CD3 ring")
        if marker == "ZEB1":
            # Choose for visibility of both channels only in the illustration.
            # The plot retains the complete set of eligible ZEB1 nuclei.
            visible = valid.groupby(["field", "nucleus_id"]).above_p99.transform("all")
            frame = frame.loc[frame.paired & visible.loc[frame.index]].copy()
            frame = frame.loc[[isolated_pair(cell) for cell in frame.itertuples()]]
            if frame.empty:
                raise ValueError("No isolated ZEB1–actin pair above field background")
        selected=frame.sort_values(["paired","deviation","field","nucleus_id"],
                                   ascending=[False,True,True,True]).iloc[0]
        row=fields[(fields.series==series)&(fields.field==selected.field)].iloc[0]
        size=96
        # Keep the cell clear of the channel key at the upper left.
        fx, fy = (.5, .5) if marker in {"ZEB1","Ki-67"} else (.58, .56)
        x=int(np.clip(round(selected.x_px)-size*fx,0,row.width_px-size))
        y=int(np.clip(round(selected.y_px)-size*fy,0,row.height_px-size))
        choices.append(dict(sample=selected["sample"],series=series,field=int(row.field),
            nucleus_id=int(selected.nucleus_id),display_marker=marker,
            both_eligible=bool(selected.paired),green=row.green,red=row.red,blue="DAPI",
            left=x,top=y,width_px=size,um_per_px=row.um_per_px,planes=int(row.planes)))
    return pd.DataFrame(choices)


def channels(f, previews, fields):
    """Show aligned channels from the same pixels in each row."""
    images, maxima = [], {}
    for r in previews.itertuples():
        path = source(r.series)
        raw = projection(path, acquisition(path), r.field)
        row = fields[(fields.series == r.series) & (fields.field == r.field)].iloc[0]
        if checksum(raw) != row.projection_sha256:
            raise ValueError(f"Field changed since segmentation: {r.series}, tile {r.field}")
        pixels = raw[:, r.top:r.top+r.width_px, r.left:r.left+r.width_px]
        images.append(pixels)
        for name, plane in zip((r.blue, r.green, r.red), pixels):
            maxima[name] = max(maxima.get(name, 1), int(plane.max()))

    # The same stain has the same linear display range in every field.
    # All cell measurements are taken from the unscaled 16-bit projections.
    for channel in ("blue", "green", "red"):
        previews[channel + "_display_max"] = previews[channel].map(maxima)
    for j, (name, color) in enumerate([("DAPI", "#305b9a"), ("Green", "#117249"),
                                      ("Red", "#b2342c"), ("Merge", "black")]):
        f.label(361.5+64*j, 630, name, 11.3, "bold", color, "center")
    for i, (r, pixels) in enumerate(zip(previews.itertuples(), images)):
        names = (r.blue, r.green, r.red)
        gray = pixels.astype(float) / np.array([maxima[k] for k in names])[:, None, None]
        rgb = np.moveaxis(gray[::-1], 0, 2)
        y = 641 + 64*i
        for j in range(4):
            a = f.axes(331+64*j, y, 61, 61)
            draw_channel(a, rgb, j, r.um_per_px, 5, f"marrow-{i}-{j}", compact=True)
            if j in (1, 2):
                a.text(.035, .97, names[j], transform=a.transAxes, fontsize=9.6*f.SCALE,
                       va="top", color={1:"#56ff7a", 2:"#ff7575"}[j], weight="bold",
                       bbox=dict(fc="black", ec="none", alpha=.7, pad=.6))


def distribution(f, cells, groups):
    """Relate individual intensities and the cut to the percentage in each group."""
    n = len(groups)
    for x, name, color, align in [(598, "Marker", "black", "left"),
                                  (692, "n", "black", "center"),
                                  (818, "Corrected MFI (10³ a.u.)", "black", "center"),
                                  (945, "High", HIGH, "center"),
                                  (1088, "Low", LOW_INK, "center")]:
        f.label(x, 630, name, 11.3, "bold", color, align)
    y, step = 643, 38.5
    a = f.axes(715, y, 200, n*step)
    bars = f.axes(970, y, 93, n*step)
    bars.set_axis_off()
    bars.set_xlim(0,100)
    a.set_xscale("log")
    a.set_xticks([.3, 1, 3, 10, 30], ["0.3","1","3","10","30"])
    a.xaxis.set_minor_locator(ticker.NullLocator())
    a.tick_params(axis="x", labelsize=10*f.SCALE, length=3*f.SCALE)
    a.set_xlim(.20, 42)
    a.set_yticks([])
    a.spines[["top", "right", "left"]].set_visible(False)
    a.grid(axis="x", color="#d9e0e4", lw=.55*f.SCALE)
    rng = np.random.default_rng(182)
    for i, row in enumerate(groups.itertuples()):
        series, marker = row.series, row.marker
        x = cells.loc[(cells.series == series) & (cells.marker == marker) &
                      cells.status.eq("included"), "corrected_mfi"].to_numpy()
        if x.min() <= 0 or x.min()/1000 < .20 or x.max()/1000 > 42:
            raise ValueError("Adjust the MFI axis before rendering")
        high = x >= row.threshold_mfi
        mid = y + (i+.5)*step
        f.label(598, mid, marker, 10.9, "bold")
        f.label(692, mid, f"{row.n}", 11, align="center")
        line = dict(color="#172127", lw=.88*f.SCALE)
        bp = a.boxplot(x/1000, vert=False, positions=[i-.145], widths=.23, whis=(5,95),
                       manage_ticks=False, showfliers=False, patch_artist=True,
                       boxprops=dict(ec="#172127", fc="white", lw=.9*f.SCALE),
                       capprops=line, whiskerprops=line, medianprops=line)
        bp["boxes"][0].set_gid(f"marrow-box-{i}")
        a.scatter(x/1000, i+rng.uniform(.04, .32, len(x)), s=(3*f.SCALE)**2, lw=0,
                  alpha=.87, color=np.where(high, HIGH, LOW))
        a.vlines(row.threshold_mfi/1000, i-.36, i+.39, color="black", lw=.95*f.SCALE,
                 ls=(0,(2,1.4)), zorder=5)
        bars.barh(i, row.high_pct, height=.39, color=HIGH, edgecolor="none")
        bars.barh(i, row.low_pct, left=row.high_pct, height=.39, color=LOW, edgecolor="none")
        for x0, pct, color in [(945, row.high_pct, HIGH), (1088, row.low_pct, LOW_INK)]:
            f.label(x0, mid, f"{pct:.1f}%", 11.4, "bold", color, "center")
    for axis in (a, bars):
        axis.set_ylim(n-.5, -.5)


def marrow(f):
    f.panel("F", "LocalStudy6f449086d666035d   ·   Cultured marrow cells")
    fields = pd.read_table(OUT/"marrow_fields.tsv")
    cells = pd.read_table(OUT/"marrow_objects.tsv")
    groups, checks = intensity_groups(cells)
    previews = choose_fields(cells, fields)
    channels(f, previews, fields)
    distribution(f, cells, groups)
    for name, frame in [("crops", previews), ("intensity", groups), ("intensity_checks", checks)]:
        frame.to_csv(OUT/f"marrow_{name}.tsv", sep="\t", index=False, float_format="%.12g")
