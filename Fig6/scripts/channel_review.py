"""Export the individual channels behind the two culture panels at review size."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from marrow_tiles import OUT, source, acquisition, projection, checksum
from slides import data
from fluorescence_channels import draw_channel

ROOT = Path(__file__).resolve().parents[2]


def marrow():
    fields = pd.read_table(OUT / "marrow_fields.tsv").set_index(["series", "field"])
    for r in pd.read_table(OUT / "marrow_crops.tsv").itertuples():
        path = source(r.series)
        image = projection(path, acquisition(path), r.field)
        if checksum(image) != fields.loc[(r.series, r.field), "projection_sha256"]:
            raise ValueError("Marrow field differs from its recorded projection")
        crop = image[:, r.top:r.top+r.width_px, r.left:r.left+r.width_px]
        maxima = np.array([r.blue_display_max, r.green_display_max, r.red_display_max])
        rgb = np.moveaxis((crop / maxima[:, None, None])[::-1], 0, 2)
        yield r, rgb


def cns():
    for r in pd.read_table(OUT / "microscopy_fields.tsv").itertuples():
        meta, image = next(v for j, v in enumerate(data(r.series), 1) if j == r.field)
        assert np.isclose(1/meta.scale[0], r.um_per_px)
        whole = image[r.top:r.top+r.height, r.left:r.left+r.width]
        side = r.inset_size
        inset = image[r.inset_top:r.inset_top+side, r.inset_left:r.inset_left+side]
        yield r, whole.astype(np.float32)/65535, inset.astype(np.float32)/65535


def sheet(pdf, fields, title, scale):
    # All four panels in a row use the same pixel coordinates and physical scale.
    w, gap, left = 155, 5, 21
    h = w * fields[0][1].shape[0] / fields[0][1].shape[1]
    pitch = h + 23
    width, height = 2*left + 4*w + 3*gap, 60 + len(fields)*pitch
    fig = plt.figure(figsize=(width/72, height/72))
    fig.text(left/width, 1-24/height, title, fontsize=15, weight="bold", va="center")
    for i, (r, rgb) in enumerate(fields):
        y = 60 + i*pitch
        assert np.isclose(rgb.shape[0]/rgb.shape[1], h/w)
        assert 0 <= rgb.min() and rgb.max() <= 1
        labels = [(r.blue,"#305b9a"),(r.green,"#117249"),(r.red,"#b2342c"),("Merge","black")]
        for j, (name, color) in enumerate(labels):
            x = left + j*(w+gap)
            fig.text((x+w/2)/width, 1-(y-9)/height, name, color=color,
                     fontsize=11, weight="bold", ha="center", va="center")
            ax = fig.add_axes([x/width, 1-(y+h)/height, w/width, h/height])
            draw_channel(ax, rgb, j, r.um_per_px, scale, f"{r.series}-{i}-{j}")
    pdf.savefig(fig)
    plt.close(fig)


if __name__ == "__main__":
    output = ROOT / "dossiers/reports/Figure_8_microscopy_channels.pdf"
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype":42, "font.family":"DejaVu Sans"})
    with PdfPages(output, metadata={"Title":"Figure 8 | Confocal fluorescence by channel"}) as pdf:
        sheet(pdf, list(marrow()), "LocalStudy6f449086d666035d   ·   Cultured marrow cells", 5)
        fields = list(cns())
        sheet(pdf, [(r, field) for r, field, _ in fields],
              "LocalStudya2d6a6a8276176f8   ·   Cultured tumor cells", 100)
        sheet(pdf, [(r, crop) for r, _, crop in fields],
              "LocalStudya2d6a6a8276176f8   ·   Magnified regions", 25)
    print(output)
