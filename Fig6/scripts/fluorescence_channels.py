"""Render each fluorescence channel using the exact intensities in the merge."""
import numpy as np
from matplotlib import patheffects


def draw_channel(ax, rgb, column, um_per_px, scale_um, tag, compact=False):
    """Columns show DAPI, green, red and the overlay, at the same pixel scale."""
    if column == 3:
        image = rgb
    else:
        image = np.zeros_like(rgb)
        channel = (2, 1, 0)[column]
        image[:, :, channel] = rgb[:, :, channel]
    ax.imshow(image, vmin=0, vmax=1, interpolation="none")
    ax.set_axis_off()
    # An axes fraction remains calibrated when the artwork is resized.
    length = scale_um / (image.shape[1] * um_per_px)
    if not 0 < length < .85:
        raise ValueError("Scale bar does not fit this field")
    x, y = .94 - length, (.085 if compact else .065)
    line, = ax.plot([x, .94], [y, y], transform=ax.transAxes, color="white",
                    lw=2.35, solid_capstyle="butt",
                    path_effects=[patheffects.withStroke(linewidth=3.7, foreground="black")])
    line.set_gid("microscopy-scale-" + tag)
    ax.text(x-.047 if compact else .94, y if compact else y+.036, f"{scale_um} µm",
            transform=ax.transAxes, ha="right", va="center" if compact else "bottom",
            fontsize=11.4 if compact else 9.6, weight="bold", color="white",
            bbox=dict(fc="black", ec="none", alpha=.65, pad=.4))
