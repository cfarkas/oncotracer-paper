"""Drawing conventions from Supplementary Figure 4 for the related benchmarks."""

import numpy as np
from matplotlib import colors, rcParams
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path

from Fig5.scripts.paper_panels import Page

FONT = "Liberation Sans"
INK, MUTED, RULE = "#14191d", "#626d73", "#687d85"
TEAL, RUST, PURPLE = "#176d86", "#a43d20", "#5e418b"
HEAT = colors.LinearSegmentedColormap.from_list(
    "teal_indigo", ["#f3faf4", "#b7e6d5", "#68c9bc", "#299bad", "#3965a1", "#422564"]
)


def text_color(fill):
    """Keep the values legible even when a color falls near the midpoint."""
    rgb = np.asarray(colors.to_rgb(fill))
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    return "white" if linear @ [.2126, .7152, .0722] < .18 else "#101a22"


def brace(parent, transform, left, right, y, height, lw=.65):
    """Group adjacent columns. Positive height points up on an ordinary y-axis."""
    mid = (left + right) / 2
    dx = min(.085 * (right - left), .025 * (right - left) + abs(height))
    points = [(left, y-height), (left, y), (left+dx, y),
              (mid-dx, y), (mid, y), (mid, y+height),
              (mid, y), (mid+dx, y), (right-dx, y), (right, y), (right, y-height)]
    path = Path(points, [1, 3, 3, 2, 3, 3, 3, 3, 2, 3, 3])
    parent.add_artist(PathPatch(path, transform=transform, clip_on=False,
                                fill=False, edgecolor=INK, lw=lw))


def key(ax, x, y, w, h):
    """Draw a continuous key in vector form, with no image interpolation."""
    for i in range(80):
        ax.add_patch(Rectangle((x + i*w/80, y), w/80 + .03, h,
                               facecolor=HEAT(i/79), edgecolor="none"))


class SupplementPage(Page):
    """Use the paper's subpanel geometry with S4 type, axes and rules."""

    def __init__(self, number, height, tiles):
        super().__init__(number, height, tiles, supplementary=True)
        s = self.SCALE
        rcParams.update({
            "font.family": FONT, "font.size": 11.8*s, "text.color": INK,
            "axes.labelsize": 12*s, "axes.labelweight": "bold",
            "axes.labelcolor": INK, "axes.edgecolor": INK,
            "xtick.color": INK, "ytick.color": INK,
            "xtick.labelsize": 11.4*s, "ytick.labelsize": 11.4*s,
        })

    def panel(self, letter, title):
        left, top, right, _ = self.TILES[letter]
        self.label(left+10, top+17, letter, 20.5, "bold", gid="panel-"+letter)
        self.label(left+40, top+17, title, 15.5, "bold")
        line_y = 1 - (top+34) / self.H
        self.fig.add_artist(Line2D([(left+10)/self.W, (right-10)/self.W],
                                   [line_y]*2, color=RULE, lw=.92*self.SCALE,
                                   transform=self.fig.transFigure))

    def group(self, left, right, top, height=4):
        brace(self.fig, self.fig.transFigure, left/self.W, right/self.W,
              1-top/self.H, height/self.H, .8*self.SCALE)

    def tile(self, x, y, w, h, fraction, value, *, size=12, bold=False):
        fill = HEAT(float(np.clip(fraction, 0, 1)))
        self.fig.add_artist(Rectangle(
            (x/self.W, 1-(y+h)/self.H), w/self.W, h/self.H, transform=self.fig.transFigure,
            facecolor=fill, edgecolor="white", linewidth=.75*self.SCALE, zorder=1.5))
        self.label(x+w/2, y+h/2, value, size, "bold" if bold else "normal",
                   text_color(fill), "center")

    def frame(self, x, y, w, h):
        self.fig.add_artist(Rectangle(
            (x/self.W, 1-(y+h)/self.H), w/self.W, h/self.H,
            transform=self.fig.transFigure, facecolor="none", edgecolor=INK,
            linewidth=1.05*self.SCALE, zorder=2))
