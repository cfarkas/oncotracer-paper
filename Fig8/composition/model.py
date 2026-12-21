"""Original vector artwork. The CpG sequence and cells are illustrative."""

import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch
from matplotlib.colors import to_rgb

INK = "#192932"
TEAL = "#007d79"
BLUE = "#384d92"


def blend(a, b, w):
    return (1 - w) * np.array(to_rgb(a)) + w * np.array(to_rgb(b))


def cell(ax, x, y, r, kind, seed):
    """Draw an intact membrane, cytoplasm, nucleus and chromatin texture."""
    rng = np.random.default_rng(seed)
    cyt, nuc = [
        ("#90d4de", "#574392"),
        ("#e0a9bd", "#784d8f"),
        ("#e3b6a5", "#64397c"),
        ("#9eaddd", "#303574"),
    ][kind]

    def disc(u, v, s, t, fc, ec="none", ang=0, lw=0.85):
        e = Ellipse((x + u * r, y + v * r), s * r, t * r, angle=ang, facecolor=fc, edgecolor=ec, lw=lw)
        ax.add_patch(e)
        return e

    disc(0, 0, 2, 2, blend(cyt, "white", 0.23), blend(cyt, INK, 0.38), lw=1.3)
    disc(-0.08, -0.09, 1.76, 1.74, blend(cyt, "white", 0.52))
    for _ in range([28, 84, 126, 22][kind]):
        t = rng.random() * np.pi * 2
        rho = np.sqrt(rng.uniform(0.13, 0.85))
        s = rng.uniform(0.025, 0.078)
        disc(rho * np.cos(t), rho * np.sin(t), s, s, blend(nuc, cyt, rng.uniform(0.35, 0.87)))
    if kind == 1:
        lobes = [
            (-0.34, 0.21, 0.72, 0.87, -6),
            (-0.06, -0.38, 0.79, 0.55, -28),
            (0.39, 0.06, 0.60, 0.82, -18),
        ]
    elif kind == 2:
        lobes = [
            (-0.27, 0.16, 0.75, 1.04, -38),
            (-0.24, -0.35, 0.77, 0.53, -29),
            (0.27, -0.31, 0.81, 0.57, 29),
        ]
    else:
        lobes = [(-0.05, 0.02, 1.50 if kind == 3 else 1.39, 1.61 if kind == 3 else 1.49, 24)]
    for u, v, w, h, angle in lobes:
        disc(u, v, w, h, blend(nuc, INK, 0.16), ang=angle)
    for u, v, w, h, angle in lobes:
        mask = disc(u, v, w * 0.92, h * 0.92, nuc, ang=angle)
        for _ in range(int(50 * w * h)):
            du, dv = rng.normal(size=2) * [0.24 * w, 0.26 * h]
            s = rng.uniform(0.045, 0.17)
            dot = disc(
                u + du,
                v + dv,
                s,
                s * 0.9,
                blend(nuc, "white" if rng.random() > 0.39 else INK, rng.uniform(0.07, 0.31)),
            )
            dot.set_clip_path(mask)
    if kind == 3:
        for u, v in [(-0.27, -0.22), (0.21, 0.12)]:
            disc(u, v, 0.39, 0.32, blend(nuc, "white", 0.48), ang=40)
            disc(u, v, 0.24, 0.22, blend(nuc, "white", 0.36))
    disc(-0.61, -0.60, 0.32, 0.077, blend(cyt, "white", 0.91), ang=-44)


def helix(ax, x, y, length):
    phase = lambda t: np.sin(2 * np.pi * (t - x) / 52 - 0.45)
    for t in np.arange(x + 2, x + length, 4.3):
        a = 10 * phase(t)
        ax.plot([t, t], [y - a, y + a], c="#a4bece", lw=1.6)
    for sign, c in [(-1, TEAL), (1, BLUE)]:
        u = np.linspace(x, x + length, 250)
        ax.plot(u, y + sign * 10 * phase(u), c=c, lw=3.6, solid_capstyle="round")


def arrow(ax, a, b, c=INK, bend=0):
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle="-|>",
            mutation_scale=12.8,
            shrinkA=1,
            shrinkB=1,
            connectionstyle=f"arc3,rad={bend}",
            color=c,
            lw=1.5,
        )
    )
