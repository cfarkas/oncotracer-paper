"""Black borders for the paper's data bars, scaled to the size of Figure 4G."""


def style_bars(fig, *, outline_scale=1.0):
    """Apply after setting plot limits, before the label and clipping checks."""
    from matplotlib.container import BarContainer
    from matplotlib.patches import Rectangle

    # The canvases have different physical widths but print at the same page width.
    scale = fig.get_figwidth() / 24.4
    for ax in fig.axes:
        bars = [patch for group in ax.containers if isinstance(group, BarContainer)
                for patch in group.patches]
        if not bars:
            continue

        for patch in bars:
            # On a log scale or in small stacks, keep a visible core of the fill.
            # A zero observation must not acquire a false outline at the baseline.
            box = patch.get_window_extent()
            short_side = min(box.width, box.height) * 72 / fig.dpi
            width = outline_scale * min(2.15 * scale, 0.17 * short_side)
            patch.set(edgecolor="black" if width else "none", linewidth=width,
                      joinstyle="miter")

        for spine in ax.spines.values():
            if spine.get_visible():
                spine.set(color="black", linewidth=1.85 * scale)
        ax.tick_params(width=1.45 * scale, color="black")
        legend = ax.get_legend()
        if legend:
            for key in legend.get_patches():
                if isinstance(key, Rectangle):
                    key.set(edgecolor="black", linewidth=outline_scale * 1.45 * scale)
