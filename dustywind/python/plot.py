import formulas
import matplotlib
import matplotlib.pyplot as plt
import numpy as np


def format_math_text(x, pos):
    if x == 0:
        return "$0$"
    s = f"{x:.2e}"
    base, exponent = s.split("e")
    return f"${base} \\times 10^{{{int(exponent)}}}$"


def add_line_colorbar(ax, vtk, nb, pipeline, log_scale=True, max_ticks=6):
    sizes = np.asarray(formulas.size(vtk)) * 1e6
    unique_sizes = np.unique(sizes)
    num_colors = len(unique_sizes)

    # 1. Choose continuous vs. discrete mapping based on count
    if num_colors == 1:
        val = unique_sizes[0]
        cmap = plt.get_cmap("managua", 1)
        norm = matplotlib.colors.BoundaryNorm([val - 0.5, val + 0.5], ncolors=1)
        ticks = [val]
    elif num_colors <= 15 and not log_scale:
        # True discrete bins using midpoints between adjacent sorted values
        cmap = plt.get_cmap("managua", num_colors)
        midpoints = 0.5 * (unique_sizes[:-1] + unique_sizes[1:])
        boundaries = np.concatenate(
            [
                [unique_sizes[0] - (midpoints[0] - unique_sizes[0])],
                midpoints,
                [unique_sizes[-1] + (unique_sizes[-1] - midpoints[-1])],
            ]
        )
        norm = matplotlib.colors.BoundaryNorm(boundaries, ncolors=cmap.N)
        ticks = unique_sizes
    else:
        # Continuous colormap for 40 - 1000+ values
        cmap = plt.get_cmap("managua")
        if log_scale:
            positive = sizes[sizes > 0]
            norm = matplotlib.colors.LogNorm(vmin=positive.min(), vmax=positive.max())
            ticks = matplotlib.ticker.LogLocator(numticks=max_ticks)
        else:
            norm = matplotlib.colors.Normalize(vmin=sizes.min(), vmax=sizes.max())
            ticks = matplotlib.ticker.MaxNLocator(nbins=max_ticks)

    sm = matplotlib.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    # 2. Create horizontal colorbar
    fig = ax.get_figure()
    cbar = fig.colorbar(
        sm,
        ax=ax,
        orientation="horizontal",
        pad=0.08,
        ticks=ticks,
    )

    # 3. Format xaxis (not yaxis!) for horizontal orientation
    # cbar.ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(format_math_text))
    # cbar.ax.tick_params(
    #     axis="x", rotation=30
    # )  # Prevents scientific notation collisions
    cbar.set_label("Sizes [microns]")
    return cbar


def colors(ds):
    sizes = formulas.size(ds)
    parts_cmap = plt.get_cmap("managua")
    return parts_cmap(sizes / np.max(sizes))
