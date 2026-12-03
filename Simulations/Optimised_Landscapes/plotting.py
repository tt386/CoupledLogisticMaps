"""
Plot optimised landscapes side by side from a run saved by script.py.

Each panel shows the best landscape for one N (plot_N in plotting_params.py) on the
[-window, window]^2 square. The core (the largest stack of coincident nodes) and the
satellites are coloured separately, and stacks are labelled with their node count.

Usage:
    python plotting.py SaveFiles/<run>
    python plotting.py SaveFiles/<run>/Summary.npz   (any file in the run folder also works)

The pdf is written into the run folder as distributions_N_<N list>_seed_<seed>.pdf,
fig_width_mm wide (the widest Heatmaps figure).

r_c_vs_N.pdf plots the optimised critical r against N, for every N and seed in the folder.

combined.pdf puts a row of square landscape panels (one per N, the best seed of each)
above a full-width plot of the optimised r_c, with each N directly below its panel.
"""

import argparse
import glob
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator

import plotting_params as PP


MM = 1/25.4  # mm to inches


###################################################################
### Style
###################################################################

def Apply_Style():
    """Fonts, tick widths and pdf text settings from plotting_params.py."""

    plt.rcParams.update({
        "font.family": PP.font_family,
        "font.size": PP.font_size,
        "xtick.major.width": PP.tick_width,
        "ytick.major.width": PP.tick_width,
        "xtick.minor.width": PP.tick_width/2,
        "ytick.minor.width": PP.tick_width/2,
        "pdf.fonttype": PP.pdf_fonttype,
        "ps.fonttype": PP.pdf_fonttype,
    })


###################################################################
### Data
###################################################################

def Load_Landscape(run_dir, N, seed):
    """
    Best landscape, its r_c and sigma from N_<N>_seed_<seed>.npz, or None if missing.
    Works for files saved before best_r was stored (taken from min_r_list).
    """

    path = os.path.join(run_dir, "N_%d_seed_%d.npz" % (N, seed))

    if not os.path.exists(path):
        print("Missing", path, "- skipped")
        return None

    data = np.load(path)

    best_r = float(data["best_r"]) if "best_r" in data.files else float(data["min_r_list"][-1])

    return np.asarray(data["best_solution"], dtype=float), best_r, float(data["sigma"])


def Load_Best_r(run_dir):
    """
    Optimised r_c from every N_<N>_seed_<seed>.npz in the run folder.
    Returns the sorted N values, the sorted seeds and an (N, seed) array, nan where missing.
    """

    found = {}
    for path in glob.glob(os.path.join(run_dir, "N_*_seed_*.npz")):
        match = re.fullmatch(r"N_(\d+)_seed_(\d+)\.npz", os.path.basename(path))
        if match is None:
            continue

        data = np.load(path)
        best_r = float(data["best_r"]) if "best_r" in data.files else float(data["min_r_list"][-1])
        found[int(match.group(1)), int(match.group(2))] = best_r

    N_values = sorted({N for N, _ in found})
    seed_values = sorted({seed for _, seed in found})

    best_r = np.full((len(N_values), len(seed_values)), np.nan)
    for (N, seed), r_c in found.items():
        best_r[N_values.index(N), seed_values.index(seed)] = r_c

    return np.asarray(N_values), np.asarray(seed_values), best_r


def Plot_r_vs_N(run_dir):
    """Best r_c against N (min over seeds), with every seed shown when there are several."""

    N_values, _, best_r = Load_Best_r(run_dir)

    if len(N_values) == 0:
        print("No N_<N>_seed_<seed>.npz files in", run_dir, "- r_c_vs_N.pdf skipped")
        return

    # Seeds that were still stable at r_hi are inf; they are left out of the plot
    best_r[~np.isfinite(best_r)] = np.nan

    fig, ax = plt.subplots(figsize=(PP.r_width_mm*MM, PP.r_height_mm*MM), layout="constrained")

    if PP.r_reference is not None:
        ax.axhline(PP.r_reference, ls=PP.r_reference_style, color=PP.r_reference_colour,
                   lw=PP.r_reference_line_width)

    if best_r.shape[1] > 1:
        for j in range(best_r.shape[1]):
            ax.plot(N_values, best_r[:, j], ls="none", marker="o", color=PP.r_seed_colour,
                    markersize=PP.r_seed_marker_size)

    ax.plot(N_values, np.nanmin(best_r, axis=1), color=PP.r_colour, marker="o",
            markersize=PP.r_marker_size, lw=PP.r_line_width)

    ax.set_xscale(PP.r_xscale)
    if PP.r_xscale == "linear":
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # N is a whole number
    if PP.r_xticks is not None:
        ax.set_xticks(PP.r_xticks)
    if PP.r_yticks is not None:
        ax.set_yticks(PP.r_yticks)

    path = os.path.join(run_dir, "r_c_vs_N.pdf")
    fig.savefig(path, dpi=PP.dpi)
    plt.close(fig)

    print("Saved", path)


def Align(solution, sigma):
    """
    Rotate about the origin so the furthest node inside the window lies on +x
    (expelled nodes far outside the window are ignored).
    """

    radii = np.linalg.norm(solution, axis=1)
    radii[np.any(np.abs(solution) > PP.window*sigma, axis=1)] = 0
    furthest = np.argmax(radii)

    if radii[furthest] == 0:
        return solution

    angle = -np.arctan2(solution[furthest, 1], solution[furthest, 0])
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle),  np.cos(angle)]])

    return solution @ rotation.T


def Stacks(solution, radius):
    """
    Groups of (near) coincident nodes: each node joins the first group whose
    first node is within radius. Returns a list of index arrays.
    """

    groups = []

    for i, position in enumerate(solution):
        for group in groups:
            if np.linalg.norm(position - solution[group[0]]) < radius:
                group.append(i)
                break
        else:
            groups.append([i])

    return [np.asarray(group) for group in groups]


###################################################################
### Plot
###################################################################

def Core_Mask(solution, sigma):
    """
    The core is the largest stack; ties go to the first stack (the one holding node 0).
    Not "nodes at the origin": node 0 is pinned there but need not be in the core.
    """

    stacks = Stacks(solution, PP.stack_radius*sigma)
    largest = max(stacks, key=len)  # max keeps the first of equal-length stacks

    core = np.zeros(len(solution), dtype=bool)
    core[largest] = True

    return core


def Prepare(solution, sigma):
    """Centre on the core and rotate, as set in plotting_params.py."""

    if PP.centre_on_core:
        solution = solution - solution[Core_Mask(solution, sigma)].mean(axis=0)
    if PP.align:
        solution = Align(solution, sigma)

    return solution


def Draw_Landscape(ax, solution, sigma, N, best_r, title=None, ticks=True,
                   marker_size=None, label_font_size=None):
    """One landscape on [-window, window]^2. title: None follows show_title."""

    title = PP.show_title if title is None else title
    marker_size = PP.marker_size if marker_size is None else marker_size
    label_font_size = PP.font_size if label_font_size is None else label_font_size

    core = Core_Mask(solution, sigma)

    if PP.draw_sigma_circles:
        for x, y in solution:
            ax.add_patch(Circle((x, y), sigma, fill=False, edgecolor=PP.circle_colour,
                                alpha=PP.circle_alpha, lw=PP.circle_line_width))

    ax.scatter(solution[~core, 0], solution[~core, 1], s=marker_size,
               color=PP.satellite_colour, zorder=3, clip_on=True)
    ax.scatter(solution[core, 0], solution[core, 1], s=marker_size,
               color=PP.core_colour, zorder=3, clip_on=True)

    if PP.label_core_count:
        for group in Stacks(solution, PP.stack_radius*sigma):
            if len(group) > 1:
                x, y = solution[group[0]]
                offset = PP.core_label_offset*sigma
                ax.text(x + offset, y + offset, str(len(group)), fontsize=label_font_size,
                        ha="left", va="bottom", zorder=4, clip_on=True)

    outside = np.sum(np.any(np.abs(solution) > PP.window*sigma, axis=1))
    if outside:
        print("N=%d: %d node(s) outside the [-%g, %g]^2 window" % (N, outside, PP.window, PP.window))

    if title:
        text = "N=%d" % N
        if PP.show_r_c:
            text += r", $r_c$=%0.3f" % best_r
        ax.set_title(text, fontsize=PP.font_size)

    ax.set_xlim(-PP.window*sigma, PP.window*sigma)
    ax.set_ylim(-PP.window*sigma, PP.window*sigma)
    if ticks:
        ax.set_xticks(np.asarray(PP.ticks)*sigma)
        ax.set_yticks(np.asarray(PP.ticks)*sigma)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    ax.set_aspect("equal")


def Plot_Combined(run_dir):
    """
    Row of square landscape panels (best seed of each N, unlabelled axes) above a
    full-width r_c plot. Laid out in mm so the page is exactly fig_width_mm wide and
    each N on the r_c axis sits directly below the centre of its panel.
    """

    N_values, seed_values, best_r = Load_Best_r(run_dir)

    if PP.combo_N is not None:
        keep = np.isin(N_values, PP.combo_N)
        N_values, best_r = N_values[keep], best_r[keep]

    if len(N_values) == 0:
        print("No landscapes in", run_dir, "- combined.pdf skipped")
        return

    # Seeds still stable at r_hi are inf; left out of the plot and the choice of seed
    best_r[~np.isfinite(best_r)] = np.nan
    if np.all(np.isnan(best_r), axis=1).any():
        raise SystemExit("combined.pdf: no finite r_c for N = %s"
                         % N_values[np.all(np.isnan(best_r), axis=1)])
    best_seed = seed_values[np.nanargmin(best_r, axis=1)]
    r_best = np.nanmin(best_r, axis=1)

    # Layout (mm). Panels of side s with gaps g fill the width between the margins
    n = len(N_values)
    width = PP.fig_width_mm
    axes_width = width - PP.combo_left_mm - PP.combo_right_mm
    s = (axes_width - (n - 1)*PP.combo_panel_gap_mm)/n
    pitch = s + PP.combo_panel_gap_mm
    title_mm = 1.5*PP.font_size/72*25.4 if PP.combo_show_title else 0

    height = (PP.combo_top_mm + title_mm + s + PP.combo_row_gap_mm
              + PP.combo_r_height_mm + PP.combo_bottom_mm)

    fig = plt.figure(figsize=(width*MM, height*MM))

    def Axes_mm(left, bottom, w, h):
        return fig.add_axes([left/width, bottom/height, w/width, h/height])

    panel_bottom = PP.combo_bottom_mm + PP.combo_r_height_mm + PP.combo_row_gap_mm

    for i, (N, seed) in enumerate(zip(N_values, best_seed)):
        solution, r_c, sigma = Load_Landscape(run_dir, N, seed)

        ax = Axes_mm(PP.combo_left_mm + i*pitch, panel_bottom, s, s)
        Draw_Landscape(ax, Prepare(solution, sigma), sigma, N, r_c,
                       title=PP.combo_show_title, ticks=False,
                       marker_size=PP.combo_marker_size,
                       label_font_size=PP.combo_label_font_size)

    # r_c axis spans the panel row; panel i is centred at x = i
    ax = Axes_mm(PP.combo_left_mm, PP.combo_bottom_mm, axes_width, PP.combo_r_height_mm)
    x = np.arange(n)

    if PP.r_reference is not None:
        ax.axhline(PP.r_reference, ls=PP.r_reference_style, color=PP.r_reference_colour,
                   lw=PP.r_reference_line_width)

    if best_r.shape[1] > 1:
        for j in range(best_r.shape[1]):
            ax.plot(x, best_r[:, j], ls="none", marker="o", color=PP.r_seed_colour,
                    markersize=PP.r_seed_marker_size)

    ax.plot(x, r_best, color=PP.r_colour, marker="o",
            markersize=PP.r_marker_size, lw=PP.r_line_width)

    half = (s/2)/pitch
    ax.set_xlim(-half, n - 1 + half)
    ax.set_xticks(x)
    ax.set_xticklabels([str(N) for N in N_values])
    if PP.r_yticks is not None:
        ax.set_yticks(PP.r_yticks)

    path = os.path.join(run_dir, "combined.pdf")
    fig.savefig(path, dpi=PP.dpi)
    plt.close(fig)

    print("Saved", path)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", help="Run folder in SaveFiles written by script.py, "
                                        "or any file in it (e.g. Summary.npz)")
    args = parser.parse_args()

    # A file in the run folder (Summary.npz, N_<N>_seed_<seed>.npz, ...) stands for its folder
    run_dir = os.path.abspath(args.run_dir)
    if os.path.isfile(run_dir):
        run_dir = os.path.dirname(run_dir)

    landscapes = []
    for N in PP.plot_N:
        loaded = Load_Landscape(run_dir, N, PP.plot_seed)
        if loaded is not None:
            landscapes.append((N, *loaded))

    if not landscapes:
        raise SystemExit("No landscapes found for plot_N = %s, seed %d" % (PP.plot_N, PP.plot_seed))

    # Paper figure: square panels filling fig_width_mm; no axis labels (added later)
    Apply_Style()

    columns = PP.columns or len(landscapes)
    rows = int(np.ceil(len(landscapes)/columns))

    panel_mm = PP.fig_width_mm/columns
    title_mm = 1.5*PP.font_size/72*25.4 if PP.show_title else 0

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(PP.fig_width_mm*MM, rows*(panel_mm + title_mm)*MM),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained"
    )
    axes = axes.ravel()

    for ax, (N, solution, best_r, sigma) in zip(axes, landscapes):
        Draw_Landscape(ax, Prepare(solution, sigma), sigma, N, best_r)

    for ax in axes[len(landscapes):]:
        ax.set_visible(False)

    # No tight bounding box, so the page is exactly fig_width_mm wide
    path = os.path.join(
        run_dir,
        "distributions_N_%s_seed_%d.pdf" % ("-".join(str(N) for N, *_ in landscapes), PP.plot_seed)
    )
    fig.savefig(path, dpi=PP.dpi)
    plt.close(fig)

    print("Saved", path)

    Plot_r_vs_N(run_dir)
    Plot_Combined(run_dir)


if __name__ == "__main__":
    main()
