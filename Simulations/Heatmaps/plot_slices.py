"""
Plot one heatmap per N from an npz saved by script_fast.py.

Works for both kernels (Gaussian and shifted power law); the kernel and the
sigma scaling exponent are read from the npz (older files without them are
taken as Gaussian with sigma*sqrt(N)).

Each slice shows the probability of instability against sigma*N^exponent and r,
with the mean critical r overlaid, plus a parabola fitted locally to the
mean r_c around its lowest grid point (--fit-half-width points either side),
which interpolates the minimum between grid points. All slices share axes and
colour scale so they can be flicked between.

Usage:
    python plot_slices.py SaveFiles/<run>/Critical_r.npz [--r-points 200]

Images are written to a "slices" folder next to the npz. A summary figure,
minimum_vs_N.png, is written next to the npz: for each N, the location
(sigma*N^exponent) and value (r_c) of the parabola's vertex, with the raw grid
minimum shown for comparison. Each of its axes can be set to linear or log
(the r_c panel defaults to log-log), e.g.

    python plot_slices.py <npz> --sigma-xscale log --r-yscale linear

The minimising sigma itself (grid minimum) is then fitted as sigma_min = A N^-beta (log-log),
with the local exponent between consecutive N to show whether beta is constant.
--beta-min-N drops small N from the fit, e.g.

    python plot_slices.py <npz> --beta-min-N 40

panels.pdf shows the heatmaps for --panel-N side by side. mean_r_c.pdf overlays the
mean r_c curve of every N against sigma sqrt(N), with a dotted line at --mean-line (0.47). reconstructed.pdf tests
P = 1 - exp(-N h(r, sigma N^beta)): h is measured at N_REF and used to predict N_TARGET
(--reconstruct N_REF N_TARGET, default 100 1000), with beta the fitted value unless
--reconstruct-beta is given.
"""

import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

import plotting_params as PP


def Instability_Probability(critical_r, r_values):
    """
    Fraction of graphs unstable at each r (unstable when r >= r_c).
    critical_r: (sigma_num, repeats); nan = solver failure (excluded),
    inf = stable over the whole range.
    Returns (len(r_values), sigma_num).
    """

    probability = np.full((len(r_values), critical_r.shape[0]), np.nan)

    for j, r_c in enumerate(critical_r):

        r_c = r_c[~np.isnan(r_c)]

        if len(r_c):
            probability[:, j] = np.mean(r_values[:, None] >= r_c[None, :], axis=1)

    return probability


def Fit_Parabola(x, y, y_err):
    """
    Weighted least-squares fit y = a x^2 + b x + c.

    Returns (coefficients, vertex_x, vertex_y, vertex_x_err, vertex_y_err).
    Vertex values are nan if the parabola does not open upwards.
    Uncertainties come from the fit covariance, scaled by the residuals,
    so they include any lack of fit to a parabola.
    """

    valid = np.isfinite(y) & np.isfinite(y_err) & (y_err > 0)
    x, y, y_err = x[valid], y[valid], y_err[valid]

    nan5 = (np.full(3, np.nan), np.nan, np.nan, np.nan, np.nan)

    if len(x) < 5:
        return nan5

    coefficients, covariance = np.polyfit(x, y, 2, w=1/y_err, cov=True)
    a, b, c = coefficients

    if a <= 0:
        return (coefficients,) + nan5[1:]

    x0 = -b / (2*a)
    y0 = c - b**2 / (4*a)

    # Linear error propagation through the vertex formulae
    grad_x0 = np.array([b / (2*a**2), -1 / (2*a), 0.0])
    grad_y0 = np.array([b**2 / (4*a**2), -b / (2*a), 1.0])

    x0_err = np.sqrt(grad_x0 @ covariance @ grad_x0)
    y0_err = np.sqrt(grad_y0 @ covariance @ grad_y0)

    return coefficients, x0, y0, x0_err, y0_err


def Fit_Power_Law(N, sigma, sigma_err=None):
    """
    Fit sigma = A N^(-beta), i.e. a straight line in log sigma against log N.

    Weighted by the relative error of sigma if given. Returns
    (beta, beta_err, A, A_err); errors are nan with fewer than 4 points.
    """

    valid = np.isfinite(sigma) & (sigma > 0)
    if sigma_err is not None:
        valid &= np.isfinite(sigma_err) & (sigma_err > 0)

    if valid.sum() < 2:
        return np.nan, np.nan, np.nan, np.nan

    x = np.log(N[valid])
    y = np.log(sigma[valid])
    w = None if sigma_err is None else sigma[valid]/sigma_err[valid]  # 1/error of log sigma

    if valid.sum() < 4:
        slope, intercept = np.polyfit(x, y, 1, w=w)
        return -slope, np.nan, np.exp(intercept), np.nan

    (slope, intercept), covariance = np.polyfit(x, y, 1, w=w, cov=True)
    errors = np.sqrt(np.diag(covariance))

    return -slope, errors[0], np.exp(intercept), np.exp(intercept)*errors[1]


def Local_Exponent(N, sigma, sigma_err=None):
    """
    beta between consecutive N: -d log sigma / d log N, plotted at the geometric mean of the pair.
    A constant local beta means a clean power law; a drift means beta is only effective.
    """

    valid = np.isfinite(sigma) & (sigma > 0)
    N, sigma = N[valid], sigma[valid]
    relative = np.zeros_like(sigma) if sigma_err is None else sigma_err[valid]/sigma

    log_N = np.log(N)
    log_sigma = np.log(sigma)

    beta = -np.diff(log_sigma)/np.diff(log_N)
    beta_err = np.sqrt(relative[1:]**2 + relative[:-1]**2)/np.diff(log_N)
    centres = np.sqrt(N[1:]*N[:-1])

    return centres, beta, beta_err


def Reconstruct(probability_ref, x_ref, N_ref, x_target, N_target, exponent, beta, repeats):
    """
    Predict the probability of instability at N_target from N_ref, assuming
        P(r, sigma, N) = 1 - exp(-N h(r, sigma N^beta)).

    h is read off the reference data, h = -ln(1 - P_ref)/N_ref, at u = sigma N_ref^beta,
    and evaluated at the target's u = sigma N_target^beta (linear interpolation in log u).
    x_ref, x_target are the grids in sigma N^exponent as stored. P_ref = 1 is capped at
    1 - 1/(2 repeats) so that h stays finite. Target cells outside the reference u range are nan.

    Returns (P_target, h_ref, u_ref).
    """

    # sigma N^beta from the stored sigma N^exponent
    u_ref = x_ref * N_ref**(beta - exponent)
    u_target = x_target * N_target**(beta - exponent)

    capped = np.minimum(probability_ref, 1 - 0.5/repeats)
    h_ref = -np.log(1 - capped)/N_ref

    h_target = np.full((h_ref.shape[0], len(u_target)), np.nan)
    inside = (u_target >= u_ref.min()) & (u_target <= u_ref.max())

    for k in range(h_ref.shape[0]):
        h_target[k, inside] = np.interp(np.log(u_target[inside]), np.log(u_ref), h_ref[k])

    return 1 - np.exp(-N_target*h_target), h_ref, u_ref


###################################################################
### Paper figure style (plotting_params.py)
###################################################################

MM = 1/25.4  # mm to inches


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


def Make_Row(ncols, sharey=True):
    """One row of ncols panels, each panel_width_mm wide and row_height_mm tall."""

    fig, axes = plt.subplots(
        1,
        ncols,
        figsize=(ncols*PP.panel_width_mm*MM, PP.row_height_mm*MM),
        sharey=sharey,
        squeeze=False,
        layout="constrained"
    )

    return fig, axes[0]


def Draw_Heatmap(ax, x, r_values, probability, cmap):

    return ax.pcolormesh(
        x,
        r_values,
        np.ma.masked_invalid(probability),
        cmap=cmap,
        vmin=0,
        vmax=1,
        shading="nearest",
        rasterized=PP.rasterise_heatmaps
    )


def Figure_Settings(run, figure):
    """Settings of one figure of one run from PP.plot_settings ("all" first, then the figure's own)."""

    settings = PP.plot_settings.get(run, {})

    return {**settings.get("all", {}), **settings.get(figure, {})}


def Apply_Axis_Settings(ax, settings):

    # Limits first, so that ticks outside the data range are still shown
    if settings.get("xlim") is not None:
        ax.set_xlim(*settings["xlim"])
    if settings.get("ylim") is not None:
        ax.set_ylim(*settings["ylim"])

    if settings.get("xticks") is not None:
        ax.set_xticks(settings["xticks"])
    if settings.get("yticks") is not None:
        ax.set_yticks(settings["yticks"])


def Save_Figure(fig, path):

    fig.savefig(path, bbox_inches="tight", dpi=PP.dpi)
    plt.close(fig)

    print("Saved", path)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("npz", help="Critical_r.npz saved by script_fast.py")
    parser.add_argument("--r-points", type=int, default=200,
                        help="Resolution of the r axis")
    parser.add_argument("--fit-half-width", type=int, default=3,
                        help="Grid points either side of the data minimum "
                             "used in the parabolic fit (at least 2)")

    scales = ["linear", "log"]
    parser.add_argument("--sigma-xscale", choices=scales, default="log",
                        help="N axis of the sigma*N^exponent minimum plot")
    parser.add_argument("--sigma-yscale", choices=scales, default="linear",
                        help="sigma*N^exponent axis of the minimum plot")
    parser.add_argument("--r-xscale", choices=scales, default="log",
                        help="N axis of the minimum r_c plot")
    parser.add_argument("--r-yscale", choices=scales, default="log",
                        help="r_c axis of the minimum r_c plot")
    parser.add_argument("--panel-N", type=int, nargs="+", default=[10, 100, 1000],
                        help="N shown side by side in panels.pdf (nearest N in the data is used)")
    parser.add_argument("--reconstruct", type=int, nargs=2, default=[100, 1000],
                        metavar=("N_REF", "N_TARGET"),
                        help="reconstructed.pdf predicts N_TARGET from h measured at N_REF "
                             "(nearest N in the data)")
    parser.add_argument("--reconstruct-beta", type=float, default=None,
                        help="beta used in h(r, sigma N^beta) (default: the fitted beta)")
    parser.add_argument("--mean-line", type=float, default=0.47,
                        help="sigma sqrt(N) of the dotted line in mean_r_c.pdf")
    parser.add_argument("--beta-min-N", type=int, default=0,
                        help="Only N >= this are used in the fit sigma_min = A N^-beta "
                             "(to drop small-N finite-size effects)")
    args = parser.parse_args()

    if args.fit_half_width < 2:
        parser.error("--fit-half-width must be at least 2 (5-point fit).")

    data = np.load(args.npz)

    node_nums = data["node_nums"]
    sigmas = data["sigmas"]
    critical_r = data["critical_r"]
    r_list = data["r_list"]
    repeats = int(data["repeats"])

    # Kernel and sigma scaling (defaults for files saved before these were stored)
    kernel = str(data["kernel"]) if "kernel" in data.files else ("power" if "power" in data.files else "gaussian")
    exponent = float(data["sigma_exponent"]) if "sigma_exponent" in data.files else 0.5

    if kernel == "gaussian":
        kernel_label = "Gaussian kernel"
    else:
        kernel_label = "Power-law kernel, power %g" % float(data["power"])

    sigma_label = r"$\sigma N^{%.3g}$" % exponent

    # r_c is exact per graph, so the probability can be drawn on a finer r grid
    r_values = np.linspace(r_list.min(), r_list.max(), args.r_points)

    scaled_sigmas = sigmas * (node_nums**exponent)[:, None]
    x_min, x_max = scaled_sigmas.min(), scaled_sigmas.max()

    outdir = os.path.join(os.path.dirname(os.path.abspath(args.npz)), "slices")
    os.makedirs(outdir, exist_ok=True)

    # Minimum of the mean r_c curve for each N: raw grid point and parabola vertex
    min_scaled_sigma = np.full(len(node_nums), np.nan)
    min_r_c = np.full(len(node_nums), np.nan)

    vertex_scaled_sigma = np.full(len(node_nums), np.nan)
    vertex_r_c = np.full(len(node_nums), np.nan)
    vertex_scaled_sigma_err = np.full(len(node_nums), np.nan)
    vertex_r_c_err = np.full(len(node_nums), np.nan)

    # Heatmap and mean r_c of each N, kept for the side-by-side panel figure
    panel_data = []

    for i, N in enumerate(node_nums):

        x = scaled_sigmas[i]
        probability = Instability_Probability(critical_r[i], r_values)

        fig, ax = plt.subplots(figsize=(8, 6))

        mesh = ax.pcolormesh(
            x,
            r_values,
            probability,
            cmap="RdYlGn_r",
            vmin=0,
            vmax=1,
            shading="nearest"
        )

        # Mean critical r over graphs with a crossing inside the range
        finite = np.where(np.isfinite(critical_r[i]), critical_r[i], np.nan)
        mean_r_c = np.nanmean(finite, axis=1)
        std_r_c = np.nanstd(finite, axis=1)

        coefficients = np.full(3, np.nan)
        window = slice(0, 0)

        if np.any(np.isfinite(mean_r_c)):
            k = np.nanargmin(mean_r_c)
            min_scaled_sigma[i] = x[k]
            min_r_c[i] = mean_r_c[k]

            # Window of grid points around the data minimum, shifted inwards
            # (not shrunk) if the minimum is near the edge of the sigma range
            width = 2*args.fit_half_width + 1
            start = min(max(k - args.fit_half_width, 0), max(len(x) - width, 0))
            window = slice(start, start + width)

            # Parabola weighted by the standard error of each mean
            count = np.sum(np.isfinite(finite), axis=1)
            sem_r_c = std_r_c / np.sqrt(np.maximum(count, 1))

            (
                coefficients,
                vertex_scaled_sigma[i],
                vertex_r_c[i],
                vertex_scaled_sigma_err[i],
                vertex_r_c_err[i]
            ) = Fit_Parabola(x[window], mean_r_c[window], sem_r_c[window])

            # Only trust the vertex if it lies inside the fitted window
            if not (x[window][0] <= vertex_scaled_sigma[i] <= x[window][-1]):
                print(f"N={N}: fitted minimum lies outside the fit window; discarded")
                vertex_scaled_sigma[i] = vertex_r_c[i] = np.nan
                vertex_scaled_sigma_err[i] = vertex_r_c_err[i] = np.nan

        panel_data.append((x, probability, mean_r_c, std_r_c))

        ax.errorbar(
            x,
            mean_r_c,
            yerr=std_r_c,
            color="black",
            marker="o",
            markersize=3,
            capsize=2,
            lw=1,
            label=r"mean $r_c$ $\pm$ std"
        )

        if np.all(np.isfinite(coefficients)):
            x_fine = np.linspace(x[window][0], x[window][-1], 100)
            ax.plot(
                x_fine,
                np.polyval(coefficients, x_fine),
                color="tab:blue",
                lw=2,
                ls="--",
                label=f"parabolic fit ({len(x[window])} points)"
            )

        if np.isfinite(vertex_r_c[i]):
            ax.plot(
                vertex_scaled_sigma[i],
                vertex_r_c[i],
                marker="*",
                markersize=12,
                color="tab:blue",
                markeredgecolor="white",
                ls="none",
                label="fit minimum"
            )

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(r_values[0], r_values[-1])

        ax.set_xlabel(sigma_label)
        ax.set_ylabel("r")
        ax.set_title(f"{kernel_label}: N = {N}  ({repeats} repeats)")
        ax.legend(loc="lower right")

        cbar = fig.colorbar(mesh, ax=ax)
        cbar.set_label("Probability of instability")

        fig.tight_layout()

        path = os.path.join(outdir, "N_%04d.png" % N)
        fig.savefig(path, dpi=150)
        plt.close(fig)

        print("Saved", path)

    # ---------------------------------------------------------
    # Side-by-side heatmaps for chosen N (for the paper figure)
    # ---------------------------------------------------------

    # Nearest N in the data to each requested N (on a log scale), without repeats
    panel_indices = []
    for target in args.panel_N:
        index = int(np.argmin(np.abs(np.log(node_nums) - np.log(target))))
        if index not in panel_indices:
            panel_indices.append(index)

    # Paper figures follow plotting_params.py; no axis labels (added later)
    Apply_Style()

    # Per-run tuning (ticks, limits) is looked up by the save folder name
    run = os.path.basename(os.path.dirname(os.path.abspath(args.npz)))

    fig, axes = Make_Row(len(panel_indices))

    for ax, i in zip(axes, panel_indices):

        x, probability, mean_r_c, std_r_c = panel_data[i]

        mesh = Draw_Heatmap(ax, x, r_values, probability, PP.heatmap_cmap)

        ax.errorbar(
            x,
            mean_r_c,
            yerr=std_r_c,
            color=PP.mean_colour,
            marker="o",
            markersize=PP.mean_marker_size,
            capsize=PP.mean_cap_size,
            lw=PP.mean_line_width
        )

        ax.set_xlim(x.min(), x.max())
        ax.set_ylim(r_values[0], r_values[-1])
        ax.set_title(f"N={node_nums[i]}", fontsize=PP.font_size)

        Apply_Axis_Settings(ax, Figure_Settings(run, "panels"))

    fig.colorbar(mesh, ax=list(axes))

    Save_Figure(fig, os.path.join(os.path.dirname(os.path.abspath(args.npz)), "panels.pdf"))

    # ---------------------------------------------------------
    # Mean r_c curves of every N overlaid, against sigma sqrt(N)
    # ---------------------------------------------------------

    fig, ax = plt.subplots(figsize=(PP.single_width_mm*MM, PP.single_height_mm*MM), layout="constrained")

    colours = plt.get_cmap(PP.curve_cmap)(np.linspace(*PP.curve_cmap_range, len(node_nums)))

    for i, N in enumerate(node_nums):
        ax.plot(sigmas[i]*np.sqrt(N), panel_data[i][2], color=colours[i],
                marker="o", markersize=PP.curve_marker_size, lw=PP.curve_line_width, label=f"N={N}")

    ax.axvline(args.mean_line, color=PP.mean_line_colour, ls=PP.mean_line_style,
               lw=PP.mean_line_width_vertical)

    settings = Figure_Settings(run, "mean_r_c")
    Apply_Axis_Settings(ax, settings)

    ncol = settings.get("legend_ncol", PP.legend_columns)

    if PP.legend_outside:
        ax.legend(fontsize=PP.legend_font_size, frameon=False, ncol=ncol,
                  loc="center left", bbox_to_anchor=(1.0, 0.5))
    else:
        ax.legend(fontsize=PP.legend_font_size, frameon=False, ncol=ncol)

    Save_Figure(fig, os.path.join(os.path.dirname(os.path.abspath(args.npz)), "mean_r_c.pdf"))

    # ---------------------------------------------------------
    # Minimum of the mean r_c curve against N
    # ---------------------------------------------------------

    print(
        f"\n     N   grid sigma*N^{exponent:.2f}   grid r_c"
        f"   fit sigma*N^{exponent:.2f}          fit r_c"
    )
    for row in zip(
        node_nums, min_scaled_sigma, min_r_c,
        vertex_scaled_sigma, vertex_scaled_sigma_err,
        vertex_r_c, vertex_r_c_err
    ):
        N, xs, rc, vx, vx_err, vr, vr_err = row
        print(
            f"{N:6d}   {xs:18.4f}   {rc:8.5f}"
            f"   {vx:8.4f} +/- {vx_err:6.4f}   {vr:8.5f} +/- {vr_err:7.5f}"
        )

    # ---------------------------------------------------------
    # Scaling of the minimising sigma: sigma_min = A N^-beta
    # ---------------------------------------------------------

    # Undo the scaling used for the grid, so sigma_min is the raw kernel width
    scale = node_nums**exponent
    grid_sigma_min = min_scaled_sigma/scale
    vertex_sigma_min = vertex_scaled_sigma/scale
    vertex_sigma_min_err = vertex_scaled_sigma_err/scale

    # Uncertainty of a grid minimum: half the grid step at that point
    grid_sigma_min_err = np.full(len(node_nums), np.nan)
    for i in range(len(node_nums)):
        if np.isfinite(grid_sigma_min[i]):
            k = np.argmin(np.abs(sigmas[i] - grid_sigma_min[i]))
            grid_sigma_min_err[i] = np.gradient(sigmas[i])[k]/2

    used = node_nums >= args.beta_min_N

    # The fit uses the grid minima (unweighted; errors from the scatter about the line)
    beta, beta_err, A, A_err = Fit_Power_Law(node_nums[used], grid_sigma_min[used])
    vertex_beta, vertex_beta_err, vertex_A, vertex_A_err = Fit_Power_Law(
        node_nums[used], vertex_sigma_min[used], vertex_sigma_min_err[used])

    centres, local_beta, local_beta_err = Local_Exponent(node_nums, grid_sigma_min, grid_sigma_min_err)

    print(f"\nsigma_min = A N^-beta, fitted for N >= {args.beta_min_N}:")
    print(f"  grid minima (used): beta = {beta:.4f} +/- {beta_err:.4f}, A = {A:.4f} +/- {A_err:.4f}")
    print(f"  parabola vertices:  beta = {vertex_beta:.4f} +/- {vertex_beta_err:.4f}, "
          f"A = {vertex_A:.4f} +/- {vertex_A_err:.4f}")
    print("  local beta between consecutive N (grid minima, errors from half the grid step):")
    for centre, value, error in zip(centres, local_beta, local_beta_err):
        print(f"    N ~ {centre:7.1f}: {value:.4f} +/- {error:.4f}")

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    ax_sigma, ax_r = axes[0]
    ax_beta, ax_local = axes[1]

    ax_sigma.plot(
        node_nums,
        min_scaled_sigma,
        marker="o",
        markerfacecolor="none",
        color="grey",
        ls="none",
        label="grid minimum"
    )
    ax_sigma.errorbar(
        node_nums,
        vertex_scaled_sigma,
        yerr=vertex_scaled_sigma_err,
        marker="o",
        color="black",
        capsize=2,
        label="parabola vertex"
    )
    ax_sigma.legend()
    ax_sigma.set_xscale(args.sigma_xscale)
    ax_sigma.set_yscale(args.sigma_yscale)
    ax_sigma.set_xlabel("N")
    ax_sigma.set_ylabel(sigma_label + r" at minimum of mean $r_c$")
    ax_sigma.set_title(r"Location of minimum")
    ax_sigma.grid(alpha=0.3, which="both")

    ax_r.plot(
        node_nums,
        min_r_c,
        marker="o",
        markerfacecolor="none",
        color="grey",
        ls="none",
        label="grid minimum"
    )
    ax_r.errorbar(
        node_nums,
        vertex_r_c,
        yerr=vertex_r_c_err,
        marker="o",
        color="black",
        capsize=2,
        label="parabola vertex"
    )
    ax_r.legend()
    ax_r.set_xscale(args.r_xscale)
    ax_r.set_yscale(args.r_yscale)

    # r_c spans a small range, so show plain numbers rather than 1.9x10^0
    for axis in (ax_r.xaxis, ax_r.yaxis):
        axis.set_major_formatter(ScalarFormatter())
        axis.set_minor_formatter(ScalarFormatter())
    ax_r.set_xlabel("N")
    ax_r.set_ylabel(r"minimum mean $r_c$")
    ax_r.set_title(r"Value of minimum")
    ax_r.grid(alpha=0.3, which="both")

    # sigma_min against N on log-log axes, with the power-law fit to the grid minima
    ax_beta.plot(
        node_nums,
        vertex_sigma_min,
        marker="o",
        markerfacecolor="none",
        color="grey",
        ls="none",
        label="parabola vertex (not fitted)"
    )
    ax_beta.errorbar(
        node_nums,
        grid_sigma_min,
        yerr=grid_sigma_min_err,
        marker="o",
        color="black",
        ls="none",
        capsize=2,
        label=r"grid minimum ($\pm$ half step)"
    )

    if np.isfinite(beta):
        N_fine = np.geomspace(node_nums[used].min(), node_nums[used].max(), 100)
        ax_beta.plot(
            N_fine,
            A*N_fine**(-beta),
            color="tab:red",
            ls="--",
            label=(rf"fit to grid minima: $\beta$ = {beta:.3f} $\pm$ {beta_err:.3f}" + "\n" +
                   rf"     $A$ = {A:.3f} $\pm$ {A_err:.3f}")
        )

    ax_beta.set_xscale("log")
    ax_beta.set_yscale("log")
    ax_beta.set_xlabel("N")
    ax_beta.set_ylabel(r"$\sigma_{min}$ (minimises mean $r_c$)")
    ax_beta.set_title(r"Scaling of the minimising $\sigma$: $\sigma_{min} = A N^{-\beta}$")
    ax_beta.legend()
    ax_beta.grid(alpha=0.3, which="both")

    # Local exponent: flat if sigma_min is a clean power law
    ax_local.errorbar(
        centres,
        local_beta,
        yerr=local_beta_err,
        marker="o",
        color="black",
        capsize=2,
        label=r"local $\beta$ (grid minima)"
    )

    if np.isfinite(beta):
        ax_local.axhline(beta, color="tab:red", ls="--", label=rf"global fit {beta:.3f}")

    ax_local.axhline(0.5, color="grey", ls=":", label=r"$\beta$ = 1/2")
    ax_local.axhline(2/3, color="grey", ls="-.", label=r"$\beta$ = 2/3")
    ax_local.set_xscale("log")
    ax_local.set_xlabel("N")
    ax_local.set_ylabel(r"$-d\log\sigma_{min}/d\log N$")
    ax_local.set_title(r"Local exponent (drift means $\beta$ is only effective)")
    ax_local.legend(fontsize=8)
    ax_local.grid(alpha=0.3, which="both")

    fig.suptitle(f"{kernel_label}: minimum of mean $r_c$ over " + sigma_label + f"  ({repeats} repeats)")
    fig.tight_layout()

    path = os.path.join(os.path.dirname(os.path.abspath(args.npz)), "minimum_vs_N.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)

    print("Saved", path)

    # ---------------------------------------------------------
    # Reconstruction: P = 1 - exp(-N h(r, sigma N^beta)), h from N_ref applied to N_target
    # ---------------------------------------------------------

    i_ref, i_target = [int(np.argmin(np.abs(np.log(node_nums) - np.log(n)))) for n in args.reconstruct]

    reconstruct_beta = args.reconstruct_beta if args.reconstruct_beta is not None else beta
    if not np.isfinite(reconstruct_beta):
        reconstruct_beta = exponent

    N_ref, N_target = node_nums[i_ref], node_nums[i_target]
    probability_ref = panel_data[i_ref][1]
    probability_target = panel_data[i_target][1]

    predicted, h_ref, u_ref = Reconstruct(
        probability_ref, scaled_sigmas[i_ref], N_ref,
        scaled_sigmas[i_target], N_target, exponent, reconstruct_beta, repeats)

    error = np.abs(predicted - probability_target)
    covered = np.mean(np.isfinite(predicted))

    print(f"\nReconstruction of N={N_target} from h at N={N_ref}, beta = {reconstruct_beta:.4f}:")
    print(f"  cells inside the reference sigma N^beta range: {100*covered:.0f}%")
    print(f"  mean |P_predicted - P_measured| = {np.nanmean(error):.4f}, max = {np.nanmax(error):.4f}")

    cmap = plt.get_cmap(PP.heatmap_cmap).copy()
    cmap.set_bad(PP.missing_colour)  # outside the reference range

    fig, axes = Make_Row(3)

    panels = [
        (scaled_sigmas[i_ref], probability_ref, f"N={N_ref}"),
        (scaled_sigmas[i_target], probability_target, f"N={N_target}"),
        (scaled_sigmas[i_target], predicted, f"N={N_target} (reconstructed)"),
    ]

    for ax, (x, probability, title) in zip(axes, panels):

        mesh = Draw_Heatmap(ax, x, r_values, probability, cmap)

        ax.set_xlim(x.min(), x.max())
        ax.set_ylim(r_values[0], r_values[-1])
        ax.set_title(title, fontsize=PP.font_size)

        Apply_Axis_Settings(ax, Figure_Settings(run, "reconstructed"))

    fig.colorbar(mesh, ax=list(axes))

    Save_Figure(fig, os.path.join(os.path.dirname(os.path.abspath(args.npz)), "reconstructed.pdf"))


if __name__ == "__main__":
    main()
