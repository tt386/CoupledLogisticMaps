###################################################################
### Figure settings (paper pdfs: panels, reconstructed, mean_r_c)
###################################################################

# Matched to Research_Alessio/Fittings/Fittings_Paper/Git_Repo/parameters.py,
# so figures drop into the same document at the same scale

font_family = "Arial"
font_size = 10

# One panel is panel_width_mm wide; a three-panel row is three of these
# (360 mm, spanning the page like the human-population figures there)
panel_width_mm = 160/3
fig_height_mm = 160/3#80*1.5

# Height of a single row of panels (as the gamma-profile figure there: 0.6 of the full height)
row_height_mm = 0.6*fig_height_mm

# Single-panel figures (mean_r_c.pdf)
single_width_mm = panel_width_mm
single_height_mm = 0.6*fig_height_mm

tick_width = 2
dpi = 300

# Text stays editable (TrueType) in the pdf
pdf_fonttype = 42


###################################################################
### Heatmaps
###################################################################

heatmap_cmap = "RdYlGn_r"      # Probability of instability, 0 (green) to 1 (red)
missing_colour = "lightgrey"   # Cells outside the reference range in reconstructed.pdf
rasterise_heatmaps = True      # Heatmaps as images at dpi, lines and text stay vector


###################################################################
### Curves
###################################################################

# Mean r_c with std error bars on the heatmaps
mean_colour = "black"
mean_marker_size = 3
mean_line_width = 1
mean_cap_size = 2

# Overlaid mean r_c curves (mean_r_c.pdf), coloured by N
curve_cmap = "viridis"
curve_cmap_range = (0, 0.9)   # Part of the colour map used (avoids the pale yellow end)
curve_marker_size = 3
curve_line_width = 1.5

mean_line_style = ":"        # Vertical line at --mean-line
mean_line_colour = "black"
mean_line_width_vertical = 1.5

legend_font_size = font_size
legend_outside = True        # Legend to the right of the axes in mean_r_c.pdf
legend_columns = 1           # Columns of the mean_r_c.pdf legend (per-plot setting: legend_ncol)


###################################################################
### Settings for each plot
###################################################################

# Keyed by the run's save folder name, then by figure ("panels", "reconstructed", "mean_r_c").
# "all" applies to every figure of that run; a figure's own entry overrides it.
# Recognised keys:
#   xticks, yticks: tick positions (None or missing: matplotlib's choice)
#   xlim, ylim:     axis limits as (low, high) (missing: the data range)
#   legend_ncol:    columns of the legend (mean_r_c only; default legend_columns)
plot_settings = {

    "Gaussian_N_10-1000_nums_11_sigmas_20_0.01-1.00_r_1.80-2.00_rsearch_2.00_repeats_1000": {
        "all": dict(
            xticks=[0.0, 0.5, 1.0],
            yticks=[1.8, 1.9, 2.0],
        ),
        "mean_r_c": dict(
            legend_ncol=2,  # 11 values of N do not fit in one column at this height
        ),
    },

}
