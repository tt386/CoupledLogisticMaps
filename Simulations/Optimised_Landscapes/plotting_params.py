###################################################################
### Figure settings (paper pdfs)
###################################################################

# Matched to Heatmaps/plotting_params.py, so figures drop into the same document at the same scale

font_family = "Arial"
font_size = 10

# Total width of the pdf: the widest Heatmaps figure (panels.pdf / reconstructed.pdf),
# a row of three panels of 160/3 mm each
fig_width_mm = 160

tick_width = 2
dpi = 300

# Text stays editable (TrueType) in the pdf
pdf_fonttype = 42


###################################################################
### Distributions to plot
###################################################################

plot_N = [2, 3, 4, 5, 6,7,8,9,10,11,12]  # Landscapes shown side by side, in this order
plot_seed = 0             # Seed of the optimisation to show for each N
columns = None            # Panels per row (None: all in one row); extra panels wrap to new rows

window = 3                # Each panel shows [-window, window]^2 (units of sigma)
ticks = [-3, 0, 3]

centre_on_core = True     # Translate each landscape so its core is at the origin
align = True              # Then rotate about the origin so the furthest node lies on +x
                          # (the optimum is translation and rotation invariant, so these only aid comparison)

show_title = True         # "N=..." above each panel
show_r_c = False          # Add the optimised r_c to the title


###################################################################
### Nodes
###################################################################

stack_radius = 0.1        # Nodes closer than this count as stacked (units of sigma)
                          # The core is the largest stack (ties: the one containing node 0)

core_colour = "C3"
satellite_colour = "C0"
marker_size = 20          # Scatter marker area (pt^2)

label_core_count = True   # Write the number of stacked core nodes beside the core when > 1
core_label_offset = 0.3   # Offset of that label from the origin (units of sigma)

draw_sigma_circles = True # Circle of radius sigma around each node
circle_colour = "grey"
circle_alpha = 0.5
circle_line_width = 0.75


###################################################################
### Critical r against N (r_c_vs_N.pdf)
###################################################################

# Uses every N_<N>_seed_<seed>.npz in the run folder, not just plot_N.
# Sized as the single-panel Heatmaps figure (mean_r_c.pdf)
r_width_mm = 160/3
r_height_mm = 0.6*160/3

r_colour = "black"            # Best r_c over seeds for each N
r_marker_size = 3
r_line_width = 1.5

r_seed_colour = "grey"        # Every seed (drawn only when there is more than one)
r_seed_marker_size = 2

r_reference = 2.0             # Horizontal reference line (r_c of a single node); None to omit
r_reference_style = ":"
r_reference_colour = "black"
r_reference_line_width = 1

r_xticks = None               # Tick positions (None: matplotlib's choice)
r_yticks = None
r_xscale = "linear"           # "linear" or "log"


###################################################################
### Combined figure (combined.pdf)
###################################################################

# Row of square landscape panels (unlabelled axes) above a full-width r_c plot,
# fig_width_mm wide. Each panel shows the best seed of its N, and each N on the
# r_c axis sits directly below its panel. Curve and reference-line styles, and
# r_yticks, are shared with r_c_vs_N.pdf above
combo_N = None            # N values to include (None: every N in the run folder)

combo_left_mm = 10        # Room for the r_c tick labels
combo_right_mm = 1
combo_top_mm = 1
combo_bottom_mm = 6       # Room for the N tick labels
combo_panel_gap_mm = 1.5  # Between neighbouring panels
combo_row_gap_mm = 3      # Between the panel row and the r_c plot
combo_r_height_mm = 35    # Height of the r_c plot

combo_show_title = False  # "N=..." above each panel (the r_c axis already labels N)
combo_marker_size = 8     # Node marker area in the small panels (pt^2)
combo_label_font_size = 7 # Stack counts in the small panels
