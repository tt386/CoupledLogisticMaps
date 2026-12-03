#!/usr/bin/env bash
# Copy the paper figures from the simulation save folders into RawFigs.
#
#   Fig1a.pdf  Heatmaps, completed Gaussian run: panels.pdf
#   Fig1b.pdf  Heatmaps, completed Gaussian run: reconstructed.pdf
#   Fig2.pdf   Optimised_Landscapes, expel distance 3: combined.pdf
#
# Run from anywhere: bash collect_figures.sh
# Regenerate the pdfs first (plot_slices.py / plotting.py) if their data has changed.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIM_DIR="$ROOT_DIR/Simulations"
OUT_DIR="$ROOT_DIR/RawFigs"

HEATMAP_RUN="$SIM_DIR/Heatmaps/SaveFiles/Gaussian_N_10-1000_nums_11_sigmas_20_0.01-1.00_r_1.80-2.00_rsearch_2.00_repeats_1000"
LANDSCAPE_RUN="$SIM_DIR/Optimised_Landscapes/SaveFiles/Gaussian_sigma_1.00_pop_100_gens_500_p_1-1e-03_lf_0.900_jump_0.010-6.0_init_5.0_rsearch_1.50-2.10_special_eject_10.0_sat_2.0_expel_3e+00"

# source  destination name
FIGURES=(
    "$HEATMAP_RUN/panels.pdf"          Fig1a.pdf
    "$HEATMAP_RUN/reconstructed.pdf"   Fig1b.pdf
    "$LANDSCAPE_RUN/combined.pdf"      Fig2.pdf
)

mkdir -p "$OUT_DIR"

# Check every source exists before copying any, so RawFigs is never half updated
missing=0
for ((i = 0; i < ${#FIGURES[@]}; i += 2)); do
    if [[ ! -f "${FIGURES[i]}" ]]; then
        echo "Missing: ${FIGURES[i]}" >&2
        missing=1
    fi
done
if ((missing)); then
    echo "Nothing copied." >&2
    exit 1
fi

for ((i = 0; i < ${#FIGURES[@]}; i += 2)); do
    cp "${FIGURES[i]}" "$OUT_DIR/${FIGURES[i+1]}"
    echo "${FIGURES[i+1]}  <-  ${FIGURES[i]#"$ROOT_DIR/"}"
done
