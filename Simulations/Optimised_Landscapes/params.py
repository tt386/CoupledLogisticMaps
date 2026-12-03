import numpy as np


###################################################################
### Kernel
###################################################################

kernel = "gaussian"  # "gaussian": K = exp(-d^2/(2 sigma^2))     "power":       K = 1/(1 + d/sigma)^power
                  # "cauchy":   K = 1/(1 + (d/sigma)^power)    "exponential": K = exp(-d/sigma)
power_list = [1]  # np.logspace(-1, 2, 4)   Exponents looped over (only used by "power" and "cauchy")
sigma = 1         # Kernel length scale; all lengths below are in units of sigma


###################################################################
### Landscapes
###################################################################

N_list = [1,2,3,4,5,6,7,8,9,10,11,12]          # Node numbers to optimise
seeds = [0]#np.arange(4)  # One independent optimisation per seed


###################################################################
### Optimiser
###################################################################

solution_num = 100     # Landscapes per generation (elite + mutants)
max_generations = 500  # Cutoff

p_start = 1            # Initial perturbation size (std of the Gaussian step, in units of sigma)
min_p = 1e-3           # Perturbation below which we assume the ideal solution has been reached
learning_factor = 0.9  # Multiplies p after a generation with no improvement

prob_large_jump = 0.01 # Per-node probability of a large jump instead of a Gaussian step
large_jump_size = 6    # Large jumps are uniform on [0, large_jump_size]

init_box = 5           # Initial nodes uniform on [-init_box, init_box]^2 (units of sigma)


###################################################################
### Special solutions
###################################################################

# Use existing insight on what an optimal distribution may look like, since a
# node or set of nodes may need to tunnel from one side to the other.
SPECIAL_SOLUTIONS = True

eject_box = 10         # "Eject" moves a node to uniform on [-eject_box, eject_box]^2 (units of sigma)
satellite_radius = 2   # Core-satellite: satellites evenly spaced on a circle of this radius (units of sigma)
expel_distance = 10#1e6   # Expelled-core-satellite: expelled nodes evenly spaced on a circle of this radius
                       # (units of sigma). Gaussian/exponential coupling is exactly 0 here; a power law
                       # with exponent p still couples at ~expel_distance^-p


###################################################################
### Critical r search
###################################################################

r_lo = 1.5    # Initial lower bracket (stepped down by 0.25 until stable)
r_hi = 2.1    # Top of the search. Landscapes still stable here are stored as inf
r_floor = 1.0 # Lowest r the lower bracket may reach


###################################################################
### Output
###################################################################

core_radius = 0.1  # Nodes within this distance of the origin count as core (units of sigma)
show_plots = False  # Figures are always saved; also show them interactively if True
