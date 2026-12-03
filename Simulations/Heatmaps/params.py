import numpy as np


###################################################################
### Kernel
###################################################################

kernel = "gaussian"  # "gaussian": K = exp(-d^2/(2 sigma^2))     "power": K = 1/(1 + d/sigma)^power
power = 0.5          # Exponent of the shifted power law (only used if kernel = "power")


###################################################################
### Graphs
###################################################################

repeats = 1000  # Graphs generated per (N, sigma)

# node_nums = np.arange(10, 101, 10)  # Node numbers from 10 to 100 in steps of 10
node_nums = np.logspace(1, 3, 11, base=10, dtype=int)  # Node numbers from 10 to 1000 in logspace


###################################################################
### Sigma band
###################################################################

# For each N, sigma runs from sigma_low/N^sigma_exponent to sigma_high/N^sigma_exponent
sigma_low = 0.4#0.01#0.4
sigma_high = 0.6#1#6#0.8#0.55
sigma_exponent = 0.5     # 1/2 is the natural scaling for the Gaussian; the power law suggested ~2/3
sigma_num = 20
sigma_spacing = "linear"  # "linear" or "log" spacing of the sigma grid


###################################################################
### r
###################################################################

r_list = np.linspace(1.8, 2, 20)  # r grid used to build the probability plot

# Top of the critical r search. Graphs still stable here are stored as inf.
# The power law can have r_c above 2 away from the minimum, so it may need more (e.g. 2.3)
r_search_high = 2.0
