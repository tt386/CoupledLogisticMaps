import os

# Matrices here are small, so multithreaded BLAS is pure overhead.
# Must be set before numpy is imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
np.random.seed(0)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.optimize import least_squares, brentq

import params

import time
starttime = time.time()


def Kernel(distance, sigma):
    """
    Migration kernel chosen in params.py:
        gaussian: K = exp(-d^2 / (2 sigma^2))
        power:    K = 1 / (1 + d/sigma)^power
    """

    if params.kernel == "gaussian":
        return np.exp(-distance**2 / (2 * sigma**2))

    if params.kernel == "power":
        return 1 / (1 + distance/sigma)**params.power

    raise ValueError(f"Unknown kernel: {params.kernel}")


def Generate_RGG_Periodic(node_num, sigma):
    """
    Vectorised periodic RGG on the unit square, with the kernel from params.py.

    Returns the row-stochastic T = D^-1 K, and the symmetric matrix
    S = D^-1/2 K D^-1/2 (similar to T), used for fast eigenvalues.
    """

    positions = np.random.uniform(0, 1, size=(node_num, 2))

    delta = np.abs(positions[:, None, :] - positions[None, :, :])
    delta = np.minimum(delta, 1 - delta)

    distance = np.sqrt(np.sum(delta**2, axis=-1))

    K = Kernel(distance, sigma)
    c = K.sum(axis=1)

    T = K / c[:, None]
    S = K / np.sqrt(np.outer(c, c))

    return T, S, positions


def Calculate_Steady_State(T, r, n0=None, tol=1e-10, max_iter=50):
    """
    Solve n = (1+r) m - r m^2, m = n T, by Newton's method.
    Falls back to least_squares if Newton does not converge.
    """

    node_num = T.shape[0]
    identity = np.eye(node_num)

    if n0 is None:
        n0 = np.ones(node_num)

    def equations(n):
        m = n @ T
        return (1+r)*m - r*m**2 - n

    def jacobian(n):
        # dF_j/dn_i = T_ij d_j, so J[j, i] = (T diag(d))^T
        m = n @ T
        return (T * (1+r-2*r*m)[None, :]).T - identity

    n = n0.copy()

    for _ in range(max_iter):

        F = equations(n)

        if not np.all(np.isfinite(F)):
            break

        if np.linalg.norm(F) < tol:
            if np.all(n > 0):
                return n
            break

        try:
            n = n - np.linalg.solve(jacobian(n), F)
        except np.linalg.LinAlgError:
            break

    # Fallback: bounded least squares from the original initial guess
    result = least_squares(
        equations,
        n0,
        jac=jacobian,
        bounds=(1e-12, np.inf),
        xtol=1e-12,
        ftol=1e-12,
        gtol=1e-12,
        max_nfev=1000
    )

    if not result.success or np.linalg.norm(equations(result.x)) > 1e-8:
        return None

    return result.x


def Spectral_Radius(ns, T, S, r):
    """
    Spectral radius of J = T diag(d), d = 1 + r - 2 r m.

    If all d share a sign, J is similar to the symmetric matrix
    sign(d) * diag(|d|)^1/2 S diag(|d|)^1/2, so eigvalsh can be used.
    """

    m = ns @ T
    d = 1 + r - 2*r*m

    if np.all(d < 0) or np.all(d > 0):
        a = np.sqrt(np.abs(d))
        B = np.sign(d[0]) * S * np.outer(a, a)
        eigenvalues = np.linalg.eigvalsh(B)
        return max(abs(eigenvalues[0]), abs(eigenvalues[-1]))

    eigenvalues = np.linalg.eigvals(T * d[None, :])
    return np.max(np.abs(eigenvalues))


def Find_Critical_r(T, S, r_lo=1.5, r_hi=2.0, r_floor=1.0, xtol=1e-8):
    """
    Critical r at which the steady state loses stability (spectral radius = 1).

    Assumes a single crossing: stable below r_c, unstable above.
    Returns (r_c, status) with status in {"ok", "stable_at_r_hi", "failed"};
    r_c is inf if still stable at r_hi, and nan on failure.
    """

    # Known steady states, used to warm-start Newton from the nearest r
    known = {}

    def nearest_state(r):
        if not known:
            return None
        r_near = min(known, key=lambda rk: abs(rk - r))
        return known[r_near]

    def margin(r):
        ns = Calculate_Steady_State(T, r, nearest_state(r))

        if ns is None:
            raise RuntimeError(f"Steady-state solver failed at r={r}")

        known[r] = ns

        return Spectral_Radius(ns, T, S, r) - 1

    try:
        f_hi = margin(r_hi)

        if f_hi < 0:
            return np.inf, "stable_at_r_hi"

        # Move the lower bracket down until it is stable
        f_lo = margin(r_lo)

        while f_lo >= 0 and r_lo > r_floor:
            r_hi, r_lo = r_lo, max(r_floor, r_lo - 0.25)
            f_lo = margin(r_lo)

        if f_lo >= 0:
            return np.nan, "failed"

        r_c = brentq(margin, r_lo, r_hi, xtol=xtol)

    except RuntimeError as error:
        print(error)
        return np.nan, "failed"

    return r_c, "ok"


###################################################################
### Parameters
###################################################################

# All parameters are set in params.py
repeats = params.repeats
node_nums = params.node_nums
sigma_num = params.sigma_num
r_list = params.r_list


def Sigma_Grid(N):
    # sigma from sigma_low/N^exponent to sigma_high/N^exponent
    low = params.sigma_low / N**params.sigma_exponent
    high = params.sigma_high / N**params.sigma_exponent

    if params.sigma_spacing == "log":
        return np.geomspace(low, high, sigma_num)

    return np.linspace(low, high, sigma_num)


# Kernel label for the save folder, e.g. Gaussian or Power2.00
if params.kernel == "gaussian":
    kernel_name = "Gaussian"
else:
    kernel_name = "Power%0.2f" % params.power

# One subfolder per run, named by its parameters. The sigma band is given as
# sigma*N^exponent (exponent written out unless it is 1/2, and "log" added for log spacing);
# plots from plot_slices.py are written alongside the npz
sigma_name = "sigmas_%d_%0.2f-%0.2f" % (sigma_num, params.sigma_low, params.sigma_high)

if params.sigma_exponent != 0.5:
    sigma_name += "_exp_%0.2f" % params.sigma_exponent

if params.sigma_spacing == "log":
    sigma_name += "_log"

savedirname = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "SaveFiles",
    "%s_N_%d-%d_nums_%d_%s_r_%0.2f-%0.2f_rsearch_%0.2f_repeats_%d" % (
        kernel_name,
        min(node_nums), max(node_nums), len(node_nums),
        sigma_name,
        min(r_list), max(r_list), params.r_search_high, repeats
    )
)

os.makedirs(savedirname, exist_ok=True)

####################################################################
### Main Process
####################################################################

# One critical r per (N, sigma, repeat); each graph is generated once
Critical_r = np.full((len(node_nums), sigma_num, repeats), np.nan)
Sigmas = np.zeros((len(node_nums), sigma_num))
failures = 0
stable_at_r_hi = 0

for i, N in enumerate(node_nums):
    sigma_list = Sigma_Grid(N)
    Sigmas[i] = sigma_list

    for j, sigma in enumerate(sigma_list):

        for rep in range(repeats):

            T, S, positions = Generate_RGG_Periodic(N, sigma)

            r_c, status = Find_Critical_r(T, S, r_hi=params.r_search_high)

            Critical_r[i, j, rep] = r_c

            if status == "failed":
                failures += 1
            elif status == "stable_at_r_hi":
                stable_at_r_hi += 1

        valid = Critical_r[i, j][np.isfinite(Critical_r[i, j])]

        print(
            "Node Num:", N,
            "Sigma:", sigma,
            "mean r_c:", np.mean(valid) if len(valid) else np.nan,
            "valid repeats:", len(valid),
            flush=True
        )

    # Save after every N so partial runs are usable
    np.savez(
        os.path.join(savedirname, "Critical_r.npz"),
        node_nums=node_nums[:i + 1],
        sigmas=Sigmas[:i + 1],
        critical_r=Critical_r[:i + 1],
        r_list=r_list,
        repeats=repeats,
        kernel=params.kernel,
        power=params.power,
        sigma_exponent=params.sigma_exponent,
        r_search_high=params.r_search_high
    )

endtime = time.time()
print("Time taken:", endtime-starttime)
print("Solver failures:", failures, "| Stable at r_search_high:", stable_at_r_hi)

####################################################################
### Probability of instability on the r grid
####################################################################

# A graph is unstable at r if r >= r_c. Graphs stable at r_max (r_c = inf)
# count as stable everywhere on the grid; solver failures (nan) are excluded.
# As before, scan down from r_max and stop once the probability reaches zero.

Data_N = []
Data_Sigma = []
Data_r = []
Data_Stability = []

for i, N in enumerate(node_nums):
    for j, sigma in enumerate(Sigmas[i]):

        r_c = Critical_r[i, j]
        r_c = r_c[~np.isnan(r_c)]

        for r in reversed(r_list):

            unstable_probability = np.mean(r >= r_c) if len(r_c) else 0.0

            Data_N.append(N)
            Data_Sigma.append(sigma)
            Data_r.append(r)
            Data_Stability.append(unstable_probability)

            if unstable_probability == 0:
                break


fig = plt.figure(figsize=(11, 8))
ax = fig.add_subplot(111, projection='3d')

Data_N = np.asarray(Data_N)
Data_Sigma = np.asarray(Data_Sigma)
Data_r = np.asarray(Data_r)
Data_Stability = np.asarray(Data_Stability)

scatter = ax.scatter(
    Data_N,
    Data_Sigma * Data_N**params.sigma_exponent,
    Data_r,
    c=Data_Stability,
    cmap='RdYlGn',
    s=30,
    marker='s'
)

ax.set_xlabel('N')
ax.set_ylabel(r'$\sigma N^{%.3g}$' % params.sigma_exponent)
ax.set_zlabel('r')

cbar = fig.colorbar(scatter, ax=ax, pad=0.1)
cbar.set_label('Probability of Instability')

ax.set_title(kernel_name + " kernel")

plt.tight_layout()
plt.savefig(os.path.join(savedirname, "probability_3d.png"), dpi=120)
plt.close(fig)
