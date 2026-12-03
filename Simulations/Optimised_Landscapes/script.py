# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 13:18:05 2026

@author: thoma
"""

import os

import numpy as np

import copy

from scipy.optimize import least_squares, brentq
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

import params


###################################################################
### Parameters
###################################################################

# All parameters are set in params.py
sigma = params.sigma
solution_num = params.solution_num
SPECIAL_SOLUTIONS = params.SPECIAL_SOLUTIONS


def Kernel(distance, sigma, power):
    """
    Migration kernel chosen in params.py:
        gaussian: K = exp(-d^2 / (2 sigma^2))
        power:    K = 1 / (1 + d/sigma)^power
    """

    kernel = params.kernel

    if kernel == "gaussian":
        return np.exp(-distance**2 / (2 * sigma**2))

    if kernel == "power":
        return 1 / (1 + distance/sigma)**power


    if kernel == "cauchy":
        return 1/(1+(distance/sigma)**power)


    if kernel == "exponential":
        return np.exp(-distance/sigma)

    raise ValueError(f"Unknown kernel: {kernel}")


def Generate_RGG_Periodic(solution, sigma, power):
    """
    Vectorised periodic RGG on the unit square, with the kernel from params.py.

    Returns the row-stochastic T = D^-1 K, and the symmetric matrix
    S = D^-1/2 K D^-1/2 (similar to T), used for fast eigenvalues.
    """
    """
    positions = np.random.uniform(0, 1, size=(node_num, 2))

    delta = np.abs(positions[:, None, :] - positions[None, :, :])
    delta = np.minimum(delta, 1 - delta)
    """

    d = np.zeros(shape=(len(solution),len(solution)))

    for i in range(len(solution)):
        for j in range(i,len(solution)):
            d[i][j] = d[j][i] = np.sqrt( (solution[i][0] - solution[j][0])**2 +
                                         (solution[i][1] - solution[j][1])**2)


    distance = d

    K = Kernel(distance, sigma, power)
    c = K.sum(axis=1)

    T = K / c[:, None]
    S = K / np.sqrt(np.outer(c, c))

    return T, S#, positions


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


def Find_Critical_r(T, S, r_lo=params.r_lo, r_hi=params.r_hi, r_floor=params.r_floor, xtol=1e-8):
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


def Fixed_Layouts(N, sigma):
    """
    Expelled - Core - Satellite layouts, added once to the initial population.

    For expelled_num from 0 to N and core_num from 0 to N - expelled_num:
    expelled nodes are kicked out to expel_distance, each in its own direction,
    in case their inclusion stabilises the system; core_num nodes sit at the
    origin and the rest are evenly spaced on the satellite circle.

    These do not depend on the current best and the best r_c can only fall,
    so evaluating them once is equivalent to re-evaluating every generation.
    """

    layouts = []

    for expelled_num in range(N+1):

        for core_num in range(N-expelled_num+1):
            satellite_num = N - expelled_num - core_num

            solution = []

            for i in range(core_num):
                solution.append([0,0])

            for i in range(satellite_num):
                angle =  i * 2*np.pi / satellite_num
                solution.append([params.satellite_radius*sigma * np.cos(angle),
                                 params.satellite_radius*sigma * np.sin(angle)])

            for i in range(expelled_num):
                angle =  i * 2*np.pi / expelled_num
                solution.append([params.expel_distance*sigma * np.cos(angle),
                                 params.expel_distance*sigma * np.sin(angle)])

            layouts.append(np.asarray(solution, dtype=float))

    return layouts


def Best_Index(Crit_r_list):
    """
    Index of the lowest critical r. Failed evaluations (nan) are treated as
    inf so they can never be selected (np.argmin would pick a nan).
    """
    crit_r = np.asarray(Crit_r_list, dtype=float)
    crit_r[np.isnan(crit_r)] = np.inf

    return np.argmin(crit_r), crit_r


def plot_solution(solution, sigma,r,N):

    solution = np.asarray(solution)

    fig, ax = plt.subplots()

    ax.scatter(solution[:, 0], solution[:, 1], zorder=2,alpha = 0.5)

    for x, y in solution:
        circle = Circle((x, y), sigma, fill=False, edgecolor='red', alpha=0.5)
        ax.add_patch(circle)

    plt.title(r"$r=%0.6f, N = %d$"%(r,N))

    ax.set_aspect('equal')

    return fig


def Kernel_Name(power):
    # Kernel label for the save folder, e.g. Gaussian, Power2.00, Cauchy2.00
    if params.kernel == "gaussian":
        return "Gaussian"
    if params.kernel == "exponential":
        return "Exponential"
    return "%s%0.2f" % (params.kernel.capitalize(), power)


def Save_Dir_Name(power):
    """
    One subfolder per optimiser configuration, named by its parameters;
    N and seed go in the file names inside it. Lengths are in units of sigma.
    """
    name = "%s_sigma_%0.2f_pop_%d_gens_%d_p_%0.2g-%0.0e_lf_%0.3f_jump_%0.3f-%0.1f_init_%0.1f_rsearch_%0.2f-%0.2f" % (
        Kernel_Name(power),
        params.sigma,
        params.solution_num,
        params.max_generations,
        params.p_start, params.min_p,
        params.learning_factor,
        params.prob_large_jump, params.large_jump_size,
        params.init_box,
        params.r_lo, params.r_hi
    )

    if params.SPECIAL_SOLUTIONS:
        name += "_special_eject_%0.1f_sat_%0.1f_expel_%0.0e" % (
            params.eject_box, params.satellite_radius, params.expel_distance)

    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "SaveFiles", name)


####################################################################
### Main Process
####################################################################

for power in params.power_list:

    savedirname = Save_Dir_Name(power)
    os.makedirs(savedirname, exist_ok=True)

    # Summary over all (N, seed). Best solutions are nan-padded to max(N) nodes;
    # node k of the (N, seed) landscape is best_solutions[i, j, k] for k < N
    N_list = np.asarray(params.N_list)
    seed_list = np.asarray(params.seeds)
    max_N = int(np.max(N_list))

    Best_r = np.full((len(N_list), len(seed_list)), np.nan)
    Core_count = np.zeros((len(N_list), len(seed_list)), dtype=int)
    Core_mask = np.zeros((len(N_list), len(seed_list), max_N), dtype=bool)
    Best_solutions = np.full((len(N_list), len(seed_list), max_N, 2), np.nan)

    for i_N, N in enumerate(N_list):

        for i_seed, seed in enumerate(seed_list):
            np.random.seed(seed)
        
            p = params.p_start
        
        
            solutions = []
            
            #Initial solution vector
            for i in range(solution_num):
                solution = []
                solution.append([0,0])
                for j in range(1,N):
                    solution.append([np.random.uniform(-params.init_box*sigma,params.init_box*sigma),
                                     np.random.uniform(-params.init_box*sigma,params.init_box*sigma)])
                    
                solutions.append(solution)

            #Special solutions: fixed layouts, evaluated once here only
            if SPECIAL_SOLUTIONS:
                solutions += Fixed_Layouts(N, sigma)

            #Evaluate each
            Crit_r_list = []
            for solution in solutions:
                
                T ,S = Generate_RGG_Periodic(solution, sigma, power)
                Crit_r_list.append(Find_Critical_r(T, S)[0])
                
            
            
            print(Crit_r_list)
            
            #Identify best solution
            min_r_index, Crit_r_list = Best_Index(Crit_r_list)
            best_solution = np.asarray(copy.deepcopy(solutions[min_r_index]))
            best_solution_current = copy.deepcopy(best_solution)
            
            
            min_r_list = [Crit_r_list[min_r_index]]
            
            g = 0
            while p > params.min_p and g < params.max_generations:
                ###########################################################################
                ## Output
                ###########################################################################
                g+=1
                print("Generation:",g)
                print("perturbations =",p)
                print("Min r:",min_r_list[-1])
                
                ###########################################################################
                ## Perturbation
                ###########################################################################
                solutions = []
                solutions.append(np.asarray(best_solution))
                
                for i in range(1,solution_num):
                    solution = copy.deepcopy(best_solution)
                    
                    for node in range(1,len(solution)):
                        theta = np.random.uniform(0,2*np.pi)
                        
                        if np.random.uniform(0,1) > params.prob_large_jump:
                            perturbation = np.random.normal(0,p)
                            
                        else:
                            perturbation = np.random.uniform(0,params.large_jump_size*params.sigma)
                        
                        solution[node][0] += np.cos(theta) * perturbation
                        solution[node][1] += np.sin(theta) * perturbation
                
                    solutions.append(solution)
                    
                
                ###########################################################################
                ## Special Examples 
                ###########################################################################  
                if SPECIAL_SOLUTIONS:
                    # Special options: Draw nodes in (needs at least two nodes)
                    if N > 1:
                        solution = np.asarray(copy.deepcopy(best_solution))

                        # Identify the node whose nearest neighbour is furthest away
                        distances = np.linalg.norm(solution[:, None, :] - solution[None, :, :], axis=2)
                        np.fill_diagonal(distances, np.inf)
                        idx = np.argmax(np.min(distances, axis=1))

                        # Move that node to the mean position of all other nodes
                        solution[idx] = np.mean(np.delete(solution, idx, axis=0), axis=0)

                        solutions.append(solution)
                            
                        
                    # Special options: eject random node
                    
                    for i in range(N):
                        solution = np.asarray(copy.deepcopy(best_solution))
                    
                        solution[i] = [np.random.uniform(-params.eject_box*sigma,params.eject_box*sigma),
                                       np.random.uniform(-params.eject_box*sigma,params.eject_box*sigma)]
                        
                        solutions.append(solution)


                ###########################################################################    
                ## Evaluate each
                ###########################################################################
                Crit_r_list = []
                for solution in solutions:
                    
                    T ,S = Generate_RGG_Periodic(solution, sigma, power)
                    Crit_r_list.append(Find_Critical_r(T, S)[0])
                    
                #Identify best solution
                min_r_index, Crit_r_list = Best_Index(Crit_r_list)
                best_solution_current = np.asarray(copy.deepcopy(solutions[min_r_index]))
                
                min_r_list.append(Crit_r_list[min_r_index])
                
                #Identify if the current best solution is the same as the previous
                if np.array_equal(best_solution,best_solution_current):#best_solution_current == best_solution:
                    p *= params.learning_factor
                else:
                    best_solution = best_solution_current
                    
            
            #Count number in core
            core_mask = np.linalg.norm(best_solution, axis=1) < params.core_radius*sigma
            count = np.sum(core_mask)

            Best_r[i_N, i_seed] = min_r_list[-1]
            Core_count[i_N, i_seed] = count
            Core_mask[i_N, i_seed, :N] = core_mask
            Best_solutions[i_N, i_seed, :N] = best_solution

            print("N= %d best solution:"%N,best_solution)

            ###########################################################################
            ## Save
            ###########################################################################
            filename = os.path.join(savedirname, "N_%d_seed_%d" % (N, seed))

            np.savez(
                filename + ".npz",
                best_solution=best_solution,
                min_r_list=np.asarray(min_r_list),
                core_count=count,
                core_mask=core_mask,
                best_r=min_r_list[-1],
                final_p=p,
                generations=g,
                N=N,
                seed=seed,
                kernel=params.kernel,
                power=power,
                sigma=sigma
            )

            fig, ax = plt.subplots()
            ax.plot(np.arange(len(min_r_list)),min_r_list)
            ax.set_xlabel("Generation")
            ax.set_ylabel(r"Min $r_c$")
            fig.savefig(filename + "_convergence.png", dpi=120)

            fig = plot_solution(best_solution, sigma,min_r_list[-1],N)
            fig.savefig(filename + "_solution.png", dpi=120)

            if params.show_plots:
                plt.show()
            else:
                plt.close("all")

            np.savez(
                os.path.join(savedirname, "Summary.npz"),
                N_list=N_list,
                seeds=seed_list,
                best_r=Best_r,
                core_count=Core_count,
                core_mask=Core_mask,
                best_solutions=Best_solutions,
                completed=~np.isnan(Best_solutions[:, :, 0, 0]),
                kernel=params.kernel,
                power=power,
                sigma=sigma
            )

    if len(N_list) > 1:
        fig = plt.figure()
        for i_seed in range(len(seed_list)):
            plt.scatter(N_list, Core_count[:, i_seed], color="C0")
        plt.plot(N_list, 0.5*N_list)
        plt.xlabel("N")
        plt.ylabel("Core count")
        fig.savefig(os.path.join(savedirname, "Core_count.png"), dpi=120)

        if params.show_plots:
            plt.show()
        else:
            plt.close("all")
