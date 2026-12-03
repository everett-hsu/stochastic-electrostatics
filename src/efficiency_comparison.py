import numpy as np
import time
import matplotlib.pyplot as plt
from pathlib import Path
from experiment_io import save_csv

from lattice_random_walk import random_walk
from walk_on_spheres import walk_on_spheres
from finite_difference import solve_finite_difference, exact_potential

figures_dir = Path(__file__).resolve().parent.parent / "figures"
figures_dir.mkdir(exist_ok=True)

L = 1.0
H = 0.75

nx = 40
ny = 30
N = 10000
seed = 458
np.random.seed(seed)

V_exact = exact_potential(L / 2, H / 2)


# Finite Difference

start = time.perf_counter()

x, y, V = solve_finite_difference(nx, ny)

time_fd = time.perf_counter() - start
V_fd = V[ny // 2, nx // 2]

print("Finite Difference")
print("Estimated potential:", V_fd)
print("Absolute error:", abs(V_fd - V_exact))
print("Execution time:", time_fd)


# Lattice Random Walk

start = time.perf_counter()

results = np.zeros(N)
steps = np.zeros(N)

for k in range(N):
    results[k], steps[k] = random_walk(
        nx // 2, ny // 2, return_steps=True, nx=nx, ny=ny)

time_lrw = time.perf_counter() - start
steps_lrw = np.mean(steps)

V_lrw = np.mean(results)
SE_lrw = np.std(results, ddof=1) / np.sqrt(N)

print("\nLattice Random Walk")
print("Estimated potential:", V_lrw)
print("Absolute error:", abs(V_lrw - V_exact))
print("Standard error:", SE_lrw)
print("Execution time:", time_lrw)
print("Time per trajectory:", time_lrw / N)
print("Average steps:", steps_lrw)


# Walk on Spheres

start = time.perf_counter()

results = np.zeros(N)
steps = np.zeros(N)

for k in range(N):
    results[k], steps[k] = walk_on_spheres(
        L / 2, H / 2, return_steps=True, epsilon=1e-4)

time_wos = time.perf_counter() - start
steps_wos = np.mean(steps)

V_wos = np.mean(results)
SE_wos = np.std(results, ddof=1) / np.sqrt(N)

print("\nWalk on Spheres")
print("Estimated potential:", V_wos)
print("Absolute error:", abs(V_wos - V_exact))
print("Standard error:", SE_wos)
print("Execution time:", time_wos)
print("Time per trajectory:", time_wos / N)
print("Average jumps:", steps_wos)


save_csv("efficiency_comparison.csv",
         ["method", "seed", "nx", "ny", "h", "epsilon", "N",
          "potential_V", "exact_V", "absolute_error_V", "SE_V",
          "runtime_s", "seconds_per_trajectory", "mean_steps"],
         [("FD", "", nx, ny, L / nx, "", "", V_fd, V_exact,
           abs(V_fd - V_exact), "", time_fd, "", ""),
          ("LRW", seed, nx, ny, L / nx, "", N, V_lrw, V_exact,
           abs(V_lrw - V_exact), SE_lrw, time_lrw, time_lrw / N, steps_lrw),
          ("WoS", seed, "", "", "", 1e-4, N, V_wos, V_exact,
           abs(V_wos - V_exact), SE_wos, time_wos, time_wos / N, steps_wos)])


# Runtime comparison figure

plt.figure(figsize=(7, 5))

plt.bar(["Finite Difference", "Lattice", "WoS"],
        [time_fd, time_lrw, time_wos])

plt.yscale("log")
plt.ylabel("Execution time (s)")
plt.title("Computational Runtime Comparison")
plt.tight_layout()

plt.savefig(figures_dir / "runtime_comparison.png", dpi=300)


# Trajectory length comparison figure

plt.figure(figsize=(7, 5))

plt.bar(["Lattice", "WoS"],
        [steps_lrw, steps_wos])

plt.ylabel("Average steps per trajectory")
plt.title("Trajectory Length Comparison")
plt.tight_layout()

plt.savefig(figures_dir / "trajectory_length_comparison.png",
            dpi=300)

plt.show()
