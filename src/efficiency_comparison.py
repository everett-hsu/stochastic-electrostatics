import numpy as np
import time
import matplotlib.pyplot as plt
from pathlib import Path

figures_dir = Path(__file__).resolve().parent.parent / "figures"
figures_dir.mkdir(exist_ok=True)

from lattice_random_walk import random_walk
from walk_on_spheres import walk_on_spheres
from finite_difference import solve_finite_difference, exact_potential


L = 1.0
H = 0.75

nx = 40
ny = 30

N = 10000

V_exact = exact_potential(L / 2, H / 2)

#print(V_exact)

start = time.perf_counter()

x, y, V = solve_finite_difference(nx, ny)

elapsed = time.perf_counter() - start

V_fd = V[ny // 2, nx // 2]
error = abs(V_fd - V_exact)

print("Finite Difference")
print("Estimated potential:", V_fd)
print("Absolute error:", error)
print("Execution time:", elapsed)

start = time.perf_counter()

results = np.zeros(N)
steps = np.zeros(N)

for k in range(N):
    results[k], steps[k] = random_walk(
        nx // 2, ny // 2, return_steps=True)

elapsed = time.perf_counter() - start

V_lrw = np.mean(results)
SE = np.std(results, ddof=1) / np.sqrt(N)
error = abs(V_lrw - V_exact)

print("\nLattice Random Walk")
print("Estimated potential:", V_lrw)
print("Absolute error:", error)
print("Standard error:", SE)
print("Execution time:", elapsed)
print("Time per trajectory:", elapsed / N)
print("Average steps:", np.mean(steps))
start = time.perf_counter()

results = np.zeros(N)
steps = np.zeros(N)

for k in range(N):
    results[k], steps[k] = walk_on_spheres(
        L / 2, H / 2, return_steps=True)

elapsed = time.perf_counter() - start

V_wos = np.mean(results)
SE = np.std(results, ddof=1) / np.sqrt(N)
error = abs(V_wos - V_exact)

print("\nWalk on Spheres")
print("Estimated potential:", V_wos)
print("Absolute error:", error)
print("Standard error:", SE)
print("Execution time:", elapsed)
print("Time per trajectory:", elapsed / N)
print("Average jumps:", np.mean(steps))