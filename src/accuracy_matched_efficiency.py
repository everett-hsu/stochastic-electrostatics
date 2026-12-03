import numpy as np
import matplotlib.pyplot as plt
import time
from pathlib import Path

from lattice_random_walk import random_walk
from walk_on_spheres import walk_on_spheres
from finite_difference import solve_finite_difference, exact_potential

figures_dir = Path(__file__).resolve().parent.parent / "figures"
figures_dir.mkdir(exist_ok=True)

np.random.seed(462)

V_exact = exact_potential(0.5, 0.375)

targets = np.array([0.01, 0.005, 0.002])
N_pilot = 10000

# Systematic biases

x, y, V = solve_finite_difference(40, 30)

bias_lrw = V[15, 20] - V_exact
bias_wos = 1.440402e-5  # From termination_bias.py


def sample(solver, x, y, N):

    results = np.zeros(N)

    for k in range(N):
        results[k] = solver(x, y)

    return results


def efficiency_experiment(solver, x, y, bias):

    # Estimate terminal voltage variance

    pilot = sample(solver, x, y, N_pilot)
    variance = np.var(pilot, ddof=1)

    runtimes = []

    for target in targets:

        N = int(np.ceil(variance / (target**2 - bias**2)))

        start = time.perf_counter()

        results = sample(solver, x, y, N)

        elapsed = time.perf_counter() - start

        SE = np.std(results, ddof=1) / np.sqrt(N)
        RMSE = np.sqrt(bias**2 + SE**2)

        runtimes.append(elapsed)

        print(f"Target RMSE: {target:.4f}  "
              f"N: {N}  "
              f"Estimated RMSE: {RMSE:.6f}  "
              f"Time: {elapsed:.4f} s")

    return np.array(runtimes)


# Run experiments

print("Lattice Random Walk")

times_lrw = efficiency_experiment(
    random_walk, 20, 15, bias_lrw)

print("\nWalk on Spheres")

times_wos = efficiency_experiment(
    walk_on_spheres, 0.5, 0.375, bias_wos)

print("\nSpeedup factors:", times_lrw / times_wos)


# Plot and export

plt.figure(figsize=(7, 5))

plt.loglog(targets, times_lrw, "o-",
           label="Lattice Random Walk")

plt.loglog(targets, times_wos, "s-",
           label="Walk on Spheres")

plt.xlabel("Target RMSE (V)")
plt.ylabel("Execution time (s)")
plt.title("Accuracy-Matched Computational Efficiency")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()

plt.savefig(figures_dir / "accuracy_matched_efficiency.png",
            dpi=300)

plt.show()