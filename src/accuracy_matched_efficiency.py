import numpy as np
import matplotlib.pyplot as plt
import time
import csv
from pathlib import Path
from experiment_io import save_csv, RESULTS_DIR

from lattice_random_walk import random_walk
from walk_on_spheres import walk_on_spheres
from finite_difference import solve_finite_difference, exact_potential

figures_dir = Path(__file__).resolve().parent.parent / "figures"
figures_dir.mkdir(exist_ok=True)

seed = 462
np.random.seed(seed)

V_exact = exact_potential(0.5, 0.375)

targets = np.array([0.01, 0.005, 0.002])
N_pilot = 10000

# Systematic biases

x, y, V = solve_finite_difference(40, 30)

bias_lrw = V[15, 20] - V_exact
epsilon = 1e-4
bias_path = RESULTS_DIR / "wos_termination_bias.csv"
if not bias_path.exists():
    raise FileNotFoundError("Run termination_bias.py first to generate the bias CSV.")

with bias_path.open(newline="", encoding="utf-8") as file:
    matches = [row for row in csv.DictReader(file)
               if float(row["epsilon"]) == epsilon]

if len(matches) != 1:
    raise ValueError("Expected one termination-bias row for epsilon=1e-4.")

bias_wos = float(matches[0]["bias_V"])
bias_se_wos = float(matches[0]["SE_V"])
rows = []


def sample(solver, x, y, N):

    results = np.zeros(N)

    for k in range(N):
        results[k] = solver(x, y)

    return results


def efficiency_experiment(method, solver, x, y, bias, bias_se):

    # Estimate terminal voltage variance

    start = time.perf_counter()
    pilot = sample(solver, x, y, N_pilot)
    pilot_time = time.perf_counter() - start
    variance = np.var(pilot, ddof=1)

    print(f"Pilot time: {pilot_time:.4f} s")
    runtimes = []

    for target in targets:

        if target <= abs(bias):
            raise ValueError("Target RMSE must exceed the magnitude of systematic bias.")
        N = int(np.ceil(variance / (target**2 - bias**2)))

        start = time.perf_counter()

        results = sample(solver, x, y, N)

        elapsed = time.perf_counter() - start

        SE = np.std(results, ddof=1) / np.sqrt(N)
        RMSE = np.sqrt(bias**2 + SE**2)

        runtimes.append(elapsed)
        rows.append((method, seed, 0.025 if method == "LRW" else "",
                     epsilon if method == "WoS" else "", target, bias, bias_se,
                     N_pilot, variance, pilot_time, N, np.mean(results),
                     SE, RMSE, elapsed))

        print(f"Target RMSE: {target:.4f}  "
              f"N: {N}  "
              f"Estimated RMSE: {RMSE:.6f}  "
              f"Time: {elapsed:.4f} s")

    return np.array(runtimes)


# Run experiments

print("Lattice Random Walk")

times_lrw = efficiency_experiment(
    "LRW", random_walk, 20, 15, bias_lrw, 0.0)

print("\nWalk on Spheres")

times_wos = efficiency_experiment(
    "WoS", walk_on_spheres, 0.5, 0.375, bias_wos, bias_se_wos)

print("\nSpeedup factors:", times_lrw / times_wos)


save_csv("accuracy_matched_efficiency.csv",
         ["method", "seed", "h", "epsilon", "target_RMSE_V", "bias_V", "bias_SE_V",
          "pilot_N", "pilot_variance_V2", "pilot_runtime_s", "N", "estimate_V",
          "SE_V", "estimated_RMSE_V", "runtime_s"], rows)

save_csv("accuracy_matched_speedups.csv",
         ["target_RMSE_V", "LRW_runtime_s", "WoS_runtime_s", "LRW_over_WoS"],
         zip(targets, times_lrw, times_wos, times_lrw / times_wos))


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
