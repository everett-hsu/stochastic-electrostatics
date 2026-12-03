import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from experiment_io import save_csv

from lattice_random_walk import random_walk
from walk_on_spheres import walk_on_spheres

figures_dir = Path(__file__).resolve().parent.parent / "figures"
figures_dir.mkdir(exist_ok=True)

seed = 460
np.random.seed(seed)

N_values = np.array([100, 250, 500, 1000, 2500, 5000])
trials = 30


def sampling_experiment(solver, x, y):

    estimates = np.zeros((trials, len(N_values)))

    for t in range(trials):

        results = np.zeros(N_values[-1])

        for k in range(len(results)):
            results[k] = solver(x, y)

        for i, N in enumerate(N_values):
            estimates[t, i] = np.mean(results[:N])

    return estimates


# Run experiments

print("Running lattice experiment...")
est_lrw = sampling_experiment(random_walk, 20, 15)
sd_lrw = np.std(est_lrw, axis=0, ddof=1)

print("Running WoS experiment...")
est_wos = sampling_experiment(walk_on_spheres, 0.5, 0.375)
sd_wos = np.std(est_wos, axis=0, ddof=1)


# Calculate scaling exponents

p_lrw, b = np.polyfit(np.log(N_values), np.log(sd_lrw), 1)
p_wos, b = np.polyfit(np.log(N_values), np.log(sd_wos), 1)

print("Lattice exponent:", p_lrw)
print("WoS exponent:", p_wos)

for i, N in enumerate(N_values):
    print("N:", N, "LRW SD:", sd_lrw[i], "WoS SD:", sd_wos[i])


save_csv("sampling_convergence.csv",
         ["N", "trials", "seed", "LRW_SD_V", "WoS_SD_V", "LRW_exponent", "WoS_exponent"],
         [(N, trials, seed, lrw, wos, p_lrw, p_wos)
          for N, lrw, wos in zip(N_values, sd_lrw, sd_wos)])

save_csv("sampling_trials.csv",
         ["trial", "N", "seed", "LRW_estimate_V", "WoS_estimate_V"],
         [(t + 1, N, seed, est_lrw[t, i], est_wos[t, i])
          for t in range(trials) for i, N in enumerate(N_values)])


# Theoretical reference

reference = sd_lrw[0] * (N_values / N_values[0])**(-0.5)


# Plot and export

plt.figure(figsize=(7, 5))

plt.loglog(N_values, sd_lrw, "o-", label="Lattice Random Walk")
plt.loglog(N_values, sd_wos, "s-", label="Walk on Spheres")
plt.loglog(N_values, reference, "--", label=r"$N^{-1/2}$ reference")

plt.xlabel("Number of trajectories N")
plt.ylabel("Standard deviation of estimates (V)")
plt.title("Monte Carlo Sampling Convergence")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()

plt.savefig(figures_dir / "sampling_convergence.png", dpi=300)
plt.show()
