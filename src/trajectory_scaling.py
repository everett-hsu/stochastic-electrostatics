import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from experiment_io import save_csv

from lattice_random_walk import random_walk
from walk_on_spheres import walk_on_spheres

figures_dir = Path(__file__).resolve().parent.parent / "figures"
figures_dir.mkdir(exist_ok=True)

L = 1.0
N = 1000
seed = 459
np.random.seed(seed)


# Lattice random walk

resolutions = [(16, 12), (40, 30),
               (80, 60), (160, 120)]

h_values = []
mean_steps = []
se_steps = []

for nx, ny in resolutions:

    steps = np.zeros(N)

    for k in range(N):
        voltage, steps[k] = random_walk(
            nx // 2, ny // 2,
            return_steps=True, nx=nx, ny=ny)

    h = L / nx

    h_values.append(h)
    mean_steps.append(np.mean(steps))
    se_steps.append(np.std(steps, ddof=1) / np.sqrt(N))

    print("h:", h, "Average steps:", np.mean(steps))


# Walk on Spheres

epsilon_values = [1e-2, 1e-3, 1e-4,
                  1e-5, 1e-6, 1e-7, 1e-8]

mean_jumps = []
se_jumps = []

for epsilon in epsilon_values:

    steps = np.zeros(N)

    for k in range(N):
        voltage, steps[k] = walk_on_spheres(
            0.5, 0.375,
            return_steps=True, epsilon=epsilon)

    mean_jumps.append(np.mean(steps))
    se_jumps.append(np.std(steps, ddof=1) / np.sqrt(N))

    print("Epsilon:", epsilon,
          "Average jumps:", np.mean(steps))


# Lattice scaling figure

h_values = np.array(h_values)
mean_steps = np.array(mean_steps)

p, b = np.polyfit(np.log(h_values),
                  np.log(mean_steps), 1)

print("Lattice scaling exponent:", p)

save_csv("lattice_trajectory_scaling.csv",
         ["nx", "ny", "h", "N", "seed", "mean_steps", "SE_steps", "fit_exponent"],
         [(nx, ny, h, N, seed, mean, se, p)
          for (nx, ny), h, mean, se in zip(resolutions, h_values, mean_steps, se_steps)])

reference = mean_steps[0] * (h_values / h_values[0])**(-2)

plt.figure(figsize=(7, 5))
plt.loglog(h_values, mean_steps, "o-", label="Measured")
plt.loglog(h_values, reference, "--", label=r"$h^{-2}$")

plt.xlabel("Grid spacing h")
plt.ylabel("Average steps")
plt.title("Lattice Random Walk Scaling")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()

plt.savefig(figures_dir / "lattice_trajectory_scaling.png",
            dpi=300)


# Walk on Spheres scaling figure

epsilon_values = np.array(epsilon_values)
mean_jumps = np.array(mean_jumps)

log_epsilon = np.log10(1 / epsilon_values)

m, b = np.polyfit(log_epsilon, mean_jumps, 1)

print("WoS scaling slope:", m)
print("WoS intercept:", b)

save_csv("wos_trajectory_scaling.csv",
         ["epsilon", "N", "seed", "mean_jumps", "SE_jumps", "fit_slope", "fit_intercept"],
         [(epsilon, N, seed, mean, se, m, b)
          for epsilon, mean, se in zip(epsilon_values, mean_jumps, se_jumps)])

reference = m * log_epsilon + b

plt.figure(figsize=(7, 5))
plt.semilogx(epsilon_values, mean_jumps, "o-", label="Measured")
plt.semilogx(epsilon_values, reference, "--", label="Logarithmic fit")

plt.xlabel("Stopping tolerance")
plt.ylabel("Average jumps")
plt.title("Walk on Spheres Trajectory Scaling")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()

plt.savefig(figures_dir / "wos_trajectory_scaling.png",
            dpi=300)

plt.show()
