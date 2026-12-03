import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from experiment_io import save_csv

from walk_on_spheres import jump, distance_to_boundary, boundary_voltage
from finite_difference import exact_potential

figures_dir = Path(__file__).resolve().parent.parent / "figures"
figures_dir.mkdir(exist_ok=True)

seed = 461
np.random.seed(seed)

N = 10000

epsilon_values = np.array([1e-2, 1e-3, 1e-4,
                           1e-5, 1e-6, 1e-7, 1e-8])

bias_values = []
standard_errors = []


def termination_error(x, y, epsilon):

    while distance_to_boundary(x, y) > epsilon:
        x, y = jump(x, y)

    projected = boundary_voltage(x, y)
    exact = exact_potential(x, y)

    return projected - exact


# Measure termination bias

for epsilon in epsilon_values:

    errors = np.zeros(N)

    for k in range(N):
        errors[k] = termination_error(
            0.5, 0.375, epsilon)

    bias = np.mean(errors)
    SE = np.std(errors, ddof=1) / np.sqrt(N)

    bias_values.append(bias)
    standard_errors.append(SE)

    print(f"Epsilon: {epsilon:.0e}  "
          f"Bias: {bias:.6e}  SE: {SE:.6e}")


# Plot and export

bias_values = np.array(bias_values)
standard_errors = np.array(standard_errors)

save_csv("wos_termination_bias.csv",
         ["epsilon", "N", "seed", "bias_V", "SE_V"],
         zip(epsilon_values, [N] * len(epsilon_values),
             [seed] * len(epsilon_values), bias_values, standard_errors))

plt.figure(figsize=(7, 5))

plt.errorbar(epsilon_values, bias_values,
             yerr=1.96 * standard_errors,
             fmt="o-", capsize=4,
             label="Bias with 95% CI")

plt.axhline(0, color="black", linestyle="--")

plt.xscale("log")
plt.yscale("symlog", linthresh=1e-9)

plt.xlabel("Stopping tolerance")
plt.ylabel("Signed termination bias (V)")
plt.title("Walk on Spheres Termination Bias")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()

plt.savefig(figures_dir / "wos_termination_bias.png",
            dpi=300)

plt.show()
