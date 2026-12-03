
from pathlib import Path
from experiment_io import save_csv

import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import spsolve


# Physical parameters
L = 1.0
H = 0.75
V0 = 1.0


def solve_finite_difference(nx, ny):
    """Solve Laplace's equation on a rectangular grid."""

    h = L / nx
    if not np.isclose(h, H / ny):
        raise ValueError("Grid spacings must be equal.")

    x = np.linspace(0, L, nx + 1)
    y = np.linspace(0, H, ny + 1)

    # Apply boundary conditions
    V = np.zeros((ny + 1, nx + 1))
    V[-1, :] = V0 * np.sin(np.pi * x / L)

    # Number of interior unknowns
    mx, my = nx - 1, ny - 1

    # Five-point Laplacian
    Tx = diags(
        [-np.ones(mx - 1), 4 * np.ones(mx), -np.ones(mx - 1)],
        [-1, 0, 1],
        format="csr"
    )

    Ty = diags(
        [-np.ones(my - 1), -np.ones(my - 1)],
        [-1, 1],
        shape=(my, my),
        format="csr"
    )

    A = kron(eye(my), Tx) + kron(Ty, eye(mx))
    A = A.tocsr()

    # Boundary contributions
    b = np.zeros((my, mx))
    b[-1, :] = V[-1, 1:-1]

    # Solve and reconstruct potential
    v = spsolve(A, b.ravel())
    V[1:-1, 1:-1] = v.reshape(my, mx)

    return x, y, V


def exact_potential(x, y):
    """Analytical solution from separation of variables."""
    return (
        V0 * np.sin(np.pi * x / L)
        * np.sinh(np.pi * y / L)
        / np.sinh(np.pi * H / L)
    )


# Run experiments only when executing this file directly
if __name__ == "__main__":

    # Grid resolutions (same physical rectangle)
    resolutions = [(40, 30), (80, 60),
                   (160, 120), (320, 240)]

    spacings = []
    errors = []
    rows = []
    exact = exact_potential(L / 2, H / 2)

    print(f"Exact center potential: {exact:.10f}\n")
    print(" nx    ny        h         Error")

    for nx, ny in resolutions:

        x, y, V = solve_finite_difference(nx, ny)

        h = L / nx
        numerical = V[ny // 2, nx // 2]
        error = abs(numerical - exact)

        spacings.append(h)
        errors.append(error)
        order = np.log2(errors[-2] / error) if len(errors) > 1 else ""
        rows.append((nx, ny, h, numerical, exact, error, order))

        print(f"{nx:4d}  {ny:4d}  {h:9.6f}  {error:.10f}")

    # Observed convergence order
    print("\nObserved convergence orders:")

    for i in range(1, len(errors)):
        p = np.log2(errors[i - 1] / errors[i])
        print(f"{resolutions[i - 1][0]} -> "
              f"{resolutions[i][0]}: p = {p:.4f}")

    save_csv("finite_difference_convergence.csv",
             ["nx", "ny", "h", "potential_V", "exact_V", "absolute_error_V", "order"],
             rows)

    # Figure output directory
    figures_dir = Path(__file__).resolve().parent.parent / "figures"
    figures_dir.mkdir(exist_ok=True)

    # Convergence figure
    h_values = np.array(spacings)

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.loglog(h_values, errors, "o-", label="Numerical error")

    # Theoretical second-order reference
    reference = errors[0] * (h_values / h_values[0])**2
    ax.loglog(h_values, reference, "--", label=r"$O(h^2)$ reference")

    ax.set_xlabel("Grid spacing h")
    ax.set_ylabel("Absolute error at rectangle center")
    ax.set_title("Finite-Difference Grid Convergence")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(figures_dir / "finite_difference_convergence.png",
                dpi=300)




    # Potential heatmap from the finest grid
    X, Y = np.meshgrid(x, y)
    fig2, ax2 = plt.subplots(figsize=(8, 6))

    heatmap = ax2.pcolormesh(X, Y, V, shading="auto",
                            cmap="viridis")
    fig2.colorbar(heatmap, ax=ax2, label="Potential (V)")

    contours = ax2.contour(X, Y, V, colors="white",
                           levels=10, linewidths=0.8)
    ax2.clabel(contours, fontsize=8)

    ax2.plot(L / 2, H / 2, "ro", label="Evaluation point")

    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    ax2.set_title(
        "Finite-Difference Electrostatic Potential",
        loc="left"
    )
    ax2.set_aspect("equal")

    ax2.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.01),
        borderaxespad=0
    )

    fig2.tight_layout()
    fig2.savefig(figures_dir / "finite_difference_potential.png",
                 dpi=300)

    plt.show()
