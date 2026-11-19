import numpy as np
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt

# Rectangular domain parameters
L = 1.0
H = 0.75
V0 = 1.0

# Grid resolution
nx = 80
ny = 60

h = L / nx

# Grid coordinates
x = np.linspace(0, L, nx + 1)
y = np.linspace(0, H, ny + 1)

# Initialize the potential array
V = np.zeros((ny + 1, nx + 1))

# Apply the top boundary condition
V[-1, :] = V0 * np.sin(np.pi * x / L)

print("Grid shape:", V.shape)
print("Grid spacing:", h)
print("Top-center voltage:", V[-1, nx // 2])

# Number of interior grid points
mx = nx - 1
my = ny - 1

# Horizontal neighbor interactions
Tx = diags(
    [-np.ones(mx - 1), 4 * np.ones(mx), -np.ones(mx - 1)],
    [-1, 0, 1],
    format="csr"
)

# Vertical neighbor interactions
Ty = diags(
    [-np.ones(my - 1), -np.ones(my - 1)],
    [-1, 1],
    shape=(my, my),
    format="csr"
)

# Assemble the two-dimensional five-point Laplacian
A = kron(eye(my), Tx) + kron(Ty, eye(mx))
A = A.tocsr()

# Right-hand side: contributions from boundary voltages
b = np.zeros((my, mx))
b[-1, :] = V[-1, 1:-1]

print("Matrix dimensions:", A.shape)
print("Nonzero entries:", A.nnz)

# Solve the sparse linear system
v = spsolve(A, b.ravel())

# Insert interior voltages into the full grid
V[1:-1, 1:-1] = v.reshape(my, mx)

# Numerical potential at the rectangle center
numerical = V[ny // 2, nx // 2]

# Exact analytical solution at the center
exact = V0 * np.sinh(np.pi * H / (2 * L)) / np.sinh(np.pi * H / L)

# Absolute numerical error
error = abs(numerical - exact)

print(f"Numerical potential: {numerical:.8f}")
print(f"Exact potential:     {exact:.8f}")
print(f"Absolute error:      {error:.8f}")

# Create the coordinate grid
X, Y = np.meshgrid(x, y)

fig, ax = plt.subplots(figsize=(8, 6))

# Plot the numerical potential
heatmap = ax.pcolormesh(X, Y, V, shading="auto", cmap="viridis")
fig.colorbar(heatmap, ax=ax, label="Potential (V)")

# Draw equipotential contours
contours = ax.contour(X, Y, V, colors="white", levels=10, linewidths=0.8)
ax.clabel(contours, fontsize=8)

# Mark the evaluation point
ax.plot(L / 2, H / 2, "ro", label="Evaluation point")

ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("Finite-Difference Electrostatic Potential")
ax.set_aspect("equal")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12))

fig.tight_layout()
plt.savefig("figures/finite_difference_potential.png", dpi=300)
plt.show()
