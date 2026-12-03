import numpy as np

L = 1.0
H = 0.75
V0 = 1.0

epsilon = 0.0001

def distance_to_boundary(x, y):
    return min(x, L - x, y, H - y)

#print(distance_to_boundary(L / 2, H / 2))

def jump(x, y):
    r = distance_to_boundary(x, y)
    theta = np.random.uniform(0, 2 * np.pi)

    x = x + r * np.cos(theta)
    y = y + r * np.sin(theta)

    return x, y

#print(jump(L / 2, H / 2))

def boundary_voltage(x, y):
    distances = [x, L - x, y, H - y]
    side = np.argmin(distances)

    if side == 3:
        return V0 * np.sin(np.pi * x / L)

    return 0.0

def walk_on_spheres(x, y, return_steps=False, epsilon=0.0001):
    steps = 0

    while distance_to_boundary(x, y) > epsilon:
        x, y = jump(x, y)
        steps += 1

    if return_steps:
        return boundary_voltage(x, y), steps

    return boundary_voltage(x, y)

#print(walk_on_spheres(L / 2, H / 2))
if __name__ == "__main__":

    N = 10000

    results = np.zeros(N)

    for k in range(N):
        results[k] = walk_on_spheres(L / 2, H / 2)

    V_est = np.mean(results)
    SE = np.std(results, ddof=1) / np.sqrt(N)

    V_exact = 0.2812107529
    error = abs(V_est - V_exact)

    print("Estimated potential:", V_est)
    print("Standard error:", SE)
    print("Absolute error:", error)
    print("95% confidence interval:",
          V_est - 1.96 * SE,
          V_est + 1.96 * SE)