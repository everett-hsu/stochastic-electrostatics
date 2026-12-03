import numpy as np

L = 1.0
H = 0.75
V0 = 1.0
nx = 40
ny = 30
h = L / nx

x = np.linspace(0, L, nx + 1)
y = np.linspace(0, H, ny + 1)

def boundary_voltage(i, j, nx=40, ny=30):
    if j == ny:
        return V0 * np.sin(np.pi * i / nx)
    return 0.0

#print(boundary_voltage(20, 30))
#print(boundary_voltage(20, 0))

def random_walk(i, j, return_steps=False, nx=40, ny=30):
    steps = 0
    while 0 < i < nx and 0 < j < ny:
        steps += 1
        direction = np.random.randint(4)

        if direction == 0:
            i += 1
        elif direction == 1:
            i -= 1
        elif direction == 2:
            j += 1
        else:
            j -= 1

    if return_steps:
        return boundary_voltage(i, j, nx, ny), steps

    return boundary_voltage(i, j, nx, ny)

#print(random_walk(nx // 2, ny // 2))
if __name__ == "__main__":

    N = 10000

    results = np.zeros(N)

    for k in range(N):
        results[k] = random_walk(nx // 2, ny // 2)

    V_est = np.mean(results)

    print(V_est)

    s = np.std(results, ddof=1)
    SE = s / np.sqrt(N)

    error = abs(V_est - 0.2812107529)

    print("Standard error:", SE)
    print("Absolute error:", error)
    print("95% confidence interval:",
          V_est - 1.96 * SE,
          V_est + 1.96 * SE)