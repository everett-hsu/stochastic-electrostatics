import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

L = 1.0
H = 0.75

nx = 40
ny = 30
h = L / nx


def random_walk(i, j):
    path = [(i, j)]

    while 0 < i < nx and 0 < j < ny:

        direction = np.random.randint(4)

        if direction == 0:
            i += 1
        elif direction == 1:
            i -= 1
        elif direction == 2:
            j += 1
        else:
            j -= 1

        path.append((i, j))

    return np.array(path) * h


path = random_walk(nx // 2, ny // 2)

fig, ax = plt.subplots()

ax.set_xlim(0, L)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.set_title("Lattice Random Walk")

line, = ax.plot([], [], linewidth=0.8)

def update(frame):
    line.set_data(path[:frame+1, 0],
                  path[:frame+1, 1])
    return line,

ani = FuncAnimation(fig, update,
                    frames=len(path),
                    interval=10,
                    repeat=False)

plt.show()