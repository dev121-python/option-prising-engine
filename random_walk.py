import numpy as np
import matplotlib.pyplot as plt

n_paths = 10_000
n_steps = 1_000

# each step is +1 or -1 with prob 1/2
steps = np.random.choice([1, -1], size=(n_paths, n_steps))

# position after each step: running total along the time axis
S = np.cumsum(steps, axis=1)

# average of S^2 across paths, at each time step
mean_sq = np.mean(S**2, axis=0)

T = 1.0
for dt in [0.1, 0.01, 0.001]:
    n_steps = int(T / dt)
    a = np.sqrt(dt)
    steps = np.random.choice([-a, a], size=(5000, n_steps))
    W = np.cumsum(steps, axis=1)

    print(dt, np.var(W[:, -1]))
    plt.plot(np.arange(1, n_steps + 1) * dt, W[0])

plt.xlabel("time")
plt.ylabel("W")
plt.show()

plt.plot(mean_sq)
plt.xlabel("n")
plt.ylabel("E[S_n^2]")
plt.show()