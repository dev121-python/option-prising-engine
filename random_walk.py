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

plt.plot(mean_sq)
plt.xlabel("n")
plt.ylabel("E[S_n^2]")
plt.show()