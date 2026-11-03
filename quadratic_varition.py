import numpy as np

T = 1.0
for dt in [0.1, 0.01, 0.001, 0.0001]:
    n_steps = int(T / dt)
    a = np.sqrt(dt)
    steps = np.random.choice([-a, a], size=(2000, n_steps))

    sum_sq = np.sum(steps**2, axis=1)   # add up squared steps along each path

    print(dt, np.mean(sum_sq), np.var(sum_sq))