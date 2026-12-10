import numpy as np


def euler(f, y0, t0, t_end, dt, args=()):
    n_steps = int(round((t_end - t0) / dt))
    t = np.linspace(t0, t_end, n_steps + 1)
    y = np.zeros((n_steps + 1, len(y0)))
    y[0] = y0

    for i in range(n_steps):
        y[i + 1] = y[i] + dt * np.array(f(t[i], y[i], *args))

    return t, y


def rk4(f, y0, t0, t_end, dt, args=()):
    n_steps = int(round((t_end - t0) / dt))
    t = np.linspace(t0, t_end, n_steps + 1)
    y = np.zeros((n_steps + 1, len(y0)))
    y[0] = y0

    for i in range(n_steps):
        k1 = np.array(f(t[i], y[i], *args))
        k2 = np.array(f(t[i] + dt / 2, y[i] + dt / 2 * k1, *args))
        k3 = np.array(f(t[i] + dt / 2, y[i] + dt / 2 * k2, *args))
        k4 = np.array(f(t[i] + dt, y[i] + dt * k3, *args))
        y[i + 1] = y[i] + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    return t, y


def rk45(f, y0, t0, t_end, args=(), dt0=0.5, tol=1e-6, dt_min=1e-6, dt_max=None):
    if dt_max is None:
        dt_max = t_end - t0

    t = t0
    y = np.array(y0, dtype=float)
    dt = dt0

    t_list = [t]
    y_list = [y.copy()]

    while t < t_end:
        if t + dt > t_end:
            dt = t_end - t

        k1 = np.array(f(t, y, *args))
        k2 = np.array(f(t + dt / 4, y + dt * (1 / 4) * k1, *args))
        k3 = np.array(f(t + dt * 3 / 8, y + dt * (3 / 32 * k1 + 9 / 32 * k2), *args))
        k4 = np.array(f(t + dt * 12 / 13, y + dt * (1932 / 2197 * k1 - 7200 / 2197 * k2 + 7296 / 2197 * k3), *args))
        k5 = np.array(f(t + dt, y + dt * (439 / 216 * k1 - 8 * k2 + 3680 / 513 * k3 - 845 / 4104 * k4), *args))
        k6 = np.array(f(t + dt / 2, y + dt * (-8 / 27 * k1 + 2 * k2 - 3544 / 2565 * k3 + 1859 / 4104 * k4 - 11 / 40 * k5), *args))

        y4 = y + dt * (25 / 216 * k1 + 1408 / 2565 * k3 + 2197 / 4104 * k4 - 1 / 5 * k5)
        y5 = y + dt * (16 / 135 * k1 + 6656 / 12825 * k3 + 28561 / 56430 * k4 - 9 / 50 * k5 + 2 / 55 * k6)

        error = np.max(np.abs(y5 - y4))

        if error <= tol or dt <= dt_min:
            t = t + dt
            y = y5
            t_list.append(t)
            y_list.append(y.copy())

        if error == 0:
            factor = 5
        else:
            factor = 0.9 * (tol / error) ** 0.2
            factor = min(5, max(0.1, factor))

        dt = min(max(dt * factor, dt_min), dt_max)

    return np.array(t_list), np.array(y_list)
