import numpy as np


def forward_backward_sweep(state_rhs, adjoint_rhs, control_update, y0, lam_T, t0, t_end, dt, n_controls=1, args=(), w=0.5, tol=1e-3, max_iter=500):
    n_steps = int(round((t_end - t0) / dt))
    t = np.linspace(t0, t_end, n_steps + 1)

    u = np.zeros((n_steps + 1, n_controls))
    y = np.zeros((n_steps + 1, len(y0)))
    lam = np.zeros((n_steps + 1, len(lam_T)))

    for _ in range(max_iter):
        u_old = u.copy()

        y[0] = y0
        for i in range(n_steps):
            u_mid = 0.5 * (u[i] + u[i + 1])

            k1 = np.array(state_rhs(t[i], y[i], u[i], *args))
            k2 = np.array(state_rhs(t[i] + dt / 2, y[i] + dt / 2 * k1, u_mid, *args))
            k3 = np.array(state_rhs(t[i] + dt / 2, y[i] + dt / 2 * k2, u_mid, *args))
            k4 = np.array(state_rhs(t[i] + dt, y[i] + dt * k3, u[i + 1], *args))
            y[i + 1] = y[i] + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

        lam[-1] = lam_T
        for i in range(n_steps, 0, -1):
            u_mid = 0.5 * (u[i] + u[i - 1])
            y_mid = 0.5 * (y[i] + y[i - 1])

            k1 = np.array(adjoint_rhs(t[i], y[i], lam[i], u[i], *args))
            k2 = np.array(adjoint_rhs(t[i] - dt / 2, y_mid, lam[i] - dt / 2 * k1, u_mid, *args))
            k3 = np.array(adjoint_rhs(t[i] - dt / 2, y_mid, lam[i] - dt / 2 * k2, u_mid, *args))
            k4 = np.array(adjoint_rhs(t[i] - dt, y[i - 1], lam[i] - dt * k3, u[i - 1], *args))
            lam[i - 1] = lam[i] - dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

        u_new = np.array([control_update(t[i], y[i], lam[i], *args) for i in range(n_steps + 1)])
        u = w * u_new + (1 - w) * u_old

        test_u = tol * np.sum(np.abs(u)) - np.sum(np.abs(u_old - u))

        if test_u >= 0:
            break

    return t, y, lam, u


def seiqrv_state_rhs(t, y, u, beta, sigma, kappa, gamma, N):
    S, E, I, Q, R, V = y
    u1, u2 = u

    dSdt = -beta * S * I / N - u2 * S
    dEdt = beta * S * I / N - sigma * E - u1 * E
    dIdt = sigma * E + kappa * Q - gamma * I
    dQdt = u1 * E - kappa * Q
    dRdt = gamma * I
    dVdt = u2 * S

    return [dSdt, dEdt, dIdt, dQdt, dRdt, dVdt]


def seiqrv_adjoint_rhs(t, y, lam, u, beta, sigma, kappa, gamma, N, A_I, A_Q):
    S, E, I, Q, R, V = y
    lamS, lamE, lamI, lamQ, lamR, lamV = lam
    u1, u2 = u

    dlamSdt = (lamS - lamE) * (beta * I / N) + (lamS - lamV) * u2
    dlamEdt = (lamE - lamI) * sigma + (lamE - lamQ) * u1
    dlamIdt = -A_I + (lamS - lamE) * (beta * S / N) + gamma * (lamI - lamR)
    dlamQdt = -A_Q + kappa * (lamQ - lamI)
    dlamRdt = 0.0
    dlamVdt = 0.0

    return [dlamSdt, dlamEdt, dlamIdt, dlamQdt, dlamRdt, dlamVdt]


def seiqrv_control_update(t, y, lam, beta, sigma, kappa, gamma, N, B1, B2, u1_max, u2_max):
    S, E, I, Q, R, V = y
    lamS, lamE, lamI, lamQ, lamR, lamV = lam

    u1 = E * (lamE - lamQ) / B1
    u2 = S * (lamS - lamV) / B2

    u1 = min(u1_max, max(0.0, u1))
    u2 = min(u2_max, max(0.0, u2))

    return [u1, u2]


def optimal_control_SEIQRV(y0, t0, t_end, dt, beta, sigma, kappa, gamma, N, A_I, A_Q, B1, B2, u1_max, u2_max, w=0.5, tol=1e-3, max_iter=500):
    lam_T = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    args = (beta, sigma, kappa, gamma, N)

    def adjoint_rhs(t, y, lam, u, beta, sigma, kappa, gamma, N):
        return seiqrv_adjoint_rhs(t, y, lam, u, beta, sigma, kappa, gamma, N, A_I, A_Q)

    def control_update(t, y, lam, beta, sigma, kappa, gamma, N):
        return seiqrv_control_update(t, y, lam, beta, sigma, kappa, gamma, N, B1, B2, u1_max, u2_max)

    t, y, lam, u = forward_backward_sweep(
        seiqrv_state_rhs, adjoint_rhs, control_update,
        y0, lam_T, t0, t_end, dt,
        n_controls=2, args=args, w=w, tol=tol, max_iter=max_iter,
    )

    return t, y, lam, u
