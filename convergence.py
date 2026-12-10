import numpy as np
import matplotlib.pyplot as plt

from models import Models, MODELS
from solvers import euler, rk4


models = Models()

SOLVERS = {
    "Euler": euler,
    "RK4": rk4,
}


def convergence_errors(func, y0, t0, t_end, args, i_index, dts, dt_ref=0.001, solvers=None):
    if solvers is None:
        solvers = SOLVERS

    t_ref, y_ref = rk4(func, y0, t0, t_end, dt_ref, args=args)
    i_ref = y_ref[:, i_index]

    errors = {name: [] for name in solvers}

    for dt in dts:
        for name, solver in solvers.items():
            t, y = solver(func, y0, t0, t_end, dt, args=args)
            i_dt = y[:, i_index]
            i_ref_interp = np.interp(t, t_ref, i_ref)
            error = np.max(np.abs(i_dt - i_ref_interp))
            errors[name].append(error)

    return errors


def estimate_orders(dts, errors):
    dts = np.array(dts)
    orders = {}

    for name, err in errors.items():
        err = np.array(err)
        p = np.polyfit(np.log(dts), np.log(err), 1)
        orders[name] = p[0]

    return orders


def plot_convergence(dts, errors, title="Zbieznosc solverow"):
    fig, ax = plt.subplots()

    for name, err in errors.items():
        ax.loglog(dts, err, "o-", label=name)

    dts = np.array(dts)
    ref1 = errors["Euler"][-1] * (dts / dts[-1]) ** 1
    ref4 = errors["RK4"][-1] * (dts / dts[-1]) ** 4
    ax.loglog(dts, ref1, "k--", linewidth=1, label="rzad 1")
    ax.loglog(dts, ref4, "k:", linewidth=1, label="rzad 4")

    ax.set_xlabel("dt")
    ax.set_ylabel("error(dt)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, which="both")

    return fig


if __name__ == "__main__":
    N = 100000
    beta, alpha = 0.4, 0.1
    y0 = [N - 10, 10, 0]
    t0, t_end = 0, 160

    i_index = MODELS["SIR"]["states"].index("I")
    dts = [1.0, 0.5, 0.1, 0.01]

    errors = convergence_errors(models.SIR, y0, t0, t_end, (beta, alpha, N), i_index, dts, dt_ref=0.001)
    orders = estimate_orders(dts, errors)

    for name in SOLVERS:
        print(name)
        for dt, err in zip(dts, errors[name]):
            print(f"  dt = {dt:.3f}  error = {err:.6f}")
        print(f"  oszacowany rzad zbieznosci = {orders[name]:.2f}")

    fig = plot_convergence(dts, errors)
    fig.savefig("convergence_SIR.png", dpi=150, bbox_inches="tight")
