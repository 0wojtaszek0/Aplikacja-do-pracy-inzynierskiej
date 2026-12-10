import numpy as np
import streamlit as st
import plotly.graph_objects as go

from models import Models, MODELS
from solvers import euler, rk4, rk45
from optimal_control import optimal_control_SEIQRV
from convergence import convergence_errors, estimate_orders
from plotly_plots import (
    animated_compartments_figure,
    animated_phase_projection_figure,
    animated_phase_portrait_SIR_figure,
)


models = Models()

SOLVERS = {
    "Euler": euler,
    "RK4": rk4,
    "RK45 (adaptacyjny)": rk45,
}

DIAGRAM_PATHS = {
    "SIR": "diagrams/diagram_SIR.png",
    "SEIR": "diagrams/diagram_SEIR.png",
    "SEIRV": "diagrams/diagram_SEIRV.png",
    "SEIQRV": "diagrams/diagram_SEIQRV.png",
}

OPTIMAL_CONTROL_LABEL = "Sterowanie optymalne (forward-backward sweep)"


st.set_page_config(page_title="Modele epidemiologiczne", layout="wide")
st.title("Modele epidemiologiczne SIR / SEIR / SEIRV / SEIQRV")


def render_population_and_initial_conditions(model_name, states):
    st.markdown("**Populacja i warunki poczatkowe**")

    N = st.number_input("Wielkosc populacji N", min_value=10, value=100000, step=1000, key=f"{model_name}_N")

    other_states = [s for s in states if s != "S"]
    cols = st.columns(len(other_states))
    initial = {}
    for col, state in zip(cols, other_states):
        default = 10 if state == "I" else 0
        initial[state] = col.number_input(f"{state}(0)", min_value=0, value=default, step=1, key=f"{model_name}_{state}0")

    S0 = N - sum(initial.values())
    if S0 < 0:
        st.error("Suma warunkow poczatkowych przekracza wielkosc populacji N.")
        S0 = 0

    st.caption(f"S(0) = N - suma pozostalych = {S0}")

    y0 = [S0] + [initial[s] for s in other_states]
    return N, y0


def render_params(model_name, param_defs):
    st.markdown("**Parametry modelu**")
    cols = st.columns(len(param_defs))
    values = {}
    for col, p in zip(cols, param_defs):
        values[p["name"]] = col.number_input(
            p["name"],
            min_value=p["min"], max_value=p["max"], value=p["default"], step=p["step"],
            key=f"{model_name}_{p['name']}",
        )
    return values


def render_solver_settings(model_name, extra_options=None):
    st.markdown("**Solver**")
    options = list(SOLVERS.keys())
    if extra_options:
        options = options + extra_options

    solver_name = st.selectbox("Metoda numeryczna", options, key=f"{model_name}_solver")
    t_end = st.number_input("Czas symulacji (dni)", min_value=1, value=160, step=1, key=f"{model_name}_tend")

    settings = {"t_end": t_end}

    if solver_name == "RK45 (adaptacyjny)":
        settings["tol"] = st.number_input("Tolerancja bledu", min_value=1e-10, value=1e-6, format="%.1e", key=f"{model_name}_tol")
        settings["dt0"] = st.number_input("Poczatkowy krok dt0", min_value=1e-4, value=0.5, key=f"{model_name}_dt0")
    else:
        settings["dt"] = st.number_input("Krok czasowy dt", min_value=0.001, value=0.1, step=0.01, key=f"{model_name}_dt")

    return solver_name, settings


def run_normal_simulation(func, params, param_order, N, y0, solver_name, solver_settings):
    t0 = 0
    t_end = solver_settings["t_end"]
    args = tuple(params[name] for name in param_order) + (N,)

    if solver_name == "RK45 (adaptacyjny)":
        t, y = rk45(func, y0, t0, t_end, args=args, dt0=solver_settings["dt0"], tol=solver_settings["tol"])
    else:
        solver = SOLVERS[solver_name]
        t, y = solver(func, y0, t0, t_end, solver_settings["dt"], args=args)

    return t, y


def render_stats(t, y, states, r0=None):
    st.markdown("**Statystyki**")
    n_cols = len(states) + (1 if r0 is not None else 0)
    cols = st.columns(n_cols)

    for col, state in zip(cols, states):
        i = states.index(state)
        col.metric(f"{state} (koniec symulacji)", f"{y[-1, i]:.0f}")

    if r0 is not None:
        cols[-1].metric("R0", f"{r0:.2f}")

    i_idx = states.index("I")
    peak_idx = int(np.argmax(y[:, i_idx]))
    st.write(f"Szczyt zakazen: {y[peak_idx, i_idx]:.0f} osob, dzien {t[peak_idx]:.1f}")


def render_phase_selector(model_name, states):
    if len(states) <= 2:
        return states[0], states[1]

    col1, col2 = st.columns(2)
    x_state = col1.selectbox("Portret fazowy - os X", states, index=states.index("S"), key=f"{model_name}_px")
    y_default = "I" if "I" in states else states[1]
    y_state = col2.selectbox("Portret fazowy - os Y", states, index=states.index(y_default), key=f"{model_name}_py")
    return x_state, y_state


def render_simple_tab(model_name):
    info = MODELS[model_name]
    states = info["states"]
    func = info["func"]

    st.image(DIAGRAM_PATHS[model_name])

    col1, col2 = st.columns(2)
    with col1:
        N, y0 = render_population_and_initial_conditions(model_name, states)
    with col2:
        params = render_params(model_name, info["params"])

    solver_name, solver_settings = render_solver_settings(model_name)

    if model_name != "SIR":
        x_state, y_state = render_phase_selector(model_name, states)
    else:
        x_state, y_state = "S", "I"

    if st.button("Uruchom symulacje", key=f"{model_name}_run"):
        param_order = [p["name"] for p in info["params"]]
        t, y = run_normal_simulation(func, params, param_order, N, y0, solver_name, solver_settings)
        st.session_state[f"{model_name}_result"] = {
            "t": t, "y": y, "params": params, "N": N, "x_state": x_state, "y_state": y_state,
        }

    result = st.session_state.get(f"{model_name}_result")
    if result:
        t, y = result["t"], result["y"]

        st.plotly_chart(
            animated_compartments_figure(t, y, states, title=f"Przebieg epidemii - {model_name}"),
            key=f"{model_name}_comp_chart",
        )

        if model_name == "SIR":
            fig_phase = animated_phase_portrait_SIR_figure(t, y, result["params"]["beta"], result["params"]["alpha"], result["N"])
        else:
            fig_phase = animated_phase_projection_figure(t, y, states, result["x_state"], result["y_state"])

        st.plotly_chart(fig_phase, key=f"{model_name}_phase_chart")

        r0_names = info["r0_params"]
        r0 = models.R0(result["params"][r0_names[0]], result["params"][r0_names[1]])
        render_stats(t, y, states, r0=r0)


def control_trajectories_figure(t, u, title="Sterowanie optymalne"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=u[:, 0], mode="lines", name="u1 = theta(t)"))
    fig.add_trace(go.Scatter(x=t, y=u[:, 1], mode="lines", name="u2 = nu(t)"))
    fig.update_layout(title=title, xaxis_title="t", yaxis_title="wartosc sterowania")
    return fig


def convergence_figure(dts, errors, orders, title="Zbieznosc solverow"):
    fig = go.Figure()
    colors = {"Euler": "royalblue", "RK4": "crimson"}

    for name, err in errors.items():
        fig.add_trace(go.Scatter(
            x=dts, y=err, mode="lines+markers", name=f"{name} (rzad {orders[name]:.2f})",
            line=dict(color=colors.get(name)),
        ))

    dts_arr = np.array(dts)
    ref1 = errors["Euler"][-1] * (dts_arr / dts_arr[-1]) ** 1
    ref4 = errors["RK4"][-1] * (dts_arr / dts_arr[-1]) ** 4
    fig.add_trace(go.Scatter(x=dts, y=ref1, mode="lines", line=dict(dash="dash", color="black"), name="rzad 1"))
    fig.add_trace(go.Scatter(x=dts, y=ref4, mode="lines", line=dict(dash="dot", color="black"), name="rzad 4"))

    fig.update_layout(
        title=title,
        xaxis_title="dt",
        yaxis_title="error(dt)",
        xaxis_type="log",
        yaxis_type="log",
    )

    return fig


def render_convergence_tab():
    st.markdown("**Analiza zbieznosci solverow**")
    st.caption(
        "Porownanie Eulera i RK4 wzgledem rozwiazania referencyjnego RK4 z bardzo malym krokiem dt_ref. "
        "error(dt) = max po t_k z |X_dt(t_k) - X_ref(t_k)|."
    )

    model_name = st.selectbox("Model", list(MODELS.keys()), key="conv_model")
    info = MODELS[model_name]
    states = info["states"]
    func = info["func"]
    prefix = f"conv_{model_name}"

    col1, col2 = st.columns(2)
    with col1:
        N, y0 = render_population_and_initial_conditions(prefix, states)
    with col2:
        params = render_params(prefix, info["params"])

    c1, c2, c3 = st.columns(3)
    t_end = c1.number_input("Czas symulacji (dni)", min_value=1, value=160, step=1, key=f"{prefix}_tend")
    dt_ref = c2.number_input("dt_ref (rozwiazanie referencyjne)", min_value=1e-5, value=0.001, format="%.4f", key=f"{prefix}_dtref")
    state_default = states.index("I") if "I" in states else 0
    state_name = c3.selectbox("Stan do porownania", states, index=state_default, key=f"{prefix}_state")

    dts_text = st.text_input("Wartosci dt do testu (oddzielone przecinkami)", value="1.0, 0.5, 0.1, 0.01", key=f"{prefix}_dts")

    if st.button("Uruchom analize zbieznosci", key=f"{prefix}_run"):
        try:
            dts = [float(x.strip()) for x in dts_text.split(",") if x.strip()]
        except ValueError:
            dts = None
            st.error("Niepoprawny format listy dt.")

        if dts:
            param_order = [p["name"] for p in info["params"]]
            args = tuple(params[name] for name in param_order) + (N,)
            i_index = states.index(state_name)

            errors = convergence_errors(func, y0, 0, t_end, args, i_index, dts, dt_ref=dt_ref)
            orders = estimate_orders(dts, errors)

            st.session_state["conv_result"] = {
                "dts": dts, "errors": errors, "orders": orders,
                "model": model_name, "state": state_name,
            }

    result = st.session_state.get("conv_result")
    if result:
        st.plotly_chart(
            convergence_figure(
                result["dts"], result["errors"], result["orders"],
                title=f"Zbieznosc solverow - {result['model']}, stan {result['state']}",
            ),
            key="conv_chart",
        )

        c1, c2 = st.columns(2)
        c1.metric("Rzad zbieznosci - Euler", f"{result['orders']['Euler']:.2f}")
        c2.metric("Rzad zbieznosci - RK4", f"{result['orders']['RK4']:.2f}")


def render_seiqrv_tab():
    model_name = "SEIQRV"
    info = MODELS[model_name]
    states = info["states"]
    func = info["func"]

    st.image(DIAGRAM_PATHS[model_name])

    col1, col2 = st.columns(2)
    with col1:
        N, y0 = render_population_and_initial_conditions(model_name, states)
    with col2:
        solver_name, solver_settings = render_solver_settings(model_name, extra_options=[OPTIMAL_CONTROL_LABEL])

    is_optimal = solver_name == OPTIMAL_CONTROL_LABEL

    visible_params = [p for p in info["params"] if not (is_optimal and p["name"] in ("theta", "nu"))]
    params = render_params(model_name, visible_params)

    oc_settings = {}
    if is_optimal:
        st.markdown("**Ustawienia sterowania optymalnego**")
        st.caption("Sterowania u1 (theta, kwarantanna) i u2 (nu, szczepienia) sa wyznaczane automatycznie.")
        c1, c2 = st.columns(2)
        oc_settings["A_I"] = c1.number_input("Waga kosztu I (A_I)", min_value=0.0, value=1.0, step=0.1, key="oc_AI")
        oc_settings["A_Q"] = c2.number_input("Waga kosztu Q (A_Q)", min_value=0.0, value=1.0, step=0.1, key="oc_AQ")

        c3, c4 = st.columns(2)
        oc_settings["B1"] = c3.number_input("Koszt kwarantanny (B1)", min_value=1.0, value=5e5, step=1e4, format="%.0f", key="oc_B1")
        oc_settings["B2"] = c4.number_input("Koszt szczepien (B2)", min_value=1.0, value=5e5, step=1e4, format="%.0f", key="oc_B2")

        c5, c6, c7 = st.columns(3)
        oc_settings["u1_max"] = c5.number_input("Maksymalne theta (u1_max)", min_value=0.0, max_value=2.0, value=0.5, step=0.01, key="oc_u1max")
        oc_settings["u2_max"] = c6.number_input("Maksymalne nu (u2_max)", min_value=0.0, max_value=2.0, value=0.3, step=0.01, key="oc_u2max")
        oc_settings["tol"] = c7.number_input("Tolerancja zbieznosci", min_value=1e-8, value=1e-4, format="%.1e", key="oc_tol")

        c8, _ = st.columns(2)
        oc_settings["w"] = c8.number_input("Waga usredniania sterowan (w)", min_value=0.01, max_value=1.0, value=0.5, step=0.01, key="oc_w")

    if model_name != "SIR":
        x_state, y_state = render_phase_selector(model_name, states)
    else:
        x_state, y_state = "S", "I"

    if st.button("Uruchom symulacje", key=f"{model_name}_run"):
        if is_optimal:
            t, y, lam, u = optimal_control_SEIQRV(
                y0, 0, solver_settings["t_end"], solver_settings["dt"],
                params["beta"], params["sigma"], params["kappa"], params["gamma"], N,
                oc_settings["A_I"], oc_settings["A_Q"], oc_settings["B1"], oc_settings["B2"],
                oc_settings["u1_max"], oc_settings["u2_max"], w=oc_settings["w"], tol=oc_settings["tol"],
            )

            _, y_base = rk4(func, y0, 0, solver_settings["t_end"], solver_settings["dt"],
                             args=(params["beta"], params["sigma"], 0.0, params["kappa"], params["gamma"], 0.0, N))

            st.session_state[f"{model_name}_result"] = {
                "t": t, "y": y, "u": u, "y_base": y_base, "params": params, "N": N,
                "x_state": x_state, "y_state": y_state,
            }
        else:
            param_order = [p["name"] for p in info["params"]]
            t, y = run_normal_simulation(func, params, param_order, N, y0, solver_name, solver_settings)
            st.session_state[f"{model_name}_result"] = {
                "t": t, "y": y, "params": params, "N": N, "x_state": x_state, "y_state": y_state,
            }

    result = st.session_state.get(f"{model_name}_result")
    if result:
        t, y = result["t"], result["y"]

        st.plotly_chart(
            animated_compartments_figure(t, y, states, title="Przebieg epidemii - SEIQRV"),
            key=f"{model_name}_comp_chart",
        )

        fig_phase = animated_phase_projection_figure(t, y, states, result["x_state"], result["y_state"])
        st.plotly_chart(fig_phase, key=f"{model_name}_phase_chart")

        if "u" in result:
            st.plotly_chart(control_trajectories_figure(t, result["u"]), key=f"{model_name}_control_chart")

            i_idx = states.index("I")
            peak_optimal = y[:, i_idx].max()
            peak_base = result["y_base"][:, i_idx].max()
            st.markdown("**Porownanie ze stanem bez sterowania**")
            c1, c2 = st.columns(2)
            c1.metric("Szczyt I bez sterowania", f"{peak_base:.0f}")
            c2.metric("Szczyt I ze sterowaniem", f"{peak_optimal:.0f}", delta=f"{peak_optimal - peak_base:.0f}")
        else:
            render_stats(t, y, states, r0=models.R0(result["params"]["beta"], result["params"]["gamma"]))


tab_sir, tab_seir, tab_seirv, tab_seiqrv, tab_conv = st.tabs(["SIR", "SEIR", "SEIRV", "SEIQRV", "Zbieznosc solverow"])

with tab_sir:
    render_simple_tab("SIR")

with tab_seir:
    render_simple_tab("SEIR")

with tab_seirv:
    render_simple_tab("SEIRV")

with tab_seiqrv:
    render_seiqrv_tab()

with tab_conv:
    render_convergence_tab()
