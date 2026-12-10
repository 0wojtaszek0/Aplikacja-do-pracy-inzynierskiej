import numpy as np
import plotly.graph_objects as go


def _frame_indices(n_steps, max_frames=150):
    if n_steps <= max_frames:
        return list(range(n_steps))
    return sorted(set(np.linspace(0, n_steps - 1, max_frames).astype(int).tolist()))


def _play_pause_menu(frame_duration=40):
    return [{
        "type": "buttons",
        "showactive": False,
        "x": 0.0, "y": 1.12, "xanchor": "left", "yanchor": "top",
        "buttons": [
            {
                "label": "Start",
                "method": "animate",
                "args": [None, {"frame": {"duration": frame_duration, "redraw": True}, "fromcurrent": True, "transition": {"duration": 0}}],
            },
            {
                "label": "Pauza",
                "method": "animate",
                "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate", "transition": {"duration": 0}}],
            },
        ],
    }]


def _slider(frame_names, frame_labels, prefix=""):
    return [{
        "active": 0,
        "x": 0.05, "y": -0.08, "len": 0.9,
        "currentvalue": {"prefix": prefix, "visible": True},
        "steps": [
            {
                "label": label,
                "method": "animate",
                "args": [[name], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}, "transition": {"duration": 0}}],
            }
            for name, label in zip(frame_names, frame_labels)
        ],
    }]


def animated_compartments_figure(t, y, labels, title=""):
    idx = _frame_indices(len(t))

    traces = [go.Scatter(x=[t[0]], y=[y[0, i]], mode="lines", name=label) for i, label in enumerate(labels)]

    frames = [
        go.Frame(data=[go.Scatter(x=t[:k + 1], y=y[:k + 1, i]) for i in range(len(labels))], name=str(k))
        for k in idx
    ]

    fig = go.Figure(data=traces, frames=frames)
    fig.update_layout(
        title=title,
        xaxis_title="t",
        yaxis_title="liczba osob",
        xaxis=dict(range=[float(t[0]), float(t[-1])]),
        yaxis=dict(range=[float(y.min()), float(y.max()) * 1.05 + 1]),
        updatemenus=_play_pause_menu(),
        sliders=_slider([str(k) for k in idx], [f"{t[k]:.0f}" for k in idx], prefix="t = "),
        margin=dict(t=60, b=80),
    )

    return fig


def animated_phase_projection_figure(t, y, states, x_state="S", y_state="I", title=None):
    ix = states.index(x_state)
    iy = states.index(y_state)

    if title is None:
        title = f"Portret fazowy (projekcja {x_state}-{y_state})"

    idx = _frame_indices(len(t))

    start_trace = go.Scatter(x=[y[0, ix]], y=[y[0, iy]], mode="markers", marker=dict(size=10, color="green"), name="Start")
    line_trace = go.Scatter(x=[y[0, ix]], y=[y[0, iy]], mode="lines", line=dict(color="crimson"), name="Trajektoria")
    point_trace = go.Scatter(x=[y[0, ix]], y=[y[0, iy]], mode="markers", marker=dict(size=10, color="crimson"), name="Stan biezacy")

    frames = [
        go.Frame(
            data=[
                go.Scatter(x=y[:k + 1, ix], y=y[:k + 1, iy]),
                go.Scatter(x=[y[k, ix]], y=[y[k, iy]]),
            ],
            traces=[1, 2],
            name=str(k),
        )
        for k in idx
    ]

    fig = go.Figure(data=[start_trace, line_trace, point_trace], frames=frames)

    margin_x = 0.05 * (y[:, ix].max() - y[:, ix].min() + 1)
    margin_y = 0.05 * (y[:, iy].max() - y[:, iy].min() + 1)

    fig.update_layout(
        title=title,
        xaxis_title=x_state,
        yaxis_title=y_state,
        xaxis=dict(range=[float(y[:, ix].min() - margin_x), float(y[:, ix].max() + margin_x)]),
        yaxis=dict(range=[float(y[:, iy].min() - margin_y), float(y[:, iy].max() + margin_y)]),
        updatemenus=_play_pause_menu(),
        sliders=_slider([str(k) for k in idx], [f"{t[k]:.0f}" for k in idx], prefix="t = "),
        margin=dict(t=60, b=80),
    )

    return fig


def animated_phase_portrait_SIR_figure(t, y, beta, alpha, N, title="Portret fazowy SIR"):
    idx = _frame_indices(len(t))

    free_state = go.Scatter(x=[N], y=[0], mode="markers", marker=dict(size=12, color="black"), name="Stan bez choroby")
    start_trace = go.Scatter(x=[y[0, 0]], y=[y[0, 1]], mode="markers", marker=dict(size=10, color="green"), name="Start")
    line_trace = go.Scatter(x=[y[0, 0]], y=[y[0, 1]], mode="lines", line=dict(color="crimson"), name="Trajektoria")
    point_trace = go.Scatter(x=[y[0, 0]], y=[y[0, 1]], mode="markers", marker=dict(size=10, color="crimson"), name="Stan biezacy")

    data = [free_state, start_trace, line_trace, point_trace]

    frames = [
        go.Frame(
            data=[
                go.Scatter(x=y[:k + 1, 0], y=y[:k + 1, 1]),
                go.Scatter(x=[y[k, 0]], y=[y[k, 1]]),
            ],
            traces=[2, 3],
            name=str(k),
        )
        for k in idx
    ]

    fig = go.Figure(data=data, frames=frames)
    fig.update_layout(
        title=title,
        xaxis_title="S",
        yaxis_title="I",
        xaxis=dict(range=[0, N * 1.02]),
        yaxis=dict(range=[0, N * 1.02]),
        updatemenus=_play_pause_menu(),
        sliders=_slider([str(k) for k in idx], [f"{t[k]:.0f}" for k in idx], prefix="t = "),
        margin=dict(t=60, b=80),
    )

    return fig
