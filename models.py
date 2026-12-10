class Models:
    def __init__(self):
        pass

    def SIR(self, t, y, beta, alpha, N):
        S, I, R = y
        dSdt = -beta * S * I / N
        dIdt = beta * S * I / N - alpha * I
        dRdt = alpha * I
        return [dSdt, dIdt, dRdt]

    def SEIR(self, t, y, beta, gamma, alpha, N):
        S, E, I, R = y
        dSdt = -beta * S * I / N
        dEdt = beta * S * I / N - gamma * E
        dIdt = gamma * E - alpha * I
        dRdt = alpha * I
        return [dSdt, dEdt, dIdt, dRdt]

    def SEIRV(self, t, y, beta, gamma, alpha, nu, N):
        S, E, I, R, V = y
        dSdt = -beta * S * I / N - nu * S
        dEdt = beta * S * I / N - gamma * E
        dIdt = gamma * E - alpha * I
        dRdt = alpha * I
        dVdt = nu * S
        return [dSdt, dEdt, dIdt, dRdt, dVdt]

    def SEIQRV(self, t, y, beta, sigma, theta, kappa, gamma, nu, N):
        S, E, I, Q, R, V = y
        dSdt = -beta * S * I / N - nu * S
        dEdt = beta * S * I / N - sigma * E - theta * E
        dIdt = sigma * E + kappa * Q - gamma * I
        dQdt = theta * E - kappa * Q
        dRdt = gamma * I
        dVdt = nu * S
        return [dSdt, dEdt, dIdt, dQdt, dRdt, dVdt]

    def R0(self, beta, removal_rate):
        return beta / removal_rate


models = Models()

MODELS = {
    "SIR": {
        "func": models.SIR,
        "states": ["S", "I", "R"],
        "params": [
            {"name": "beta", "symbol": r"\beta", "default": 0.4, "min": 0.0, "max": 2.0, "step": 0.01},
            {"name": "alpha", "symbol": r"\alpha", "default": 0.1, "min": 0.01, "max": 2.0, "step": 0.01},
        ],
        "r0_params": ["beta", "alpha"],
    },
    "SEIR": {
        "func": models.SEIR,
        "states": ["S", "E", "I", "R"],
        "params": [
            {"name": "beta", "symbol": r"\beta", "default": 0.4, "min": 0.0, "max": 2.0, "step": 0.01},
            {"name": "gamma", "symbol": r"\gamma", "default": 0.2, "min": 0.01, "max": 2.0, "step": 0.01},
            {"name": "alpha", "symbol": r"\alpha", "default": 0.1, "min": 0.01, "max": 2.0, "step": 0.01},
        ],
        "r0_params": ["beta", "alpha"],
    },
    "SEIRV": {
        "func": models.SEIRV,
        "states": ["S", "E", "I", "R", "V"],
        "params": [
            {"name": "beta", "symbol": r"\beta", "default": 0.4, "min": 0.0, "max": 2.0, "step": 0.01},
            {"name": "gamma", "symbol": r"\gamma", "default": 0.2, "min": 0.01, "max": 2.0, "step": 0.01},
            {"name": "alpha", "symbol": r"\alpha", "default": 0.1, "min": 0.01, "max": 2.0, "step": 0.01},
            {"name": "nu", "symbol": r"\nu", "default": 0.01, "min": 0.0, "max": 1.0, "step": 0.001},
        ],
        "r0_params": ["beta", "alpha"],
    },
    "SEIQRV": {
        "func": models.SEIQRV,
        "states": ["S", "E", "I", "Q", "R", "V"],
        "params": [
            {"name": "beta", "symbol": r"\beta", "default": 0.4, "min": 0.0, "max": 2.0, "step": 0.01},
            {"name": "sigma", "symbol": r"\sigma", "default": 0.2, "min": 0.01, "max": 2.0, "step": 0.01},
            {"name": "theta", "symbol": r"\theta", "default": 0.1, "min": 0.0, "max": 2.0, "step": 0.01},
            {"name": "kappa", "symbol": r"\kappa", "default": 0.1, "min": 0.01, "max": 2.0, "step": 0.01},
            {"name": "gamma", "symbol": r"\gamma", "default": 0.1, "min": 0.01, "max": 2.0, "step": 0.01},
            {"name": "nu", "symbol": r"\nu", "default": 0.01, "min": 0.0, "max": 1.0, "step": 0.001},
        ],
        "r0_params": ["beta", "gamma"],
    },
}
