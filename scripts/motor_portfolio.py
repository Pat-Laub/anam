import numpy as np
import pandas as pd


def true_effects(df):
    """Each term's true contribution to the log claim rate."""
    young = 1 / (1 + np.exp((df["ageph"] - 28) / 3))
    return pd.DataFrame({
        "ageph": 0.6 * np.exp(-(df["ageph"] - 18) / 10)
        + 0.0004 * (df["ageph"] - 50) ** 2,
        "bm": 0.06 * df["bm"],
        "power": 0.3 * np.log(df["power"] / 80),
        "fuel": 0.2 * (df["fuel"] == "diesel"),
        "ageph_power": 0.8 * young * np.tanh((df["power"] - 80) / 30),
    })


def motor_portfolio(n, seed):
    """Simulate n motor policies. The factors agec and use have no effect."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "ageph": np.round(18 + 67 * rng.beta(1.8, 2.6, n)),
        "bm": np.minimum(rng.geometric(0.2, n) - 1, 22),
        "power": np.round(np.clip(rng.gamma(9, 9, n), 20, 200)),
        "agec": rng.integers(0, 21, n),
        "fuel": rng.choice(["petrol", "diesel"], n, p=[0.7, 0.3]),
        "use": rng.choice(["private", "work"], n, p=[0.9, 0.1]),
        "expo": rng.uniform(0.2, 1.0, n),
    })
    df["nclaims"] = rng.poisson(df["expo"] * np.exp(-2 + true_effects(df).sum(axis=1)))
    return df
