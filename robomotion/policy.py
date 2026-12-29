"""Das gelernte Netz, ausgeführt nur mit NumPy (kein PyTorch nötig)."""

from pathlib import Path

import numpy as np

DEFAULT_MODEL = Path(__file__).parent / "models" / "walker.npz"


class Policy:
    def __init__(self, path=DEFAULT_MODEL):
        data = np.load(path)
        self.mean, self.std = data["obs_mean"], data["obs_std"]
        self.layers = [(data[f"w{i}"], data[f"b{i}"]) for i in range(int(data["layers"]))]

    def __call__(self, obs):
        x = np.clip((obs - self.mean) / self.std, -5, 5)
        for w, b in self.layers[:-1]:
            x = np.tanh(x @ w.T + b)
        w, b = self.layers[-1]
        return np.clip(x @ w.T + b, -1, 1)


def no_correction(obs):
    """Nur das feste Trab-Muster, ohne Gelerntes (zum Vergleichen)."""
    return np.zeros((len(obs), 12))
