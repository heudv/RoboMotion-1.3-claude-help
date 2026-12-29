"""Untergründe. Jeder ist eine Höhenfunktion h(x, y) und arbeitet mit ganzen Arrays."""

import numpy as np


def flat(x, y):
    return np.zeros(np.shape(x))


def bumps(x, y):
    """Unebener Boden mit bis zu etwa 4 cm Höhenunterschied."""
    h = 0.02 * (np.sin(5.1 * x) * np.cos(4.3 * y) + np.sin(2.3 * x + 3.7 * y))
    return h * np.clip(np.hypot(x, y) - 0.4, 0.0, 1.0)  # am Start eben


def steps(x, y):
    """Flache Stufen (je 2,5 cm) in x-Richtung."""
    return 0.025 * np.clip(np.floor((x - 1.0) / 0.5) + 1, 0, 4)


def ramp(x, y):
    """Rampe mit etwa 7 Grad Steigung."""
    return 0.12 * np.clip(x - 1.0, 0.0, 2.0)


TERRAINS = {"flat": flat, "bumps": bumps, "steps": steps, "ramp": ramp}
