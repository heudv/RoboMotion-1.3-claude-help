"""Greifen mit Tast- und Rutschsensor (die Regeln aus RoboMotion 1.3)."""

import numpy as np

MAX_OPEN = 0.10    # Greiferöffnung (m)
MAX_FORCE = 20.0   # größte Greifkraft (N)


class Item:
    """Ein Objekt am Boden mit zufälliger Größe, Masse und Glätte."""

    def __init__(self, rng, xy):
        self.xy = np.array(xy, dtype=float)
        self.radius = rng.uniform(0.02, 0.04)
        self.mass = rng.uniform(0.05, 0.5)
        self.friction = rng.uniform(0.3, 0.9)

    @property
    def needed_force(self):
        return self.mass * 9.81 / (2 * self.friction)


def measure(rng, item, looks=10, noise=0.01):
    """Kamera: Position mit Messfehler, mehrfach gemessen und gemittelt."""
    return item.xy + rng.normal(0, noise, (looks, 2)).mean(0)


def close(rng, item, offset):
    """Greifer schließen. `offset` = (vor, seitlich) zwischen Hand und Objekt. True = gefühlt."""
    forward, side = offset
    if abs(forward) < 0.6 * item.radius and abs(side) < MAX_OPEN / 2 - item.radius:
        return True
    item.xy += rng.uniform(-0.03, 0.03, 2)  # daneben: Objekt wird verschoben
    return False


def lift(item, force=5.0, adjust=True, steps=20):
    """Anheben. Gibt (hält, Kraft) zurück; bei `adjust` wird bei Rutschen fester gedrückt."""
    slip = 0.0
    for _ in range(steps):
        if force < item.needed_force:
            slip += 0.005
            if adjust:
                force = min(force * 1.4, MAX_FORCE)
        if slip > 0.03:
            return False, force
    return True, force


def success_rate(n=5000, looks=10, attempts=4, adjust=True, seed=0):
    rng = np.random.default_rng(seed)
    wins = 0
    for _ in range(n):
        item = Item(rng, (rng.uniform(0.3, 0.6), rng.uniform(-0.25, 0.25)))
        for _ in range(attempts):
            hand = measure(rng, item, looks)
            if close(rng, item, item.xy - hand) and lift(item, adjust=adjust)[0]:
                wins += 1
                break
    return wins / n


def report():
    rows = [("Einfacher Griff", dict(looks=1, attempts=1, adjust=False)),
            ("+ mehrfach messen", dict(attempts=1, adjust=False)),
            ("+ Kraft anpassen", dict(attempts=1)),
            ("+ neu versuchen", {})]
    for name, settings in rows:
        print(f"{name:22s} {success_rate(**settings):6.1%}")
