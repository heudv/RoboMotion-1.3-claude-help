"""Greifen für RoboMotion 1.3: Objekt suchen, greifen, prüfen, anheben.

Vereinfachte Physik ohne Engine. Feste Regeln, kein Training nötig.
"""

import numpy as np

MAX_OPEN = 0.10   # Greiferöffnung (m)
MAX_FORCE = 20.0  # größte Greifkraft (N)
LIFT = 0.20       # Hubhöhe (m)


class GraspWorld:
    """Ein zufälliges Objekt am Boden und ein Greifer mit Tast- und Rutschsensor."""

    def __init__(self, rng, noise=0.01):
        self.rng, self.noise = rng, noise
        self.obj = np.array([rng.uniform(0.3, 0.6), rng.uniform(-0.25, 0.25)])
        self.radius = rng.uniform(0.02, 0.04)
        mass, friction = rng.uniform(0.05, 0.5), rng.uniform(0.3, 0.9)
        self.needed_force = mass * 9.81 / (2 * friction)
        self.height = 0.0

    def camera(self):
        """Gemessene Objektposition mit Messfehler."""
        return self.obj + self.rng.normal(0, self.noise, 2)

    def close(self, hand):
        """Greifer an Position `hand` schließen. True = Objekt gefühlt."""
        forward, side = self.obj - hand
        if abs(forward) < 0.6 * self.radius and abs(side) < MAX_OPEN / 2 - self.radius:
            return True
        self.obj += self.rng.uniform(-0.03, 0.03, 2)  # daneben: Objekt wird verschoben
        return False

    def lift(self, force, adjust):
        """Langsam anheben. Bei `adjust` drückt der Greifer fester, sobald es rutscht."""
        slip = 0.0
        for self.height in np.linspace(0, LIFT, 20):
            if force < self.needed_force:
                slip += 0.005
                if adjust:
                    force = min(force * 1.4, MAX_FORCE)
            if slip > 0.03:
                self.height = 0.0  # fallen gelassen
                return False
        return True


def grasp(world, looks=10, attempts=4, adjust=True, force=5.0):
    """Greift das Objekt. Gibt (Erfolg, Anzahl Versuche) zurück."""
    for attempt in range(1, attempts + 1):
        hand = np.mean([world.camera() for _ in range(looks)], axis=0)  # mehrfach messen
        if world.close(hand) and world.lift(force, adjust):
            return True, attempt
    return False, attempts


def success_rate(n=5000, **settings):
    rng = np.random.default_rng(0)
    return np.mean([grasp(GraspWorld(rng), **settings)[0] for _ in range(n)])


if __name__ == "__main__":
    simple = dict(looks=1, attempts=1, adjust=False)
    print(f"Einfacher Griff:            {success_rate(**simple):6.1%}")
    print(f"+ mehrfach messen:          {success_rate(**{**simple, 'looks': 10}):6.1%}")
    print(f"+ Kraft anpassen:           {success_rate(looks=10, attempts=1):6.1%}")
    print(f"+ neu versuchen (1.3):      {success_rate():6.1%}")
