"""Messen, wie gut der Roboter läuft: mit und ohne Gelerntes."""

import numpy as np

from .env import CONTROL_DT, WalkEnv
from .policy import Policy, no_correction

TASKS = [("vorwärts 0,6 m/s", (0.6, 0.0)), ("schnell 0,8 m/s", (0.8, 0.0)),
         ("rückwärts 0,3 m/s", (-0.3, 0.0)), ("Kurve", (0.4, 1.0)), ("auf der Stelle drehen", (0.0, 1.2))]


def evaluate(policy, terrain="flat", command=(0.6, 0.0), robots=64, seconds=6.0, push=0.0, seed=7):
    """Gibt (Anteil ohne Sturz, Tempofehler m/s, Drehfehler rad/s) zurück."""
    env = WalkEnv(robots, terrain, seed, max_steps=10**9)
    env.command[:] = command
    env.phase[:] = env.rng.random(robots)
    alive = np.ones(robots, bool)
    speed_error, turn_error = [], []
    obs = env.observe()
    total = int(seconds / CONTROL_DT)
    for t in range(total):
        if push and t == total // 2:
            angle = env.rng.uniform(0, 2 * np.pi, robots)
            env.sim.vel[:, 0] += push * np.cos(angle)
            env.sim.vel[:, 1] += push * np.sin(angle)
        obs, _, _, fallen = env.step(policy(obs))
        alive &= ~fallen
        if t > total // 4 and alive.any():
            v, w = env.sim.body_velocity()[alive], env.sim.body_omega()[alive]
            speed_error.append(np.hypot(v[:, 0] - command[0], v[:, 1]).mean())
            turn_error.append(np.abs(w[:, 2] - command[1]).mean())
    return alive.mean(), float(np.mean(speed_error or [np.nan])), float(np.mean(turn_error or [np.nan]))


def report():
    learned = Policy()
    print(f"{'Aufgabe':34s} {'nur Trab-Muster':>24s} {'mit Gelerntem':>24s}")
    print(f"{'':34s} {'steht  Tempof. Drehf.':>24s} {'steht  Tempof. Drehf.':>24s}")
    rows = [(f"{name} ({ground})", dict(terrain=ground, command=cmd))
            for ground in ("flat", "bumps") for name, cmd in TASKS]
    rows += [("Stufen", dict(terrain="steps")), ("Rampe", dict(terrain="ramp")),
             ("Schubs mit 0,6 m/s", dict(push=0.6))]
    for name, kwargs in rows:
        cells = []
        for policy in (no_correction, learned):
            ok, speed, turn = evaluate(policy, **kwargs)
            cells.append(f"{ok:6.0%}  {speed:6.2f}  {turn:5.2f}")
        print(f"{name:34s} {cells[0]:>24s} {cells[1]:>24s}")
