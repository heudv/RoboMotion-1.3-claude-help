"""Lauf-Umgebung: festes Trab-Muster plus gelernte Korrektur, folgt Fahrbefehlen.

Befehl = (Tempo vorwärts in m/s, Drehrate in rad/s).
Aktion  = Verschiebung jedes Fußes gegenüber dem Trab-Muster (12 Werte in [-1, 1]).
"""

import numpy as np

from .physics import DT, HIPS, STAND_HEIGHT, Quadrupeds, clamp_to_reach
from .terrain import TERRAINS

SUBSTEPS = 5                     # 50 Entscheidungen pro Sekunde
CONTROL_DT = DT * SUBSTEPS
GAIT_FREQUENCY = 2.5             # Schritte pro Sekunde
PHASE_OFFSET = np.array([0.0, 0.5, 0.5, 0.0])  # Trab: Diagonalen gemeinsam
STANCE = 0.55                    # Anteil eines Schritts am Boden
SWING_HEIGHT = 0.07
ACTION_SCALE = np.array([0.08, 0.05, 0.05])
MAX_SPEED, MAX_TURN = 0.8, 1.5
OBS_DIM, ACT_DIM = 42, 12


def gait_targets(phase, command, height):
    """Fußziele des Trab-Musters in Rumpfkoordinaten (n,4,3)."""
    n = len(phase)
    leg_phase = (phase[:, None] + PHASE_OFFSET) % 1.0
    # Geschwindigkeit, mit der sich jede Hüfte bewegen soll (Vorwärts + Drehen)
    vx = command[:, 0, None] - command[:, 1, None] * HIPS[:, 1]
    vy = command[:, 1, None] * HIPS[:, 0]
    stride = np.stack([vx, vy], axis=2) * (STANCE / GAIT_FREQUENCY)
    stance = leg_phase < STANCE
    s = np.where(stance, leg_phase / STANCE, (leg_phase - STANCE) / (1 - STANCE))
    along = np.where(stance, 0.5 - s, -0.5 + s * s * (3 - 2 * s))
    moving = (np.abs(command).sum(1) > 0.03)[:, None]
    lift = np.where(stance, 0.0, SWING_HEIGHT * np.sin(np.pi * s)) * moving
    feet = np.tile(HIPS, (n, 1, 1))
    feet[..., :2] += stride * along[..., None]
    feet[..., 2] = -height[:, None] + lift
    return feet


class WalkEnv:
    def __init__(self, n=1, terrain="flat", seed=0, max_steps=400, training=False):
        self.n, self.max_steps, self.training = n, max_steps, training
        self.rng = np.random.default_rng(seed)
        self.sim = Quadrupeds(n, TERRAINS[terrain])
        self.phase = np.zeros(n)
        self.command = np.zeros((n, 2))
        self.height = np.full(n, STAND_HEIGHT)
        self.last_action = np.zeros((n, ACT_DIM))
        self.t = np.zeros(n, dtype=int)
        self.reset(np.arange(n))

    def reset(self, idx=None, **pose):
        idx = np.arange(self.n) if idx is None else idx
        self.sim.reset(idx, **pose)
        self.phase[idx] = self.rng.random(len(idx)) if self.training else 0.0
        self.last_action[idx] = 0
        self.t[idx] = 0
        if self.training:
            self.random_command(idx)
        return self.observe()

    def random_command(self, idx):
        k = len(idx)
        cmd = np.stack([self.rng.uniform(-0.3, MAX_SPEED, k),
                        self.rng.uniform(-MAX_TURN, MAX_TURN, k)], axis=1)
        cmd[self.rng.random(k) < 0.1] = 0.0  # manchmal stehen bleiben
        self.command[idx] = cmd
        self.height[idx] = self.rng.uniform(0.24, STAND_HEIGHT, k)

    def observe(self):
        s = self.sim
        rel = (s.feet - HIPS).reshape(self.n, 12)
        rel[:, 2::3] += self.height[:, None]
        angle = 2 * np.pi * self.phase
        return np.concatenate([
            s.rot[:, 2], s.body_velocity(), s.body_omega() * 0.25,
            self.command, (s.height() - self.height)[:, None] * 5,
            rel * 8, s.contact, np.sin(angle)[:, None], np.cos(angle)[:, None],
            self.last_action,
        ], axis=1).astype(np.float32)

    def step(self, action):
        action = np.clip(action, -1.0, 1.0).reshape(self.n, ACT_DIM)
        offset = action.reshape(self.n, 4, 3) * ACTION_SCALE
        for _ in range(SUBSTEPS):
            self.phase = (self.phase + GAIT_FREQUENCY * DT) % 1.0
            targets = gait_targets(self.phase, self.command, self.height) + offset
            self.sim.substep(clamp_to_reach(targets))
        self.t += 1

        s = self.sim
        v, w = s.body_velocity(), s.body_omega()
        speed_error = (v[:, 0] - self.command[:, 0]) ** 2 + v[:, 1] ** 2
        reward = (1.5 * np.exp(-speed_error / 0.06)
                  + 0.8 * np.exp(-((w[:, 2] - self.command[:, 1]) ** 2) / 0.2)
                  - 2.0 * (1 - s.rot[:, 2, 2])
                  - 8.0 * (s.height() - self.height) ** 2
                  - 0.3 * v[:, 2] ** 2 - 0.03 * (w[:, 0] ** 2 + w[:, 1] ** 2)
                  - 0.03 * (action ** 2).mean(1)
                  - 0.05 * ((action - self.last_action) ** 2).mean(1))
        self.last_action = action.astype(float)
        fallen = s.fallen()
        done = fallen | (self.t >= self.max_steps)
        return self.observe(), reward, done, fallen
