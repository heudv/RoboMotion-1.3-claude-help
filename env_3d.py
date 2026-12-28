"""Einfache 3D-Roboter-Umgebung (ohne komplizierte Physik-Engine)."""

import math
import numpy as np


class SimpleRobot3D:
    def __init__(self, max_steps: int = 200, dt: float = 0.05):
        self.max_steps = max_steps
        self.dt = dt
        self.obs_dim = 10  # z, roll, pitch, vx, vy, vz + 4 Gelenkwinkel
        self.act_dim = 4   # 4 Bein-Gelenke
        self.reset()

    def reset(self):
        self.step_count = 0
        self.pos = np.array([0.0, 0.0, 0.5], dtype=np.float32)
        self.vel = np.zeros(3, dtype=np.float32)
        self.angles = np.zeros(2, dtype=np.float32)  # roll, pitch
        self.joints = np.zeros(4, dtype=np.float32)
        return self._get_obs()

    def _get_obs(self):
        return np.concatenate([
            [self.pos[2]],
            self.angles,
            self.vel,
            self.joints,
        ]).astype(np.float32)

    def step(self, action):
        self.step_count += 1
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)

        # Gelenke bewegen sich in Richtung der Aktion
        joint_vel = (act - self.joints) * 5.0
        self.joints = np.clip(self.joints + joint_vel * self.dt, -1.0, 1.0)

        # Einfacher Vortrieb in 3D aus den Beinbewegungen
        thrust = float(np.sum(np.abs(joint_vel)) * 0.45)
        side_force = float((joint_vel[0] - joint_vel[1]) * 0.1)
        vertical_spring = (0.5 - self.pos[2]) * 12.0 - self.vel[2] * 3.0

        self.vel[0] += (thrust - 0.8 * self.vel[0]) * self.dt
        self.vel[1] += (side_force - 1.2 * self.vel[1]) * self.dt
        self.vel[2] += vertical_spring * self.dt

        self.pos += self.vel * self.dt
        self.pos[2] = max(0.1, self.pos[2])

        # Leichte 3D-Kippbewegung
        self.angles[0] = 0.08 * math.sin(self.step_count * 0.2) * side_force
        self.angles[1] = 0.06 * math.cos(self.step_count * 0.2)

        # Belohnung: Vorwärtsbewegung + aufrecht bleiben
        reward = float(self.vel[0] - 0.2 * abs(self.pos[1]) - 0.02 * np.sum(act ** 2))
        done = self.step_count >= self.max_steps
        return self._get_obs(), reward, done, {"x": float(self.pos[0])}
