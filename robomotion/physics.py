"""Vierbeiner-Physik für viele Roboter gleichzeitig (nur NumPy).

Modell: ein starrer Rumpf (6 Freiheitsgrade) und vier Füße mit je drei Gelenken.
Die Füße drücken über Feder und Dämpfer auf den Boden und haften durch Reibung.
Nur diese Bodenkräfte bewegen den Rumpf: wer nicht richtig auftritt, kommt nicht voran.
Vereinfachungen: Die Beine haben keine Masse, der Rumpf kollidiert nicht mit dem Boden.
"""

import numpy as np

MASS = 8.0
INERTIA = np.array([0.08, 0.20, 0.24])   # kg m^2 um x, y, z
GRAVITY = np.array([0.0, 0.0, -9.81])
UPPER = LOWER = 0.20                     # Ober- und Unterschenkel (m)
HIPS = np.array([[0.22, 0.14, 0.0], [0.22, -0.14, 0.0],
                 [-0.22, 0.14, 0.0], [-0.22, -0.14, 0.0]])  # VL, VR, HL, HR
STAND_HEIGHT = 0.32
DT = 0.004
FOOT_SPEED = 2.5                         # schnellste Fußbewegung (m/s)
FOOT_TAU = 0.015
K_GROUND, D_GROUND, K_SLIP, FRICTION = 3000.0, 60.0, 200.0, 0.9


def rotation_from_vector(v):
    """Rotationsmatrizen (n,3,3) aus Drehvektoren (n,3), Formel von Rodrigues."""
    angle = np.linalg.norm(v, axis=1)
    axis = v / np.maximum(angle, 1e-12)[:, None]
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    zero = np.zeros_like(x)
    K = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=1).reshape(-1, 3, 3)
    s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def cross(a, b):
    return np.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
                     a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], axis=-1)


def clamp_to_reach(feet):
    """Hält Fußziele (n,4,3, Rumpfkoordinaten) in Reichweite der Beine."""
    rel = feet - HIPS
    length = np.linalg.norm(rel, axis=2, keepdims=True)
    limited = np.clip(length, 0.12, UPPER + LOWER - 0.005)
    return HIPS + rel * limited / np.maximum(length, 1e-9)


def leg_angles(feet):
    """Inverse Kinematik: (Abspreizen, Hüfte, Knie) je Bein, Form (n,4,3)."""
    rel = feet - HIPS
    x, y, z = rel[..., 0], rel[..., 1], rel[..., 2]
    abduction = np.arctan2(y, -z)
    down = np.hypot(y, z)
    cos_knee = np.clip((x**2 + down**2 - UPPER**2 - LOWER**2) / (2 * UPPER * LOWER), -1, 1)
    knee = -np.arccos(cos_knee)
    hip = np.arctan2(-x, down) - np.arctan2(LOWER * np.sin(knee), UPPER + LOWER * np.cos(knee))
    return np.stack([abduction, hip, knee], axis=-1)


def leg_points(angles):
    """Vorwärtskinematik: Knie und Fuß je Bein in Rumpfkoordinaten."""
    a, h, k = angles[..., 0], angles[..., 1], angles[..., 2]

    def point(x, down):
        return HIPS + np.stack([x, down * np.sin(a), -down * np.cos(a)], axis=-1)

    kx, kd = -UPPER * np.sin(h), UPPER * np.cos(h)
    return point(kx, kd), point(kx - LOWER * np.sin(h + k), kd + LOWER * np.cos(h + k))


class Quadrupeds:
    """n unabhängige Roboter auf demselben Untergrund."""

    def __init__(self, n, terrain):
        self.n, self.terrain = n, terrain
        self.pos = np.zeros((n, 3))
        self.vel = np.zeros((n, 3))
        self.rot = np.tile(np.eye(3), (n, 1, 1))
        self.omega = np.zeros((n, 3))  # Drehrate in Weltkoordinaten
        self.feet = np.zeros((n, 4, 3))
        self.contact = np.zeros((n, 4), dtype=bool)
        self.reset(np.arange(n))

    def reset(self, idx, xy=(0.0, 0.0), yaw=0.0):
        self.pos[idx, :2] = xy
        x, y = self.pos[idx, 0], self.pos[idx, 1]
        self.pos[idx, 2] = self.terrain(x, y) + STAND_HEIGHT
        self.vel[idx] = 0
        self.omega[idx] = 0
        turn = np.zeros((len(idx), 3))
        turn[:, 2] = yaw
        self.rot[idx] = rotation_from_vector(turn)
        self.feet[idx] = HIPS + [0.0, 0.0, -STAND_HEIGHT]
        self.contact[idx] = True

    def substep(self, targets):
        """Ein Physikschritt. `targets` sind Fußziele in Rumpfkoordinaten."""
        speed = (targets - self.feet) / FOOT_TAU
        norm = np.linalg.norm(speed, axis=2, keepdims=True)
        speed *= np.minimum(1.0, FOOT_SPEED / np.maximum(norm, 1e-9))
        self.feet += speed * DT

        back = self.rot.transpose(0, 2, 1)
        arm = self.feet @ back                     # Hebelarm in der Welt (n,4,3)
        foot_pos = self.pos[:, None] + arm
        foot_vel = self.vel[:, None] + cross(self.omega[:, None], arm) + speed @ back
        depth = self.terrain(foot_pos[..., 0], foot_pos[..., 1]) - foot_pos[..., 2]
        self.contact = depth > 0

        normal = np.where(self.contact, K_GROUND * depth - D_GROUND * foot_vel[..., 2], 0.0)
        normal = np.clip(normal, 0.0, 200.0)
        slide = -K_SLIP * foot_vel[..., :2]
        size = np.linalg.norm(slide, axis=2)
        slide *= np.minimum(1.0, FRICTION * normal / np.maximum(size, 1e-9))[..., None]
        force = np.concatenate([slide, normal[..., None]], axis=2)

        self.vel += (force.sum(1) / MASS + GRAVITY) * DT
        torque = cross(arm, force).sum(1)
        body_torque = np.einsum("nij,ni->nj", self.rot, torque)
        inertia = (self.rot * INERTIA) @ back
        spin = cross(self.omega, np.einsum("nij,nj->ni", inertia, self.omega))
        spin_body = np.einsum("nij,ni->nj", self.rot, spin)
        self.omega += np.einsum("nij,nj->ni", self.rot, (body_torque - spin_body) / INERTIA) * DT
        self.pos += self.vel * DT
        self.rot = rotation_from_vector(self.omega * DT) @ self.rot

    def body_velocity(self):
        return np.einsum("nij,ni->nj", self.rot, self.vel)

    def body_omega(self):
        return np.einsum("nij,ni->nj", self.rot, self.omega)

    def height(self):
        return self.pos[:, 2] - self.terrain(self.pos[:, 0], self.pos[:, 1])

    def yaw(self):
        return np.arctan2(self.rot[:, 1, 0], self.rot[:, 0, 0])

    def fallen(self):
        return (self.rot[:, 2, 2] < 0.5) | (self.height() < 0.12)
