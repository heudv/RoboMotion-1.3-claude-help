"""Greifarm auf dem Rücken: Drehsockel plus zwei Glieder (baut auf der 2D-Kinematik von RoboMotion Lab auf)."""

import math

import numpy as np

BASE = np.array([0.12, 0.0, 0.07])   # Befestigung am Rumpf
LINK1 = LINK2 = 0.26
PARK = np.array([0.16, 0.0, 0.16])   # Ruhelage der Hand (Rumpfkoordinaten)


def reachable(target):
    d = np.linalg.norm(np.asarray(target) - BASE)
    return abs(LINK1 - LINK2) + 0.04 <= d <= LINK1 + LINK2


def inverse(target):
    """(Sockeldrehung, Schulter, Ellbogen) für ein Ziel in Rumpfkoordinaten, sonst None."""
    x, y, z = np.asarray(target) - BASE
    out = math.hypot(x, y)
    cos_elbow = (out**2 + z**2 - LINK1**2 - LINK2**2) / (2 * LINK1 * LINK2)
    if not -1.0 <= cos_elbow <= 1.0:
        return None
    elbow = -math.acos(cos_elbow)  # Ellbogen oben
    shoulder = math.atan2(z, out) - math.atan2(LINK2 * math.sin(elbow), LINK1 + LINK2 * math.cos(elbow))
    return math.atan2(y, x), shoulder, elbow


def points(angles):
    """Sockel, Ellbogen und Hand in Rumpfkoordinaten."""
    yaw, shoulder, elbow = angles
    heading = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    joint = BASE + LINK1 * (math.cos(shoulder) * heading + math.sin(shoulder) * up)
    total = shoulder + elbow
    return BASE, joint, joint + LINK2 * (math.cos(total) * heading + math.sin(total) * up)
