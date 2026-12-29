"""Baut aus einer Mission eine einzelne HTML-Datei (läuft ohne Internet im Browser)."""

import json
from pathlib import Path

import numpy as np

from .mission import DROP, Mission
from .policy import DEFAULT_MODEL

TEMPLATE = Path(__file__).parent / "web" / "viewer.html"


def policy_data(path=DEFAULT_MODEL):
    data = np.load(path)
    exact = lambda a: np.asarray(a, dtype=float).round(5).tolist()
    n = int(data["layers"])
    return {"mean": exact(data["obs_mean"]), "std": exact(data["obs_std"]),
            "w": [exact(data[f"w{i}"]) for i in range(n)], "b": [exact(data[f"b{i}"]) for i in range(n)]}


def build(mission: Mission, out="mission.html"):
    payload = {"policy": policy_data(), "mission": {
        "ground": mission.terrain_name, "drop": DROP.tolist(),
        "obstacles": [[round(float(v), 3) for v in o] for o in mission.obstacles],
        "radii": [round(float(i.radius), 3) for i in mission.items], "frames": mission.frames}}
    text = TEMPLATE.read_text(encoding="utf-8").replace(
        "/*DATA*/null", json.dumps(payload, separators=(",", ":")))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out
