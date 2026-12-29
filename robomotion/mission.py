"""Die Mission: Objekte suchen, hinlaufen, greifen, zum Sammelplatz tragen, ablegen."""

import math

import numpy as np

from . import arm, grasp, planner
from .env import CONTROL_DT, WalkEnv
from .physics import STAND_HEIGHT, leg_angles, leg_points
from .policy import Policy
from .terrain import TERRAINS

CROUCH = 0.25
DROP = np.array([0.0, 1.6])
STAND_OFF = 0.36   # so weit vor dem Objekt bleibt der Roboter stehen


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def make_scene(rng, objects=3, obstacles=4):
    """Zufällige Hindernisse und Objekte mit genug Abstand zueinander."""
    taken, blocks, items = [(0.0, 0.0), tuple(DROP)], [], []

    def place(clearance):
        for _ in range(2000):
            p = (rng.uniform(0.6, 3.8), rng.uniform(-1.8, 1.8))
            if all(math.dist(p, q) > clearance for q in taken):
                taken.append(p)
                return p
        raise RuntimeError("Kein freier Platz mehr: weniger Objekte oder Hindernisse wählen")

    for _ in range(obstacles):
        x, y = place(1.0)
        blocks.append((x, y, rng.uniform(0.1, 0.22)))
    for _ in range(objects):
        items.append(grasp.Item(rng, place(0.8)))
    return blocks, items


class Mission:
    def __init__(self, seed=1, terrain="bumps", objects=3, obstacles=4, policy=None, record=True):
        self.rng = np.random.default_rng(seed)
        self.terrain = TERRAINS[terrain]
        self.terrain_name = terrain
        self.env = WalkEnv(1, terrain, seed, max_steps=10**9)
        self.policy = policy or Policy()
        self.obstacles, self.items = make_scene(self.rng, objects, obstacles)
        self.record, self.frames, self.log = record, [], []
        self.hand, self.held = arm.PARK.copy(), None
        self.done_items = [False] * objects
        self.status, self.ticks, self.fell = "Start", 0, False
        self.clearance = math.inf

    # ---------- Grundbausteine ----------
    def position(self):
        return self.env.sim.pos[0, :2].copy()

    def to_world(self, point):
        return self.env.sim.pos[0] + self.env.sim.rot[0] @ point

    def to_body(self, point):
        return self.env.sim.rot[0].T @ (point - self.env.sim.pos[0])

    def tick(self, speed=0.0, turn=0.0, height=STAND_HEIGHT):
        """Ein Regelschritt (20 ms)."""
        env = self.env
        env.command[0] = speed, turn
        env.height[0] += np.clip(height - env.height[0], -0.15 * CONTROL_DT, 0.15 * CONTROL_DT)
        standing = speed == 0 and turn == 0  # im Stand ruhig bleiben, nicht tippeln
        env.step(np.zeros((1, 12)) if standing else self.policy(env.observe()))
        self.ticks += 1
        if env.sim.fallen()[0]:
            self.fell = True
            raise RuntimeError("Roboter ist gestürzt")
        here = self.position()
        for x, y, r in self.obstacles:
            self.clearance = min(self.clearance, math.dist(here, (x, y)) - r)
        if self.held is not None:
            self.held.xy = self.to_world(self.hand)[:2]
        if self.record and self.ticks % 2 == 0:
            self.save_frame()

    def say(self, text):
        self.status = text
        self.log.append(f"{self.ticks * CONTROL_DT:6.1f} s  {text}")

    # ---------- Laufen ----------
    def walk_to(self, goal, tolerance=0.08, timeout=60.0):
        path = planner.plan(self.position(), goal, self.obstacles)
        if path is None:
            return False
        next_point = 1
        for _ in range(int(timeout / CONTROL_DT)):
            here = self.position()
            last = next_point == len(path) - 1
            distance = math.dist(here, path[next_point])
            if distance < (tolerance if last else 0.15):
                if last:
                    return True
                next_point += 1
                continue
            error = wrap(math.atan2(*(path[next_point] - here)[::-1]) - self.env.sim.yaw()[0])
            turn = float(np.clip(2.5 * error, -1.5, 1.5))
            speed = 0.6 * max(0.0, math.cos(error)) ** 4
            if last:
                speed = min(speed, 0.08 + distance)
            self.tick(speed, turn)
        return False

    def face(self, target, height=STAND_HEIGHT):
        for _ in range(int(8 / CONTROL_DT)):
            error = wrap(math.atan2(*(target - self.position())[::-1]) - self.env.sim.yaw()[0])
            if abs(error) < 0.08:
                break
            self.tick(0.0, float(np.clip(2.5 * error, -1.2, 1.2)), height)

    def approach(self, target):
        """Vor das Ziel laufen und sich ihm zuwenden."""
        here = self.position()
        direction = target - here
        direction /= max(np.linalg.norm(direction), 1e-9)
        for angle in (0.0, 0.8, -0.8, 1.6, -1.6, 2.4, -2.4, math.pi):
            c, s = math.cos(angle), math.sin(angle)
            spot = target - STAND_OFF * np.array([c * direction[0] - s * direction[1],
                                                  s * direction[0] + c * direction[1]])
            if not planner.blocked(spot, self.obstacles) and self.walk_to(spot):
                self.face(target)
                for _ in range(int(3 / CONTROL_DT)):  # Abstand nachregeln
                    gap = math.dist(self.position(), target) - STAND_OFF
                    if abs(gap) < 0.05:
                        break
                    self.tick(float(np.clip(1.5 * gap, -0.2, 0.2)))
                return True
        return False

    def crouch(self, height):
        for _ in range(int(0.9 / CONTROL_DT)):
            self.tick(height=height)

    def move_hand(self, goal, seconds=0.7, height=CROUCH, world=False):
        """Hand weich bewegen. Mit `world=True` wird das Ziel laufend nachgeführt."""
        start = self.hand.copy()
        steps = int(seconds / CONTROL_DT)
        for i in range(1, steps + 1):
            t = i / steps
            target = self.to_body(goal) if world else goal
            self.hand = start + (target - start) * t * t * (3 - 2 * t)
            self.tick(height=height)

    # ---------- Greifen ----------
    def pick(self, item, attempts=4):
        self.crouch(CROUCH)
        ground = lambda xy: np.array([*xy, float(self.terrain(*xy)) + item.radius])
        for attempt in range(1, attempts + 1):
            seen = grasp.measure(self.rng, item)
            aim = self.to_body(ground(seen))
            if not arm.reachable(aim):
                self.say("Zu weit weg, ich stelle mich neu hin")
                return False
            spot = ground(seen)
            self.move_hand(spot + [0, 0, 0.09], world=True)
            self.move_hand(spot, 0.5, world=True)
            aim = self.to_body(spot)
            # Wie weit liegt die Hand wirklich neben dem Objekt? (entlang / quer zum Arm)
            miss = (self.to_body(ground(item.xy)) - self.hand)[:2]
            yaw = math.atan2(aim[1] - arm.BASE[1], aim[0] - arm.BASE[0])
            offset = (miss @ [math.cos(yaw), math.sin(yaw)], miss @ [-math.sin(yaw), math.cos(yaw)])
            if grasp.close(self.rng, item, offset):
                holds, force = grasp.lift(item)
                if holds:
                    self.held = item
                    self.say(f"Gegriffen (Versuch {attempt}, {force:.0f} N)")
                    self.move_hand(arm.PARK, 0.9)
                    return True
                self.say("Abgerutscht")
            else:
                self.say(f"Daneben gegriffen (Versuch {attempt})")
            self.move_hand(spot + [0, 0, 0.12], 0.4, world=True)
        self.move_hand(arm.PARK, 0.7)
        return False

    def place(self, slot):
        target = DROP + [0.0, (slot - 1) * 0.12]
        if not self.approach(target):
            return False
        self.crouch(CROUCH)
        item = self.held
        spot = np.array([*target, float(self.terrain(*target)) + item.radius])
        if not arm.reachable(self.to_body(spot)):
            return False
        self.move_hand(spot + [0, 0, 0.09], world=True)
        self.move_hand(spot, 0.5, world=True)
        item.xy = self.to_world(self.hand)[:2]
        self.held = None
        self.move_hand(arm.PARK, 0.8)
        return True

    # ---------- Ablauf ----------
    def run(self):
        delivered = 0
        try:
            left = list(range(len(self.items)))
            while left:
                i = min(left, key=lambda k: math.dist(self.position(), self.items[k].xy))
                left.remove(i)
                item = self.items[i]
                self.say(f"Gehe zu Objekt {i + 1}")
                got = False
                for _ in range(2):
                    if self.approach(item.xy) and self.pick(item):
                        got = True
                        break
                if not got:
                    self.say(f"Objekt {i + 1} aufgegeben")
                    self.crouch(STAND_HEIGHT)
                    continue
                self.crouch(STAND_HEIGHT)
                self.say(f"Trage Objekt {i + 1} zum Sammelplatz")
                if self.place(delivered):
                    delivered += 1
                    self.done_items[i] = True
                    self.say(f"Objekt {i + 1} abgelegt")
                self.crouch(STAND_HEIGHT)
            self.say(f"Fertig: {delivered} von {len(self.items)} abgeliefert")
            for _ in range(50):
                self.tick()
        except RuntimeError as error:
            self.say(str(error))
        return {"delivered": delivered, "objects": len(self.items), "fell": self.fell,
                "seconds": round(self.ticks * CONTROL_DT, 1), "clearance": float(self.clearance),
                "log": self.log}

    def save_frame(self):
        sim = self.env.sim
        knees, _ = leg_points(leg_angles(sim.feet))
        world = lambda p: [round(float(v), 3) for v in self.to_world(p)]
        hand_angles = arm.inverse(self.hand)
        joint = arm.points(hand_angles)[1] if hand_angles else arm.BASE
        self.frames.append({
            "p": [round(float(v), 3) for v in sim.pos[0]],
            "r": [round(float(v), 3) for v in sim.rot[0].ravel()],
            "k": [world(p) for p in knees[0]],
            "f": [world(p) for p in sim.feet[0]],
            "a": [world(arm.BASE), world(joint), world(self.hand)],
            "o": [[round(float(i.xy[0]), 3), round(float(i.xy[1]), 3),
                   round(world(self.hand)[2] if i is self.held else float(self.terrain(*i.xy)) + i.radius, 3)]
                  for i in self.items],
            "s": self.status,
        })
