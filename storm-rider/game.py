"""Rules of Storm Rider. No graphics and no AI here, so it can be tested and simulated on its own."""
import math

import numpy as np

from camera import ZERO_CTRL, Course, FlightCamera, rotation

N_RINGS, RINGS_TO_WIN = 8, 5
RING_R, RING_EVERY = 5.0, 7.0          # units, course seconds between hoops
ORB_R, FIRE_SPEED, ORB_SPEED = 1.6, 90.0, 14.0
MISS_DAMAGE, HIT_DAMAGE = 10, 15
AIM_ASSIST = math.radians(8)           # shots snap to an orb this close to the crosshair
STORM_AFTER = 4                        # rings
TIME_LIMIT = 120.0                     # seconds to get through the course before the storm wins


class Game:
    def __init__(self, seed=1):
        self.seed, self.course = seed, Course(seed)
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self.cam, self.ctrl = FlightCamera(self.course), ZERO_CTRL
        self.hp, self.t, self.state = 100, 0.0, "play"
        self.passed = self.missed = self.kills = self.next_ring = 0
        self.storm, self.hurt, self.cooldown, self.flash = False, 0.0, 0.0, 0.0
        self.orbs, self.fireballs, self.sparks, self.events = [], [], [], ["prompt:calm"]
        self.next_orb = 4.0
        self.rings = []
        for i in range(N_RINGS):               # on the course, shifted sideways so the player has to move
            yaw, pitch, p = self.course.at((i + 1) * RING_EVERY)
            R = rotation(yaw, pitch)
            p = p + R[:, 0] * self.rng.uniform(-9, 9) + R[:, 1] * self.rng.uniform(-3, 3)
            self.rings.append(dict(pos=p, R=R, state="ahead"))

    def shoot(self):
        if self.state == "play" and self.cooldown <= 0:
            self.cooldown = 0.3
            d = self.cam.R[:, 2]
            best = math.cos(AIM_ASSIST)
            for o in self.orbs:
                to = o["pos"] - self.cam.pos
                to = to / np.linalg.norm(to)
                if to @ self.cam.R[:, 2] > best:
                    best, d = to @ self.cam.R[:, 2], to
            self.fireballs.append(dict(pos=self.cam.pos + d * 4, v=d * (FIRE_SPEED + self.course.speed), life=2.0))

    def damage(self, n):
        self.hp, self.hurt = max(0, self.hp - n), 1.0
        if self.hp == 0:
            self.state = "lose"

    def step(self, dt, ctrl=ZERO_CTRL):
        if self.state != "play":
            return
        self.t += dt
        self.cooldown, self.hurt, self.flash = self.cooldown - dt, max(0, self.hurt - 1.5 * dt), max(0, self.flash - 4 * dt)
        if self.t >= TIME_LIMIT:
            self.state = "lose"
            return
        self.ctrl = ctrl
        before = self.cam.pos
        self.cam.step(dt, ctrl)
        self._rings(before, self.cam.pos)
        self._orbs(dt)
        self._fire(dt)
        for s in self.sparks:
            s["pos"], s["life"] = s["pos"] + s["v"] * dt, s["life"] - dt
        self.sparks = [s for s in self.sparks if s["life"] > 0]
        if self.storm and self.rng.random() < dt * .25:
            self.flash = 1.0

    def _rings(self, a, b):
        if self.state != "play" or self.next_ring >= N_RINGS:
            return
        r = self.rings[self.next_ring]
        n = r["R"][:, 2]
        da, db = (a - r["pos"]) @ n, (b - r["pos"]) @ n
        if not (da < 0 <= db):                 # did this step cross the ring's plane?
            return
        hit = a + (b - a) * (da / (da - db))
        if np.linalg.norm(hit - r["pos"]) <= RING_R:
            r["state"], self.passed = "passed", self.passed + 1
            self._burst(r["pos"], (1, .85, .3), 30)
        else:
            r["state"], self.missed = "missed", self.missed + 1
            self.damage(MISS_DAMAGE)
        self.next_ring += 1
        if self.next_ring == STORM_AFTER:
            self.storm = True
            self.events.append("prompt:storm")
        if self.next_ring == N_RINGS and self.state == "play":
            self.state = "win" if self.passed >= RINGS_TO_WIN else "lose"

    def _orbs(self, dt):
        if self.t >= self.next_orb:
            self.next_orb = self.t + (3.5 if self.storm else 5.0)
            # fired at where the player would be without dodging: sidestep/roll away or shoot it
            lead = 4.0
            R = rotation(self.cam.yaw, self.cam.pitch)
            aim = self.cam.predicted(lead, self.ctrl).pos
            start = aim + R[:, 2] * ORB_SPEED * lead + R[:, 0] * self.rng.uniform(-14, 14) - R[:, 1] * self.rng.uniform(-3, 10)
            self.orbs.append(dict(pos=start, v=(aim - start) / lead))
        for o in self.orbs:
            o["pos"] = o["pos"] + o["v"] * dt
            to = self.cam.pos - o["pos"]
            dist = np.linalg.norm(to)
            if dist < ORB_R + 1.2:
                o["dead"] = True
                self.damage(HIT_DAMAGE)
            elif (o["pos"] - self.cam.pos) @ self.cam.R[:, 2] < -5:
                o["dead"] = True               # flew past: dodged
        self.orbs = [o for o in self.orbs if not o.get("dead")]

    def _fire(self, dt):
        for f in self.fireballs:
            d = f["v"] * dt
            L = np.linalg.norm(d)
            for o in self.orbs:                # ray-sphere test over the whole step, so fast shots cannot tunnel
                oc, u = o["pos"] - f["pos"], d / L
                s = max(0, min(L, oc @ u))
                if not o.get("dead") and np.linalg.norm(oc - u * s) < ORB_R + .9:
                    o["dead"], f["life"], self.kills = True, 0, self.kills + 1
                    self._burst(o["pos"], (1, .4, .15), 24)
                    break
            f["pos"], f["life"] = f["pos"] + d, f["life"] - dt
        self.orbs = [o for o in self.orbs if not o.get("dead")]
        self.fireballs = [f for f in self.fireballs if f["life"] > 0]

    def _burst(self, pos, color, n):
        for v in self.rng.normal(size=(n, 3)):
            self.sparks.append(dict(pos=pos.copy(), v=v * 8 + self.cam.R[:, 2] * 8, life=float(self.rng.uniform(.3, .9)), color=color))


def autopilot(game):
    """Flies the dragon through the hoops: nose to the next ring, bank, strafe orbs, shoot."""
    c = game.cam
    if game.next_ring >= N_RINGS:
        return ZERO_CTRL, False
    R0 = rotation(c.yaw, c.pitch)                       # roll does not change the flight direction
    q = R0.T @ (game.rings[game.next_ring]["pos"] - c.pos)
    yaw_rate = max(-c.MAX_YAW_RATE, min(c.MAX_YAW_RATE, 2.5 * math.atan2(q[0], q[2])))
    pitch_rate = max(-c.MAX_PITCH_RATE, min(c.MAX_PITCH_RATE,
                                            2.5 * math.atan2(-q[1], math.hypot(q[0], q[2]))))
    roll = max(-1.0, min(1.0, yaw_rate / c.MAX_YAW_RATE * 1.5))    # bank into the turn
    throttle = max(0.2, min(1.0, (float(np.linalg.norm(q)) - 15.0) / 25.0))
    local = [c.R.T @ (o["pos"] - c.pos) for o in game.orbs]
    fire = any(w[2] > 0 and math.atan2(math.hypot(w[0], w[1]), w[2]) < AIM_ASSIST for w in local)
    strafe = 0.0
    for w in local:                                     # orb about to hit: slip sideways out of its path
        if 0 < w[2] < 22 and math.hypot(w[0], w[1]) < 5:
            strafe = -1.0 if w[0] > 0 else 1.0
    return (throttle, strafe, roll, yaw_rate, pitch_rate), fire
