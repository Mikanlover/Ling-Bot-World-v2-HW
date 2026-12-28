"""Rules of Storm Rider. No graphics and no AI here, so it can be tested and simulated on its own."""
import math

import numpy as np

from camera import Course, FlightCamera, rotation

N_RINGS, RINGS_TO_WIN = 8, 5
RING_R, RING_EVERY = 5.0, 7.0          # units, seconds of flight (one run = 56 s)
ORB_R, FIRE_SPEED, ORB_SPEED = 1.6, 90.0, 14.0
MISS_DAMAGE, HIT_DAMAGE = 10, 15
AIM_ASSIST = math.radians(8)           # shots snap to an orb this close to the crosshair
STORM_AFTER = 4                        # rings
ASCEND_THUNDER_Y = 2.4                 # climb this far during the storm to call down thunder
LANDING_T = (N_RINGS + 1) * RING_EVERY  # landing zone appears after the last ring (63 s)
LANDING_DEPTH = 3.2                    # below the course rail (y is up; RANGE_Y is 4.5)
LANDING_R, LANDING_Y, LANDING_GRACE = 10.0, -2.0, 5.0
LANDING_SEQUENCE_S = 4.0               # AI-generated landing cutscene after entering the zone
LANDING_PROMPTS = ("landing", "landing_touch", "landed")
LANDING_PITCH = math.radians(-8.0)     # director looks down at the pad, then levels out


def composite_event(prompt=None, steer=None, chunks=1):
    """One atomic runtime input: a named prompt and optional camera action for the next chunk."""
    event = {"kind": "composite_input", "input_types": ["prompt"]}
    if prompt is not None:
        event["prompt"] = prompt
    if steer is not None:
        event["input_types"].append("camera_actions")
        event["camera_actions"] = {"steer": [float(steer[0]), float(steer[1])], "chunks": int(chunks)}
    return event


class Game:
    def __init__(self, seed=1):
        self.seed, self.course = seed, Course(seed)
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self.cam = FlightCamera(self.course)
        self.hp, self.t, self.state = 100, 0.0, "play"
        self.passed = self.missed = self.kills = self.next_ring = 0
        self.storm, self.hurt, self.cooldown, self.flash = False, 0.0, 0.0, 0.0
        self.thunder = self.landing_active = self.landed = False
        self.cinematic = False
        self.cutscene_t = 0.0
        yaw, pitch, p = self.course.at(LANDING_T)
        rail = rotation(yaw, pitch)
        self.landing_zone = dict(pos=p + rail[:, 1] * LANDING_DEPTH, R=rail, radius=LANDING_R, t=LANDING_T)
        self.orbs, self.fireballs, self.sparks, self.events = [], [], [], ["prompt:calm"]
        self.next_orb = 4.0
        self.rings = []
        for i in range(N_RINGS):               # on the course, shifted sideways so the player has to move
            yaw, pitch, p = self.course.at((i + 1) * RING_EVERY)
            R = rotation(yaw, pitch)
            p = p + R[:, 0] * self.rng.uniform(-9, 9) + R[:, 1] * self.rng.uniform(-3, 3)
            self.rings.append(dict(pos=p, R=R, state="ahead"))

    def shoot(self):
        if self.state == "play" and not self.cinematic and self.cooldown <= 0:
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

    def step(self, dt, steer=(0.0, 0.0)):
        if self.state != "play":
            return
        self.t += dt
        self.cooldown, self.hurt, self.flash = self.cooldown - dt, max(0, self.hurt - 1.5 * dt), max(0, self.flash - 4 * dt)
        if self.cinematic:
            self._cinematic_step(dt)
            return
        before = self.cam.pos
        self.cam.step(dt, *steer)
        self._rings(before, self.cam.pos)
        self._ascend_thunder(steer)
        self._landing()
        if self.cinematic:
            return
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
            if not self.thunder:
                self.events.append("prompt:storm")
        if self.next_ring == N_RINGS and self.state == "play":
            if self.passed >= RINGS_TO_WIN:
                self.landing_active = True
                self.orbs = []
            else:
                self.state = "lose"

    def _ascend_thunder(self, steer):
        """Climbing high while the storm is running triggers the 'ascending thunder' composite input."""
        if self.state != "play" or self.landing_active or self.thunder or not self.storm:
            return
        if self.cam.y >= ASCEND_THUNDER_Y:
            self.thunder = True
            self.events.append(composite_event("thunder", steer=steer, chunks=1))

    def _landing(self):
        """Land inside the marked zone to end the run (missing the zone loses the run)."""
        if self.state != "play" or not self.landing_active:
            return
        z = self.landing_zone
        if self.cam.t > z["t"] + LANDING_GRACE:
            self.landing_active = False
            self.state = "lose"
            return
        if self.cam.y <= LANDING_Y and float(np.linalg.norm(self.cam.pos - z["pos"])) <= z["radius"]:
            self.landing_active = False
            self.cinematic = True
            self.cutscene_t = 0.0
            self.storm = False
            self.orbs, self.fireballs, self.sparks = [], [], []
            self.events.append({"kind": "cutscene", "input_types": ["prompt_sequence"],
                                "prompt_sequence": list(LANDING_PROMPTS)})

    def _cinematic_step(self, dt):
        """AI-directed landing: player input is ignored while the director lands the dragon."""
        self.cutscene_t += dt
        cam = self.cam
        u = min(1.0, self.cutscene_t / LANDING_SEQUENCE_S)
        cam.pitch_offset = LANDING_PITCH * math.sin(math.pi * u)
        auto_x = max(-1.0, min(1.0, -cam.x / 2.0))
        auto_y = max(-1.0, min(1.0, (-LANDING_DEPTH - cam.y) / 2.0))
        cam.step(dt, auto_x, auto_y, advance=0.0)      # hover at the pad: forward course motion stops
        if self.cutscene_t >= LANDING_SEQUENCE_S:
            cam.pitch_offset = 0.0
            cam._place()
            self.cinematic = False
            self.landed = True
            self.state = "win"

    def _orbs(self, dt):
        if self.landing_active:
            return
        if self.t >= self.next_orb:
            self.next_orb = self.t + (3.5 if self.storm else 5.0)
            # fired at where the player would be without dodging: sidestep it or shoot it
            lead = 4.0
            yaw, pitch, p = self.course.at(self.cam.t + lead)
            R = rotation(yaw, pitch)
            aim = p + R[:, 0] * self.cam.x - R[:, 1] * self.cam.y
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
    """Moves to line up with the next ring, sidesteps orbs about to hit, shoots what it faces."""
    c = game.cam
    if game.landing_active:
        gx, gy = -c.x, -LANDING_DEPTH - c.y
        return (max(-1, min(1, gx / 2)), max(-1, min(1, gy / 2))), False
    if game.next_ring >= N_RINGS:
        return (0.0, 0.0), False
    yaw, pitch, p = game.course.at((game.next_ring + 1) * RING_EVERY)
    d = rotation(yaw, pitch).T @ (game.rings[game.next_ring]["pos"] - p)
    gx, gy = d[0] - c.x, -d[1] - c.y
    local = [c.R.T @ (o["pos"] - c.pos) for o in game.orbs]
    fire = any(q[2] > 0 and math.atan2(math.hypot(q[0], q[1]), q[2]) < AIM_ASSIST for q in local)
    for q in local:
        if 0 < q[2] < 22 and math.hypot(q[0], q[1]) < 5:
            gx = -4 if q[0] > 0 else 4
    return (max(-1, min(1, gx / 2)), max(-1, min(1, gy / 2))), fire
