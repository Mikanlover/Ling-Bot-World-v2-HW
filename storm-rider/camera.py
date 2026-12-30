"""Camera math. OpenCV convention everywhere: x right, y DOWN, z forward; matrices are camera-to-world.

    X_world = R X_cam + t          T_c2w = [R t; 0 1] in SE(3)
    pixel   ~ K X_cam              K = [fx 0 cx; 0 fy cy; 0 0 1]
"""
import copy
import math

import numpy as np

W, H = 832, 464                     # frame size the model produces
# Default seed is examples/03 (lake): its 832x480 intrinsics rescaled to the 832x464 output.
# Live mode calls intrinsics_from_file() with the chosen action_path so K always matches the seed.
FX, FY, CX, CY = 415.5298, 415.6922 * H / 480, 415.77786, 239.77779 * H / 480
K_MODEL = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1.0]])


def intrinsics_from_file(path, out_w=None, out_h=None):
    """Load examples/NN/intrinsics.npy (832x480) and rescale it like the engine's get_Ks_transformed."""
    out_w = W if out_w is None else out_w
    out_h = H if out_h is None else out_h
    k = np.load(path)
    fx, fy, cx, cy = [float(v) for v in k[0]]
    return np.array([[fx * out_w / 832.0, 0.0, cx * out_w / 832.0],
                     [0.0, fy * out_h / 480.0, cy * out_h / 480.0],
                     [0.0, 0.0, 1.0]])


def rot_x(a):
    """Positive angle looks UP (forward axis moves to -y, and y points down)."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    """Positive angle looks RIGHT."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    """Roll about the camera's forward axis. Positive banks right (right axis tilts down)."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rotation(yaw, pitch, roll=0.0):
    """yaw about the world's vertical, then pitch, then roll about the forward axis."""
    return rot_y(yaw) @ rot_x(pitch) @ rot_z(roll)


def se3(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def se3_inverse(T):
    R, t = T[:3, :3], T[:3, 3]
    return se3(R.T, -R.T @ t)


def zoomed(K, zoom):
    """Longer focal length, same centre: shows the middle 1/zoom of the frame, the rest is spare border."""
    K = K.copy()
    K[0, 0] *= zoom
    K[1, 1] *= zoom
    return K


def warp_homography(R_frame, R_now, K_frame, K_now):
    """Maps a pixel on screen now to the pixel of the AI frame that saw the same direction.

    d_world = R_now K_now^-1 p     then     p' ~ K_frame R_frame^T d_world
    Exact for pure rotation; translation is ignored, which is fine for far scenery."""
    return K_frame @ R_frame.T @ R_now @ np.linalg.inv(K_now)


def gl_projection(K, w=None, h=None, near=0.1, far=2000.0):
    """OpenGL clip matrix for OpenCV camera coordinates (flips y and z on the way)."""
    w = W if w is None else w
    h = H if h is None else h
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    P = np.array([
        [2 * fx / w, 0, 1 - 2 * cx / w, 0],
        [0, 2 * fy / h, 2 * cy / h - 1, 0],
        [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)],
        [0, 0, -1, 0]])
    return P @ np.diag([1.0, -1, -1, 1])


class Course:
    """The winding path the dragon follows, precomputed so future views are known exactly."""
    DT = 1 / 60

    def __init__(self, seed=1, seconds=200.0, speed=12.0):
        rng = np.random.default_rng(seed)
        self.speed = speed
        t = np.arange(0, seconds, self.DT)
        ease = np.minimum(1, t / 6)                        # start straight: the first AI frame is the seed image
        wave = lambda periods, amps: sum(a * np.sin(2 * np.pi * t / T + p) - a * np.sin(p)
                                         for T, a, p in zip(periods, amps, rng.uniform(0, 6.28, len(amps))))
        self.yaw = ease * wave((31, 17), (math.radians(26), math.radians(8)))
        # Gentle, mostly upward pitch: keeps the AI view on the horizon/sky instead of the lake surface/forest.
        self.pitch = ease * (math.radians(2.2) + wave((27, 17), (math.radians(2.0), math.radians(0.8))))
        fwd = np.stack([np.sin(self.yaw) * np.cos(self.pitch), -np.sin(self.pitch), np.cos(self.yaw) * np.cos(self.pitch)], 1)
        self.pos = np.cumsum(fwd * speed * self.DT, axis=0)

    def at(self, t):
        x = max(0.0, min(len(self.yaw) - 1.001, t / self.DT))
        i = int(x)
        mix = lambda a: a[i] + (a[i + 1] - a[i]) * (x - i)
        return mix(self.yaw), mix(self.pitch), mix(self.pos)


ZERO_CTRL = (0.0, 0.0, 0.0, 0.0, 0.0)     # (throttle, strafe, roll, yaw_rate, pitch_rate)


class FlightCamera:
    """A free-flying dragon: the rider owns all six degrees of freedom.

    ctrl = (throttle, strafe, roll, yaw_rate, pitch_rate):
        throttle    -1..2    S slow .. W fast .. W+Shift / Shift sprint (above MAX_SPEED up to SPRINT_SPEED)
        strafe      -1..1    A left .. D right  (side-slip, first-order response)
        roll        -1..1    Q bank left .. E bank right (about the forward axis)
        yaw_rate    rad/s    mouse X, positive turns right
        pitch_rate  rad/s    mouse Y, positive looks up
    The forward speed along the nose and the side-slip are the only translation; yaw/pitch/roll are
    integrated directly from the mouse/keys. Rates are capped at the engine's 45 deg/s pose step, so
    the model's pose planner can follow them."""
    SPEED_RESPONSE = 1.5                  # 1/s, how fast the speed follows W/S
    MIN_SPEED, CRUISE, MAX_SPEED, SPRINT_SPEED = 5.0, 12.0, 24.0, 34.0
    STRAFE, RESPONSE = 9.0, 4.0           # units/s at full A/D, 1/s
    MAX_ROLL, ROLL_RATE = math.radians(60), math.radians(45)
    MAX_PITCH = math.radians(75)
    MAX_YAW_RATE, MAX_PITCH_RATE = math.radians(45), math.radians(40)

    def __init__(self, course=None):
        self.course = course or Course()
        yaw, pitch, p = self.course.at(0.0)
        self.t = 0.0
        self.yaw, self.pitch, self.roll = float(yaw), float(pitch), 0.0
        self.pos = np.array(p, dtype=float)
        self.speed, self.vx = self.CRUISE, 0.0
        self.vel = np.zeros(3)
        self.pitch_offset = self.yaw_offset = 0.0   # scripted/cinematic look offsets
        self.locked = False                         # True: no translation/rotation from step()

    @property
    def R(self):
        return rotation(self.yaw + self.yaw_offset, self.pitch + self.pitch_offset, self.roll)

    @property
    def rail_offset(self):
        """(sideways, height) from the course rail at this time; height is up (y is down in camera axes)."""
        yaw, pitch, p = self.course.at(self.t)
        rail = rotation(yaw, pitch)
        d = self.pos - p
        return float(d @ rail[:, 0]), float(-(d @ rail[:, 1]))

    @property
    def height(self):
        """Height above the course rail (positive is up), the 6-DoF equivalent of the old rail y."""
        return self.rail_offset[1]

    @property
    def T(self):
        return se3(self.R, self.pos)

    def step(self, dt, ctrl=ZERO_CTRL):
        if self.locked:
            return
        throttle, strafe, roll, yaw_rate, pitch_rate = (float(v) for v in ctrl)
        self.t += dt
        self.yaw += max(-self.MAX_YAW_RATE, min(self.MAX_YAW_RATE, yaw_rate)) * dt
        self.pitch = max(-self.MAX_PITCH, min(self.MAX_PITCH, self.pitch + pitch_rate * dt))
        self.roll = max(-self.MAX_ROLL, min(self.MAX_ROLL, self.roll + roll * self.ROLL_RATE * dt))
        if throttle > 1.0:                    # sprint boost above the normal top speed
            target = self.MAX_SPEED + (self.SPRINT_SPEED - self.MAX_SPEED) * min(1.0, throttle - 1.0)
        elif throttle >= 0.0:
            target = self.CRUISE + (self.MAX_SPEED - self.CRUISE) * throttle
        else:
            target = self.CRUISE - (self.CRUISE - self.MIN_SPEED) * (-throttle)
        self.speed += (target - self.speed) * (1 - math.exp(-self.SPEED_RESPONSE * dt))
        self.vx += (strafe * self.STRAFE - self.vx) * (1 - math.exp(-self.RESPONSE * dt))
        R = self.R
        self.vel = R[:, 2] * self.speed + R[:, 0] * self.vx      # forward along the nose + side-slip
        self.pos = self.pos + self.vel * dt

    def predicted(self, seconds, ctrl=ZERO_CTRL, dt=0.05):
        """Where the dragon will be if the controls stay as they are: the same physics on a copy."""
        c = copy.copy(self)
        c.pos = np.array(self.pos, dtype=float)
        if self.locked:
            return c
        for _ in range(int(round(seconds / dt))):
            c.step(dt, ctrl)
        return c
