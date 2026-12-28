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


def intrinsics_from_file(path, out_w=W, out_h=H):
    """Load examples/NN/intrinsics.npy (832x480) and rescale it like the engine's get_Ks_transformed."""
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


def rotation(yaw, pitch):
    return rot_y(yaw) @ rot_x(pitch)      # yaw about the world's vertical axis, so the horizon never rolls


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


def gl_projection(K, w=W, h=H, near=0.1, far=2000.0):
    """OpenGL clip matrix for OpenCV camera coordinates (flips y and z on the way)."""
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


class FlightCamera:
    """The rider: carried along the course, free to move sideways and up/down around it.

    The stick sets a sideways speed through a first-order response, and the view leans a few degrees
    into the movement. That lean is the only rotation the model cannot know in advance."""
    RESPONSE = 4.0                        # 1/s, how fast the speed follows the stick
    MOVE = 11.0                           # units/s at full stick
    RANGE_X, RANGE_Y = 13.0, 4.5

    def __init__(self, course=None, lean_deg=4.0):
        self.course, self.lean = course or Course(), math.radians(lean_deg)
        self.t = self.x = self.y = self.vx = self.vy = 0.0     # y is up here
        self.pitch_offset = self.yaw_offset = 0.0              # scripted/cinematic look offsets
        self._place()

    def _place(self):
        yaw, pitch, p = self.course.at(self.t)
        self.yaw = yaw + self.lean * self.vx / self.MOVE + self.yaw_offset
        self.pitch = pitch + .6 * self.lean * self.vy / self.MOVE + self.pitch_offset
        rail = rotation(yaw, pitch)
        self.pos = p + rail[:, 0] * self.x - rail[:, 1] * self.y

    @property
    def R(self):
        return rotation(self.yaw, self.pitch)

    @property
    def T(self):
        return se3(self.R, self.pos)

    def step(self, dt, steer_x, steer_y, advance=1.0):
        k = 1 - math.exp(-self.RESPONSE * dt)
        self.t += dt * advance
        self.vx += (steer_x * self.MOVE - self.vx) * k
        self.vy += (steer_y * self.MOVE - self.vy) * k
        x, y = self.x + self.vx * dt, self.y + self.vy * dt
        self.x, self.y = max(-self.RANGE_X, min(self.RANGE_X, x)), max(-self.RANGE_Y, min(self.RANGE_Y, y))
        if self.x != x:
            self.vx = 0.0
        if self.y != y:
            self.vy = 0.0
        self._place()

    def predicted(self, seconds, steer_x, steer_y, dt=0.05):
        """Where the camera will be if the stick is held: the same physics run forward on a copy."""
        c = copy.copy(self)
        for _ in range(int(round(seconds / dt))):
            c.step(dt, steer_x, steer_y)
        return c
