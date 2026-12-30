"""Drawing, in four passes:
    1. background: the AI frame, warped to the current camera
    2. world: rings, orbs and light effects rasterized over it
    3. foreground: the photographic dragon cutout, fixed to the rider (alpha compositing)
    4. post: rain, lightning, low-health effect, then the HUD

The foreground cutout and the procedural light sprites are composited over the neural video stream:
the AI model only has to draw the distant landscape.
"""
import math
import os

import moderngl
import numpy as np
import pygame

from camera import H, K_MODEL, W, gl_projection, se3, se3_inverse, warp_homography, zoomed

ZOOM = 1.3                              # chosen with lag_study.py
ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")

QUAD_VS = """#version 330
out vec2 uv;
void main() { uv = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(uv * 2 - 1, 0, 1); }"""

BACKGROUND_FS = """#version 330
uniform sampler2D frame, depth_map; uniform mat3 Hom; uniform vec2 size; uniform bool warp, bicubic, use_depth;
uniform float z_fg, z_bg, p_near, p_far;
in vec2 uv; out vec4 color;
vec3 texel(sampler2D t, vec2 p) {
    return textureLod(t, clamp((p + 0.5) / size, vec2(0), vec2(1)), 0.0).rgb;
}
vec3 cubic(vec2 uv) {                                   // Catmull-Rom 4x4: sharper than bilinear when warped
    vec2 pc = uv * size - 0.5;
    vec2 f = fract(pc), b = floor(pc);
    vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    vec2 w3 = f * f * (-0.5 + 0.5 * f);
    vec3 r0 = texel(frame, b + vec2(-1., -1.)) * w0.x + texel(frame, b + vec2(0., -1.)) * w1.x
            + texel(frame, b + vec2(1., -1.)) * w2.x + texel(frame, b + vec2(2., -1.)) * w3.x;
    vec3 r1 = texel(frame, b + vec2(-1., 0.)) * w0.x + texel(frame, b + vec2(0., 0.)) * w1.x
            + texel(frame, b + vec2(1., 0.)) * w2.x + texel(frame, b + vec2(2., 0.)) * w3.x;
    vec3 r2 = texel(frame, b + vec2(-1., 1.)) * w0.x + texel(frame, b + vec2(0., 1.)) * w1.x
            + texel(frame, b + vec2(1., 1.)) * w2.x + texel(frame, b + vec2(2., 1.)) * w3.x;
    vec3 r3 = texel(frame, b + vec2(-1., 2.)) * w0.x + texel(frame, b + vec2(0., 2.)) * w1.x
            + texel(frame, b + vec2(1., 2.)) * w2.x + texel(frame, b + vec2(2., 2.)) * w3.x;
    return r0 * w0.y + r1 * w1.y + r2 * w2.y + r3 * w3.y;
}
void main() {
    gl_FragDepth = 1.0;                                 // default: far plane (no occlusion)
    vec2 px = vec2(uv.x, 1 - uv.y) * size;              // pixel coordinates, y down as in the pinhole model
    vec3 q = warp ? Hom * vec3(px, 1) : vec3(px, 1);
    vec2 p = q.z > 0 ? q.xy / q.z / size : vec2(.5);
    vec2 inside = clamp(p, vec2(0), vec2(1));
    float miss = length(p - inside);                    // outside the AI frame: smear the edge, blurrier further out
    if (miss > 0) color = vec4(textureLod(frame, inside, min(6, 1.5 + miss * 20)).rgb, 1);
    else color = vec4(bicubic ? cubic(inside) : textureLod(frame, inside, 0.).rgb, 1);
    if (use_depth) {
        // Depth-aware compositing: foreground pixels (dragon / rider hands) write a near depth so
        // rings and orbs behind them fail the depth test; everything else stays at the far plane.
        float d = texture(depth_map, inside).r;         // 1 = near, 0 = far (monocular inverse depth)
        float fg = smoothstep(.40, .60, d);
        // Map in log-depth so moderate foreground confidence is already close enough to occlude
        // distant rings (linear mix would leave most of the range near the far plane).
        float z = miss > 0 ? 1e6 : z_bg * exp(-fg * log(z_bg / z_fg));
        float ndc = (p_far + p_near) / (p_far - p_near)
                  - (2.0 * p_far * p_near / (p_far - p_near)) / max(z, 1e-4);
        gl_FragDepth = clamp(0.5 * (ndc + 1.0), 0.0, 1.0);
    }
}"""

FG_FS = """#version 330
uniform sampler2D layer; uniform mat3 M; uniform vec2 tex_size, size; uniform float alpha;
in vec2 uv; out vec4 color;
void main() {
    vec2 px = vec2(uv.x, 1 - uv.y) * size;
    vec3 p = M * vec3(px, 1);
    vec2 tuv = p.xy / tex_size;
    if (tuv.x < 0 || tuv.x > 1 || tuv.y < 0 || tuv.y > 1) discard;
    vec4 c = texture(layer, tuv);
    color = vec4(c.rgb, c.a * alpha);
}"""

MESH_VS = """#version 330
uniform mat4 M, V, P; in vec3 pos; in vec3 nrm; out vec3 wn, vp; out vec3 local;
void main() { vec4 w = M * vec4(pos, 1); vec4 v = V * w; vp = v.xyz; local = pos;
              wn = transpose(inverse(mat3(M))) * nrm; gl_Position = P * v; }"""

MESH_FS = """#version 330
uniform sampler2D frame; uniform mat4 V; uniform vec4 color; uniform float glow, fog, scales, time;
in vec3 wn, vp, local; out vec4 outc;
void main() {
    vec3 sky = textureLod(frame, vec2(.5, .15), 6.).rgb;        // blurred top of the AI frame = sky light
    vec3 ground = textureLod(frame, vec2(.5, .85), 6.).rgb;
    vec3 n = normalize(wn), toEye = normalize(-vp), nv = normalize(mat3(V) * n);
    float up = .5 - .5 * n.y;                                   // y points down
    vec3 ambient = mix(ground, sky, up);
    float sun = max(0., dot(n, normalize(vec3(-.5, -.8, -.25))));
    float rim = pow(1 - max(0., dot(nv, toEye)), 3.);
    vec3 base = color.rgb;
    if (scales > 0) { vec2 g = vec2(atan(local.x, local.y) * 5., local.z * 9.); g.x += .5 * mod(floor(g.y), 2.);
                      base *= .62 + .5 * smoothstep(.75, .2, length(fract(g) - vec2(.5, .3))); }
    else if (scales < 0) {                                     // ring: bands of light travelling round the hoop
        float ang = atan(local.y, local.x);
        float band = .55 + .45 * smoothstep(.25, .8, abs(sin(ang * 9. + time * 2.2)));
        base *= .55 + .7 * band;
    }
    vec3 lit = base * (ambient * .9 + sky * sun * .9) + sky * rim * .35;
    lit = mix(lit, color.rgb * (1. + rim), glow);
    float f = (1 - exp(-length(vp) * fog)) * (1 - .6 * glow);   // distant things fade into the AI scenery
    outc = vec4(mix(lit, mix(ground, sky, .6), f), color.a);
}"""

SPRITE_VS = """#version 330
uniform mat4 V, P; uniform vec3 center; uniform vec2 half_size;
in vec2 corner; out vec2 q;
void main() {
    vec4 c = V * vec4(center, 1.0);
    c.xy += corner * half_size;
    q = corner;
    gl_Position = P * c;
}"""

SPRITE_FS = """#version 330
uniform vec4 color; uniform float glow, seed, time, hot;
in vec2 q; out vec4 outc;
void main() {
    float r = length(q);
    if (r > 1.0) discard;
    float ang = atan(q.y, q.x);
    float n = .62 + .38 * sin(ang * 4.0 + r * 7.0 - time * 5.0 + seed * 9.0);
    float body = pow(max(0.0, 1.0 - r), 2.2);
    float core = exp(-r * r * 9.0);
    vec3 core_col = mix(color.rgb * 1.7, vec3(1.0, .95, .82), hot);
    vec3 c = color.rgb * (body * n * glow) + core_col * core * glow * .45;
    outc = vec4(c, 1.0);                                        // drawn with additive blending
}"""

POST_FS = """#version 330
uniform sampler2D scene, hud; uniform float time, storm, flash, danger, hurt; uniform vec2 size;
in vec2 uv; out vec4 color;
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float rain(vec2 p, float scale, float speed) {
    p.x += p.y * .12; p *= vec2(scale, scale * .07);
    float col = floor(p.x); p.y += time * speed + hash(vec2(col, 1)) * 10;
    float on = step(.72, hash(vec2(col, floor(p.y)))), y = fract(p.y);
    return on * smoothstep(.5, .0, abs(fract(p.x) - .5) * 4) * smoothstep(0., .1, y) * smoothstep(.45, .1, y);
}
void main() {
    vec2 c = uv - .5;
    float ca = .003 * danger + .012 * hurt;                     // chromatic aberration
    vec3 col = vec3(texture(scene, uv + c * ca).r, texture(scene, uv).g, texture(scene, uv - c * ca).b);
    vec2 px = 1.0 / size;
    vec3 near = 0.25 * (texture(scene, uv + vec2(px.x, 0.)).rgb + texture(scene, uv - vec2(px.x, 0.)).rgb +
                        texture(scene, uv + vec2(0., px.y)).rgb + texture(scene, uv - vec2(0., px.y)).rgb);
    col = clamp(col + 0.35 * (col - near), 0.0, 1.0);           // mild unsharp mask for the 832x464 upscale
    float grey = dot(col, vec3(.3, .59, .11));
    col = mix(col, mix(vec3(grey), col, .6) * vec3(.62, .7, .86), storm * .6);
    vec2 p = uv * vec2(size.x / size.y, 1);
    col += storm * vec3(.6, .7, .8) * (.35 * rain(p, 38, 2.2) + .22 * rain(p + 3., 70, 1.7));
    col += flash * vec3(.55, .6, .75);
    col += (hash(floor(gl_FragCoord.xy) + floor(time * 24.)) - .5) * .018;   // fine grain
    float edge = smoothstep(.25, .8, length(c));
    col *= 1 - .35 * edge;
    float pulse = .65 + .35 * sin(time * 6.);
    col = mix(col, vec3(.7, .03, .02), edge * clamp(danger * .7 * pulse + hurt * .8, 0., 1.));
    vec4 h = texture(hud, vec2(uv.x, 1 - uv.y));
    color = vec4(mix(col, h.rgb, h.a), 1);
}"""


# --- meshes: positions and normals, triangles ------------------------------------------------------
def _grid(f, nu, nv):
    """Triangulates a parametric surface f(u, v) -> (position, normal) over the unit square."""
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing="ij")
    p, n = f(u, v)
    x = np.concatenate([p, n], -1).astype("f4")
    a, b, c, d = x[:-1, :-1], x[1:, :-1], x[1:, 1:], x[:-1, 1:]
    return np.stack([a, b, c, a, c, d], 2).reshape(-1, 6)


def torus(r=.045):
    def f(u, v):
        a, b = 2 * np.pi * u, 2 * np.pi * v
        n = np.stack([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)], -1)
        return np.stack([np.cos(a), np.sin(a), 0 * a], -1) + r * n, n
    return _grid(f, 64, 10)


def sphere():
    def f(u, v):
        a, b = 2 * np.pi * u, np.pi * v
        n = np.stack([np.cos(a) * np.sin(b), np.sin(a) * np.sin(b), np.cos(b)], -1)
        return n, n
    return _grid(f, 28, 16)


def scaled(R, t, s):
    return se3(R @ np.diag(np.broadcast_to(np.asarray(s, float), 3)), t)


def facing(d):
    """Rotation whose z axis is d."""
    z = np.asarray(d, float) / np.linalg.norm(d)
    x = np.cross([0, 1.0, 0] if abs(z[1]) < .95 else [1.0, 0, 0], z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)


def layer_matrix(screen, tex, pivot, shift, rot_deg, zoom):
    """Inverse of the texture-to-screen transform for one foreground layer.

    pivot: rotation/zoom centre in texture pixels; shift: screen pixels; zoom is a scalar or
    (zx, zy); returns M mapping a screen pixel (y down) to a texture pixel (y down)."""
    w, h = screen
    tw, th = tex
    base = np.array([[w / tw, 0, 0], [0, h / th, 0], [0, 0, 1.0]])
    ps = base @ np.array([pivot[0], pivot[1], 1.0])
    c, s = math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg))
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    zx, zy = zoom if isinstance(zoom, (tuple, list)) else (zoom, zoom)
    S = np.diag([zx, zy, 1.0])
    T1 = np.array([[1, 0, ps[0] + shift[0]], [0, 1, ps[1] + shift[1]], [0, 0, 1.0]])
    T0 = np.array([[1, 0, -ps[0]], [0, 1, -ps[1]], [0, 0, 1.0]])
    return np.linalg.inv(T1 @ R @ S @ T0 @ base)


class Renderer:
    def __init__(self, ctx, size=(1280, 714), frame_size=(W, H)):
        self.ctx, self.size = ctx, size
        self.frame_w, self.frame_h = frame_size
        prog = lambda vs, fs: ctx.program(vertex_shader=vs, fragment_shader=fs)
        self.bg, self.mesh, self.post = prog(QUAD_VS, BACKGROUND_FS), prog(MESH_VS, MESH_FS), prog(QUAD_VS, POST_FS)
        self.sprite, self.fg = prog(SPRITE_VS, SPRITE_FS), prog(QUAD_VS, FG_FS)
        self.bg_va, self.post_va, self.fg_va = ctx.vertex_array(self.bg, []), ctx.vertex_array(self.post, []), ctx.vertex_array(self.fg, [])
        self.meshes = {k: self._va(ctx.buffer(m.tobytes())) for k, m in dict(torus=torus(), sphere=sphere()).items()}
        self.dyn = ctx.buffer(reserve=4_000_000, dynamic=True)
        self.dyn_va = self._va(self.dyn)
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]], "f4")
        self.sprite_va = ctx.vertex_array(self.sprite, [(ctx.buffer(corners.tobytes()), "2f", "corner")])
        self.frame = ctx.texture((self.frame_w, self.frame_h), 3, alignment=1)
        self.frame.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.frame.repeat_x = self.frame.repeat_y = False
        self.frame.write(np.full((self.frame_h, self.frame_w, 3), 120, np.uint8).tobytes())
        self.frame.build_mipmaps()
        self.depth_tex = ctx.texture((self.frame_w, self.frame_h), 1,
                                     np.zeros((self.frame_h, self.frame_w), "f4").tobytes(),
                                     dtype="f4")
        self.depth_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.depth_tex.repeat_x = self.depth_tex.repeat_y = False
        self.have_depth = False
        self.depth_enabled = os.environ.get("STORM_DEPTH", "1") != "0"
        self.depth_z_fg, self.depth_z_bg = 1.0, 2000.0
        self.layers = self._load_layers()
        self.hud = ctx.texture(size, 4)
        self.msaa = ctx.framebuffer([ctx.renderbuffer(size, 4, samples=4)], ctx.depth_renderbuffer(size, samples=4))
        self.scene_tex = ctx.texture(size, 4)
        self.scene_tex.repeat_x = self.scene_tex.repeat_y = False
        self.scene = ctx.framebuffer([self.scene_tex])
        self.K = zoomed(K_MODEL, ZOOM)
        self.P = gl_projection(self.K, w=self.frame_w, h=self.frame_h)
        self.shown, self.fade = None, 0.0
        pygame.font.init()
        mono, cinzel = os.path.join(ASSETS, "IBMPlexMono.ttf"), os.path.join(ASSETS, "Cinzel.ttf")
        self.font = pygame.font.Font(mono, 15) if os.path.exists(mono) else pygame.font.Font(None, 22)
        self.small = pygame.font.Font(mono, 13) if os.path.exists(mono) else pygame.font.Font(None, 18)
        self.title = pygame.font.Font(cinzel, 21) if os.path.exists(cinzel) else pygame.font.Font(None, 30)
        self.big = pygame.font.Font(cinzel, 62) if os.path.exists(cinzel) else pygame.font.Font(None, 84)

    def _va(self, buf):
        return self.ctx.vertex_array(self.mesh, [(buf, "3f 3f", "pos", "nrm")])

    def _load_layers(self):
        out = {}
        names = ("dragon_fg",) if os.path.exists(os.path.join(ASSETS, "dragon_fg.png")) else \
                ("dragon_left", "dragon_right", "dragon_body")
        for name in names:
            path = os.path.join(ASSETS, name + ".png")
            if not os.path.exists(path):
                continue
            surf = pygame.image.load(path)
            w, h = surf.get_size()
            arr = np.frombuffer(pygame.image.tobytes(surf, "RGBA"), np.uint8).reshape(h, w, 4)
            tex = self.ctx.texture((w, h), 4, arr.tobytes(), alignment=1)
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = tex.repeat_y = False
            out[name] = (tex, (w, h))
        return out

    def _draw(self, mesh, M, color, glow=0.0, fog=.006, alpha=1.0, scales=0.0):
        m = self.mesh
        m["M"].write(M.T.astype("f4").tobytes())
        m["color"], m["glow"], m["fog"], m["scales"] = (*color, alpha), glow, fog, scales
        (self.meshes[mesh] if isinstance(mesh, str) else self.dyn_va).render(
            vertices=-1 if isinstance(mesh, str) else mesh)

    def _draw_dynamic(self, tri, M, color, **kw):
        self.dyn.orphan()
        self.dyn.write(tri.tobytes())
        self._draw(len(tri), M, color, **kw)

    def _sprite(self, pos, half, color, glow=1.0, seed=0.0, ry=None, hot=1.0):
        s = self.sprite
        s["center"].value = (float(pos[0]), float(pos[1]), float(pos[2]))
        s["half_size"].value = (float(half), float(half if ry is None else ry))
        s["color"].value = (float(color[0]), float(color[1]), float(color[2]), 1.0)
        s["glow"].value = float(glow)
        s["seed"].value = float(seed)
        s["hot"].value = float(hot)
        self.sprite_va.render(moderngl.TRIANGLES, 6)

    def draw(self, target, game, ai_frame, time_s, stats, warp=True, show_debug=True):
        ctx, cam = self.ctx, game.cam
        ai_dragon = getattr(game, "ai_dragon", False)
        if ai_frame is None:
            self.shown = None                  # restarting: keep the last picture, unwarped
        elif ai_frame is not self.shown and not getattr(game, "landed", False):
            self.shown = ai_frame
            self.frame.write(ai_frame.rgb.tobytes())
            self.frame.build_mipmaps()
            depth = getattr(ai_frame, "depth", None)
            if (ai_dragon and self.depth_enabled and depth is not None
                    and depth.shape == (self.frame_h, self.frame_w)):
                self.depth_tex.write(np.ascontiguousarray(depth, "f4").tobytes())
                self.have_depth = True
        self.fade += (float(game.storm) - self.fade) * .02
        self.msaa.use()
        ctx.clear(0, 0, 0, 1)
        self.frame.use(0)

        # AI-dragon mode: one un-zoomed AI frame (native intrinsics) warped only by the residual
        # rotation between the predicted frame and the live mouse camera. When prediction matches
        # the warp is identity (no resampling blur); when the mouse moves it turns immediately.
        if ai_dragon:
            K, P = K_MODEL, gl_projection(K_MODEL, w=self.frame_w, h=self.frame_h)
            use_warp = bool(warp)
            if use_warp:
                V = se3_inverse(cam.T)
            else:
                R_view = self.shown.R if self.shown is not None else cam.R
                V = se3_inverse(se3(R_view, cam.pos))
        else:
            K, P = self.K, self.P
            use_warp = bool(warp)
            V = se3_inverse(cam.T)

        # 1. background
        # Keep depth test on with LEQUAL during the background pass so a gl_FragDepth written by
        # the depth-aware shader is actually stored in the depth buffer; world draws then test
        # against it (rings/orbs behind the AI dragon are rejected).
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.depth_func = "<="
        ctx.disable(moderngl.BLEND)
        ctx.depth_mask = True
        R_frame = self.shown.R if self.shown is not None else cam.R
        Hom = warp_homography(R_frame, cam.R, K_MODEL, K) if use_warp else np.eye(3)
        self.bg["Hom"].write(Hom.T.astype("f4").tobytes())
        self.bg["size"], self.bg["warp"] = (self.frame_w, self.frame_h), use_warp
        self.bg["bicubic"] = bool(use_warp and ai_dragon)
        use_depth = bool(ai_dragon and self.depth_enabled and self.have_depth
                         and getattr(self.shown, "depth", None) is not None)
        self.bg["use_depth"] = use_depth
        if use_depth:
            self.depth_tex.use(2)
            self.bg["depth_map"].value = 2
            self.bg["z_fg"], self.bg["z_bg"] = self.depth_z_fg, self.depth_z_bg
            self.bg["p_near"], self.bg["p_far"] = 0.1, 2000.0
        self.bg_va.render(moderngl.TRIANGLES, 3)

        # 2. world and 3. foreground
        self.mesh["V"].write(V.T.astype("f4").tobytes())
        self.mesh["P"].write(P.T.astype("f4").tobytes())
        self.mesh["time"].value = time_s
        self.sprite["V"].write(V.T.astype("f4").tobytes())
        self.sprite["P"].write(P.T.astype("f4").tobytes())
        self.sprite["time"].value = time_s
        ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self._world(game, time_s)
        if not (getattr(game, "cinematic", False) or getattr(game, "landed", False)
                or getattr(game, "ai_dragon", False)):
            self._foreground(cam, game, time_s)
        ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND)
        ctx.copy_framebuffer(self.scene, self.msaa)

        # 4. post and HUD
        self._hud(game, stats, show_debug)
        target.use()
        self.scene_tex.use(0)
        self.hud.use(1)
        p = self.post
        p["scene"], p["hud"], p["size"], p["time"] = 0, 1, self.size, time_s
        p["storm"], p["flash"], p["hurt"] = self.fade, game.flash, game.hurt
        p["danger"] = max(0.0, 1 - game.hp / 40)
        self.post_va.render(moderngl.TRIANGLES, 3)

    def _world(self, game, t):
        from game import ORB_R, RING_R
        ctx, cam = self.ctx, game.cam

        # dark orb cores, opaque with depth so light behind them is occluded
        ctx.depth_mask = True
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        for o in game.orbs:
            self._draw("sphere", scaled(np.eye(3), o["pos"], ORB_R * .7), (.13, .035, .22), glow=.2, fog=.003)

        # rings: thin banded hoops, alpha-blended so the colour stays gold over bright sky
        ctx.depth_mask = False
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        if not (getattr(game, "cinematic", False) or getattr(game, "landed", False)):
            for i, r in enumerate(game.rings):
                if not -10 < (r["pos"] - cam.pos) @ cam.R[:, 2] < 420:
                    continue
                if r["state"] == "passed":
                    col, glow, alpha = (.18, .95, .35), .8, .8
                elif r["state"] == "missed":
                    col, glow, alpha = (.95, .12, .06), .7, .75
                elif i == game.next_ring:
                    col, glow, alpha = (1.0, .62, .1), .95 + .12 * math.sin(t * 4), 1.0
                else:
                    col, glow, alpha = (.62, .42, .16), .5, .65
                self._draw("torus", scaled(r["R"], r["pos"], RING_R), col, glow=glow, fog=.0025, alpha=alpha, scales=-1.)

        if getattr(game, "landing_active", False):
            z = game.landing_zone
            pulse = .82 + .18 * math.sin(t * 3.5)
            pad_R = facing([0.0, -1.0, 0.0])
            self._draw("torus", scaled(pad_R, z["pos"], z["radius"] * .62), (.28, .92, 1.0),
                       glow=.9 * pulse, fog=.002, alpha=1.0)
            self._draw("torus", scaled(pad_R, z["pos"], z["radius"] * .28), (.55, 1.0, .72),
                       glow=.8, fog=.002, alpha=.9)

        # additive light sprites: orbs, fireballs, sparks
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        for o in game.orbs:
            pos, vel = o["pos"], o["v"]
            speed = float(np.linalg.norm(vel)) or 1.0
            for k in (3, 2, 1):
                self._sprite(pos - vel * (k * .055 / speed) * 2.2, ORB_R * (1.2 - .2 * k), (.32, .04, .7),
                             glow=.5 / k, seed=.3 * k, hot=.05)
            self._sprite(pos, ORB_R * 1.7, (.45, .06, .9), glow=1.2, seed=1.7, hot=.1)
            self._sprite(pos, ORB_R * .9, (.85, .25, 1.0), glow=1.4, seed=2.3, hot=.12)
        for f in game.fireballs:
            v = f["v"] / (float(np.linalg.norm(f["v"])) or 1.0)
            for k in range(5, 0, -1):
                self._sprite(f["pos"] - v * (k * .55), .27 - .03 * k, (1.0, max(.18, .6 - .07 * k), .14),
                             glow=1.0 - .13 * k, seed=.7 * k + 1.3, hot=.25)
            self._sprite(f["pos"], .36, (1.0, .55, .2), glow=1.3, seed=.4, hot=1.0)
            self._sprite(f["pos"], .16, (1.0, .8, .45), glow=2.2, seed=.9, hot=1.0)
        for s in game.sparks:
            life = max(0., s["life"])
            seed = (s["pos"][0] + 1.7 * s["pos"][1] + .3 * s["pos"][2]) * .13
            self._sprite(s["pos"], .12 + .42 * life, s["color"], glow=min(1.6, .7 + life * 1.6), seed=seed, hot=.35)

        ctx.depth_mask = True
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

    def _foreground(self, cam, game, t):
        """The photographed dragon from the rider's seat, as three alpha-composited layers."""
        if not self.layers:
            return
        ctx = self.ctx
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        bx = max(-1.0, min(1.0, cam.vx / cam.STRAFE))
        by = max(-1.0, min(1.0, cam.pitch / math.radians(25.0)))    # looking up dips the dragon down
        shake = game.hurt * math.sin(t * 55.0) * 5.0
        bob = math.sin(t * 2.1) * 3.2 + math.sin(t * 4.3) * 1.1
        flap = math.sin(t * 2.0)
        if "dragon_fg" in self.layers:
            # The rider's bank is the dragon's bank; the cutout leans with it (the neural view rolls by
            # the full camera roll through the homography warp).
            bank = max(-1.0, min(1.0, cam.roll / cam.MAX_ROLL))
            # Keep the dragon in the lower half (clear view ahead), overscan sideways and anchor the
            # bottom so steering/bobbing can never expose the transparent layer edge.
            specs = [("dragon_fg", (640, 720), (-4 * bx + .4 * shake, 18 + 4 * by + .3 * bob),
                      12.0 * bank + 1.6 * bx, (1.12, .74))]
        else:
            specs = [
                ("dragon_left", (350, 700), (-4 * bx + shake, -16 * bx + 7 * by + bob * .5), 3.2 * bx + 1.6 * flap, 1.0 + .01 * flap),
                ("dragon_right", (930, 700), (-4 * bx + shake, 16 * bx + 7 * by + bob * .5), 3.2 * bx - 1.6 * flap, 1.0 - .01 * flap),
                ("dragon_body", (640, 710), (-3 * bx + shake, 8 * by + bob * .8), 1.4 * bx, 1.0 + .006 * by),
            ]
        fg = self.fg
        fg["size"].value = self.size
        for name, pivot, shift, rot, zoom in specs:
            if name not in self.layers:
                continue
            tex, ts = self.layers[name]
            M = layer_matrix(self.size, ts, pivot, shift, rot, zoom)
            fg["M"].write(M.T.astype("f4").tobytes())
            fg["tex_size"].value = ts
            fg["alpha"].value = 1.0
            tex.use(0)
            fg["layer"].value = 0
            self.fg_va.render(moderngl.TRIANGLES, 3)

    def _hud(self, game, stats, show_debug):
        from game import N_RINGS, RINGS_TO_WIN, TIME_LIMIT
        w, h = self.size
        s = pygame.Surface(self.size, pygame.SRCALPHA)

        def txt(msg, x, y, font, col=(255, 255, 255), shadow=False):
            if shadow:
                s.blit(font.render(msg, True, (0, 0, 0)), (x + 2, y + 2))
            s.blit(font.render(msg, True, col), (x, y))

        if getattr(game, "cinematic", False):
            bar = 54
            cx, cy = w // 2, h // 2
            pygame.draw.rect(s, (0, 0, 0, 255), (0, 0, w, bar))
            pygame.draw.rect(s, (0, 0, 0, 255), (0, h - bar, w, bar))
            cap = "AI LANDING SEQUENCE  —  sit back"
            img = self.title.render(cap, True, (232, 240, 250))
            txt(cap, cx - img.get_width() // 2, h - bar + (bar - img.get_height()) // 2,
                self.title, (232, 240, 250), shadow=True)
            self.hud.write(pygame.image.tobytes(s, "RGBA"))
            return

        if game.state != "play" and getattr(game, "landed", False):
            # Landing end card: keep the AI-generated end scene clean (no flight HUD/overlays).
            cx, cy = w // 2, h // 2
            bar = 54
            pygame.draw.rect(s, (0, 0, 0, 255), (0, 0, w, bar))
            pygame.draw.rect(s, (0, 0, 0, 255), (0, h - bar, w, bar))
            pygame.draw.rect(s, (0, 0, 0, 130), (0, cy - 108, w, 216))
            msg, col = "YOU LANDED SAFELY", (160, 240, 255)
            img = self.big.render(msg, True, col)
            s.blit(self.big.render(msg, True, (0, 0, 0)), (cx - img.get_width() // 2 + 3, cy - 64 + 3))
            s.blit(img, (cx - img.get_width() // 2, cy - 64))
            restart = "Press R to restart"
            rw = self.font.size(restart)[0]
            txt(restart, cx - rw // 2, cy + 32, self.font, (235, 235, 235))
            self.hud.write(pygame.image.tobytes(s, "RGBA"))
            return

        # top-left: health
        pygame.draw.rect(s, (10, 13, 20, 150), (18, 16, 356, 64), border_radius=10)
        pygame.draw.rect(s, (255, 225, 160, 55), (18, 16, 356, 64), 1, border_radius=10)
        txt("VITALITY", 30, 23, self.title, (245, 228, 188), shadow=True)
        txt(f"{game.hp}", 315, 22, self.title, (255, 255, 255), shadow=True)
        pygame.draw.rect(s, (38, 42, 52, 230), (30, 53, 330, 13), border_radius=6)
        hp = game.hp / 100
        if hp > 0:
            pygame.draw.rect(s, (int(225 - 125 * hp), int(65 + 155 * hp), 96, 245), (30, 53, int(330 * hp), 13), border_radius=6)

        # top-left below: ring pips and score
        pygame.draw.rect(s, (10, 13, 20, 140), (18, 86, 356, 66), border_radius=10)
        for i, r in enumerate(game.rings):
            cx, cy = 34 + i * 28, 107
            if r["state"] == "passed":
                pygame.draw.circle(s, (95, 240, 140), (cx, cy), 7)
            elif r["state"] == "missed":
                pygame.draw.circle(s, (230, 70, 60), (cx, cy), 7)
            elif i == game.next_ring:
                pygame.draw.circle(s, (255, 205, 105), (cx, cy), 8)
                pygame.draw.circle(s, (255, 245, 210), (cx, cy), 10, 1)
            else:
                pygame.draw.circle(s, (185, 155, 100), (cx, cy), 6, 2)
        txt(f"RINGS {game.passed}/{N_RINGS} (NEED {RINGS_TO_WIN})   KILLS {game.kills}   {game.t:5.1f}/{TIME_LIMIT:.0f}s",
            30, 126, self.font, (225, 232, 244))

        # crosshair
        cx, cy = w // 2, h // 2
        pygame.draw.circle(s, (255, 255, 255, 150), (cx, cy), 13, 2)
        pygame.draw.circle(s, (255, 240, 205, 230), (cx, cy), 2)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            pygame.draw.line(s, (255, 240, 205, 170), (cx + dx * 18, cy + dy * 18), (cx + dx * 25, cy + dy * 25), 2)

        if game.t < 8 and game.state == "play":
            hint = ("W/S speed  ·  SHIFT sprint  ·  A/D slip  ·  Q/E bank  ·  mouse look  ·  SPACE fire  ·  "
                    "F1 telemetry  ·  F2 warp  ·  R restart")
            txt(hint, 22, h - 32, self.small, (232, 236, 242, 210), shadow=True)
        if game.landing_active and game.state == "play":
            dist = float(np.linalg.norm(game.cam.pos - game.landing_zone["pos"]))
            hint = f"LAND IN THE GLOWING ZONE  ({dist:.0f} m)"
            img = self.title.render(hint, True, (170, 245, 255))
            txt(hint, cx - img.get_width() // 2, h - 70, self.title, (170, 245, 255), shadow=True)

        if game.state != "play":
            pygame.draw.rect(s, (0, 0, 0, 165), (0, cy - 108, w, 216))
            win = game.state == "win"
            msg, col = ("YOU RODE THE STORM", (255, 218, 122)) if win else ("THE STORM TOOK YOU", (255, 120, 95))
            img = self.big.render(msg, True, col)
            s.blit(self.big.render(msg, True, (0, 0, 0)), (cx - img.get_width() // 2 + 3, cy - 64 + 3))
            s.blit(img, (cx - img.get_width() // 2, cy - 64))
            restart = "Press R to restart"
            rw = self.font.size(restart)[0]
            txt(restart, cx - rw // 2, cy + 32, self.font, (235, 235, 235))

        if show_debug:
            lh = 19
            pw = 344
            px, py = w - pw - 16, 16
            pygame.draw.rect(s, (8, 11, 18, 145), (px, py, pw, lh * len(stats) + 38), border_radius=10)
            pygame.draw.rect(s, (140, 200, 255, 45), (px, py, pw, lh * len(stats) + 38), 1, border_radius=10)
            txt("TELEMETRY", px + 14, py + 8, self.small, (150, 190, 225))
            for i, line in enumerate(stats):
                txt(line, px + 14, py + 28 + i * lh, self.font, (190, 225, 255))

        self.hud.write(pygame.image.tobytes(s, "RGBA"))
