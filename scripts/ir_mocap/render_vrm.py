"""Headless EGL studio renderer for generic VRM/glTF avatars using GLSL 430 SSBO skinning.

Supports arbitrary mesh counts, arbitrary skin joint counts, morph-target blink,
and optional MToon shade textures / alpha cutouts.
"""

from __future__ import annotations

import cv2
import moderngl as gl
import numpy as np

from .vrm_rig import VrmRig

Y = np.array([0.0, 1.0, 0.0], dtype=np.float64)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(1e-9, float(np.linalg.norm(v)))


VERTEX = """#version 430
uniform mat4 vp;
uniform float blink;
uniform bool shadow;
layout(std430, binding = 0) readonly buffer BoneMatrices {
    mat4 bones[];
};
in vec3 point, normal, delta;
in vec4 indices, weights;
in vec2 uv;
out vec2 texcoord;
out vec3 norm, world;
void main() {
    mat4 m = bones[int(indices.x)] * weights.x
           + bones[int(indices.y)] * weights.y
           + bones[int(indices.z)] * weights.z
           + bones[int(indices.w)] * weights.w;
    vec4 v = m * vec4(point + blink * delta, 1.0);
    norm = mat3(m) * normal;
    texcoord = uv;
    world = v.xyz;
    if (shadow) {
        v.xyz = vec3(v.x - 0.45 * v.y, 0.0, v.z + 0.31 * v.y);
    }
    gl_Position = vp * v;
}
"""

FRAGMENT = """#version 430
uniform sampler2D diffuse;
uniform sampler2D shadeTex;
uniform bool hasShadeTex;
uniform vec3 eye;
uniform float cutoff;
uniform bool shadow, face, studio;
in vec3 norm, world;
in vec2 texcoord;
out vec4 frag;
void main() {
    vec4 c = texture(diffuse, texcoord);
    if (cutoff > 0.0 && c.a < cutoff) discard;
    if (shadow) {
        frag = vec4(1.0, 1.0, 1.0, 1.0);
        return;
    }
    vec3 n = normalize(norm);
    vec3 v = normalize(eye - world);
    float lit = dot(n, normalize(vec3(0.45, 1.0, -0.31)));
    float shade = 1.0 - smoothstep(-0.24, 0.03, lit);
    vec3 litCol = c.rgb * vec3(1.03, 1.025, 1.025);
    vec3 shdCol = hasShadeTex
        ? mix(texture(shadeTex, texcoord).rgb, c.rgb * vec3(0.79, 0.77, 0.85), 0.35)
        : (c.rgb * vec3(0.79, 0.77, 0.85));
    vec3 color = mix(litCol, shdCol, shade * (face ? 0.45 : 1.0));
    float rim = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 3.0);
    color += vec3(0.085, 0.087, 0.096) * rim * max(0.0, n.y + 0.25);
    color *= 1.0 - 0.18 * (1.0 - smoothstep(0.02, 0.16, abs(dot(n, v))));
    if (studio) {
        float edge = 1.0 - smoothstep(0.05, 0.65, abs(dot(n, v)));
        color = mix(color, c.rgb * vec3(1.0, 0.975, 0.975), face ? 0.42 : 0.08);
        color += vec3(0.064, 0.095, 0.126) * edge * max(0.0, n.y + 0.35);
    }
    frag = vec4(color, cutoff == 0.0 ? 1.0 : c.a);
}
"""

PLANE = """#version 330
in vec2 point;
out vec2 uv;
void main() {
    uv = (point + 1.0) * 0.5;
    gl_Position = vec4(point, 0.0, 1.0);
}
"""

GROUND = """#version 330
in vec2 uv;
uniform mat4 inv;
uniform vec3 eye;
uniform sampler2D shadowTex;
uniform vec3 leftFoot, rightFoot;
uniform bool studio;
out vec4 frag;
float contact(vec3 foot, vec2 p) {
    vec2 off = (p - foot.xz) * vec2(11.0, 8.0);
    return exp(-dot(off, off) - max(foot.y - 0.125, 0.0) * 16.0);
}
void main() {
    vec4 target = inv * vec4(uv * 2.0 - 1.0, 0.0, 1.0);
    vec3 ray = target.xyz / target.w - eye;
    vec3 p = eye - ray * eye.y / min(ray.y, -0.00001);
    float fade = smoothstep(-0.0015, -0.028, ray.y) * exp(-0.32 * dot(p.xz, p.xz));
    vec3 bg = mix(vec3(0.806, 0.849, 0.884), vec3(0.972, 0.981, 0.987), smoothstep(-0.18, 0.97, uv.y));
    vec2 grid = abs(fract(p.xz * 2.0 + 0.5) - 0.5) / max(fwidth(p.xz * 2.0), vec2(0.0001));
    float g = 1.0 - smoothstep(0.1, 0.95, min(grid.x, grid.y));
    float rad = length(p.xz);
    float ring = 1.0 - smoothstep(0.0, 0.004 + fwidth(rad), abs(rad - 0.86));
    vec3 floorColor = mix(vec3(0.948, 0.964, 0.978), vec3(0.705, 0.773, 0.812), 0.26 * g + 0.65 * ring);
    vec3 color = mix(bg, floorColor, fade);
    float sh = textureLod(shadowTex, uv, 3.0).r * 0.44 + textureLod(shadowTex, uv, 4.0).r * 0.56;
    float ambient = contact(leftFoot, p.xz) + contact(rightFoot, p.xz);
    if (studio) {
        vec2 q = (uv - vec2(0.49, 0.52)) * vec2(1.55, 0.94);
        vec3 wall = mix(vec3(0.225, 0.315, 0.47), vec3(0.395, 0.367, 0.575), uv.x);
        wall += vec3(0.295, 0.334, 0.29) * exp(-3.3 * dot(q, q));
        wall += vec3(0.055, 0.122, 0.143) * (1.0 - smoothstep(0.03, 0.95, uv.x + uv.y * 0.45));
        vec2 pool = p.xz - vec2(-0.36, 0.87);
        float light = exp(-0.30 * dot(pool, pool));
        vec3 deck = mix(vec3(0.355, 0.416, 0.59), vec3(0.83, 0.87, 0.942), light);
        float haze = smoothstep(0.14, 0.40, uv.y);
        color = mix(deck, wall, haze);
        color += vec3(0.081, 0.095, 0.118) * exp(-42.0 * pow(abs(uv.y - 0.29), 2.0));
        color *= 1.0 - 0.22 * sh - 0.34 * ambient;
        color += (fract(52.982 * fract(dot(gl_FragCoord.xy, vec2(0.06711, 0.00584)))) - 0.5) / 255.0;
    } else {
        color *= 1.0 - 0.16 * sh - 0.25 * ambient;
    }
    frag = vec4(color, 1.0);
}
"""


def view_proj_matrix(eye: np.ndarray, center: np.ndarray, aspect: float, height: float) -> np.ndarray:
    axis = _unit(eye - center)
    right = _unit(np.cross(Y, axis))
    r = np.stack([right, np.cross(axis, right), axis])
    v = np.eye(4)
    v[:3, :3] = r
    v[:3, 3] = -r @ eye
    scale = 2.0 * float(np.linalg.norm(eye - center)) / height
    return (
        np.array(
            [
                [scale / aspect, 0.0, 0.0, 0.0],
                [0.0, scale, 0.0, 0.0],
                [0.0, 0.0, -1.01, -0.201],
                [0.0, 0.0, -1.0, 0.0],
            ],
            dtype=np.float64,
        )
        @ v
    )


def _upload_mat4(uniform, m: np.ndarray) -> None:
    uniform.write(np.ascontiguousarray(m.swapaxes(-1, -2), dtype=np.float32).tobytes())


class AvatarRenderer:
    """Studio-quality headless EGL renderer for generic VRM 0.x / glTF 2.0 avatars."""

    def __init__(self, rig: VrmRig, *, studio: bool = True):
        self.rig = rig
        self.ctx = c = gl.create_standalone_context(backend="egl")
        self.shader = h = c.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
        self.floor = g = c.program(vertex_shader=PLANE, fragment_shader=GROUND)
        h["studio"].value = g["studio"].value = studio
        h["diffuse"].value = 0
        h["shadeTex"].value = 1

        self.quad = c.simple_vertex_array(
            g, c.buffer(np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]], "f4")), "point"
        )

        # Load all glTF textures.
        self.textures = []
        for tex in rig.doc.get("textures", []):
            img_meta = rig.doc["images"][tex["source"]]
            data = rig.buffer(img_meta["bufferView"])
            pix = cv2.imdecode(np.frombuffer(data, "u1"), cv2.IMREAD_UNCHANGED)
            if pix.ndim == 2:
                pix = cv2.cvtColor(pix, cv2.COLOR_GRAY2RGBA)
            elif pix.shape[2] == 3:
                pix = cv2.cvtColor(pix, cv2.COLOR_BGR2RGBA)
            else:
                pix = cv2.cvtColor(pix, cv2.COLOR_BGRA2RGBA)
            t = c.texture(pix.shape[1::-1], 4, pix.tobytes())
            t.build_mipmaps()
            t.filter = (gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR)
            self.textures.append(t)

        # Map mesh index -> skin index via nodes.
        mesh_to_skin: dict[int, int] = {}
        for n in rig.doc["nodes"]:
            if "mesh" in n and "skin" in n:
                mesh_to_skin[int(n["mesh"])] = int(n["skin"])

        # Share one SSBO upload per frame if all skins use identical joints and inverse bind matrices.
        skins = rig.doc.get("skins", [])
        self.shared_skin = False
        if len(skins) > 0:
            j0 = skins[0]["joints"]
            ibm0 = rig.array(skins[0]["inverseBindMatrices"])
            if all(
                s["joints"] == j0 and np.allclose(rig.array(s["inverseBindMatrices"]), ibm0)
                for s in skins[1:]
            ):
                self.shared_skin = True

        max_joints = max((len(s["joints"]) for s in skins), default=1)
        self.bone_ssbo = c.buffer(reserve=max_joints * 64)
        self.bone_ssbo.bind_to_storage_buffer(0)

        # Build VAOs for every primitive of every mesh.
        self.draws = []
        for mi, mesh in enumerate(rig.doc["meshes"]):
            mname = mesh.get("name", "").lower()
            is_face = any(tok in mname for tok in ("face", "eye", "eyebrow", "mouth"))
            skin_idx = mesh_to_skin.get(mi, 0)
            for p in mesh["primitives"]:
                attrs = p["attributes"]
                vals = [
                    rig.array(attrs[k]).astype(np.float32)
                    for k in ["POSITION", "NORMAL", "TEXCOORD_0", "JOINTS_0", "WEIGHTS_0"]
                ]
                if (
                    mi == rig.blink_mesh
                    and rig.blink_target >= 0
                    and "targets" in p
                    and rig.blink_target < len(p["targets"])
                    and "POSITION" in p["targets"][rig.blink_target]
                ):
                    delta = rig.array(p["targets"][rig.blink_target]["POSITION"]).astype(np.float32)
                else:
                    delta = np.zeros_like(vals[0])
                vals.append(delta)
                vbuf = c.buffer(np.concatenate(vals, axis=1).astype("<f4").tobytes())
                ibuf = c.buffer(rig.array(p["indices"]).astype("<u4").tobytes())
                vao = c.vertex_array(
                    h,
                    [
                        (
                            vbuf,
                            "3f 3f 2f 4f 4f 3f",
                            "point",
                            "normal",
                            "uv",
                            "indices",
                            "weights",
                            "delta",
                        )
                    ],
                    ibuf,
                )
                mat_idx = int(p.get("material", 0))
                self.draws.append((mat_idx, skin_idx, is_face, vao))

        self.targets: dict[tuple[int, int], tuple] = {}

    def _target(self, w: int, h: int):
        c = self.ctx
        if (w, h) not in self.targets:
            tex = c.texture((w, h), 1)
            tex.repeat_x = False
            tex.repeat_y = False
            cast = c.framebuffer(tex)
            fbo = c.simple_framebuffer((w, h), components=4, samples=4)
            out = c.simple_framebuffer((w, h), components=4)
            self.targets[(w, h)] = (tex, cast, fbo, out)
        return self.targets[(w, h)]

    def _upload_skin(self, m: np.ndarray) -> None:
        self.bone_ssbo.write(np.ascontiguousarray(m.swapaxes(-1, -2), dtype="<f4").tobytes())

    def frame(
        self,
        r: np.ndarray,
        p: np.ndarray,
        blink: float,
        center: np.ndarray,
        eye: np.ndarray,
        width: int,
        height: int,
        span: float = 2.04,
        background=None,
    ) -> np.ndarray:
        rig = self.rig
        c = self.ctx
        h = self.shader
        g = self.floor
        tex, cast, fbo, out = self._target(width, height)

        vp = view_proj_matrix(eye, center, width / height, span)
        _upload_mat4(h["vp"], vp)
        h["eye"].value = tuple(float(x) for x in eye)
        h["blink"].value = float(blink)

        skin_mats: dict[int, np.ndarray] = {}
        if self.shared_skin:
            skin_mats[0] = rig.skin_matrices(0, r, p)
            self._upload_skin(skin_mats[0])

        for shadow in (True, False):
            h["shadow"].value = shadow
            c.enable_only(gl.NOTHING)
            if shadow:
                cast.use()
                cast.clear()
            else:
                tex.build_mipmaps()
                fbo.use()
                fbo.clear()
                tex.use(0)
                _upload_mat4(g["inv"], np.linalg.inv(vp))
                g["eye"].value = tuple(float(x) for x in eye)
                g["leftFoot"].value = tuple(float(x) for x in p[rig.left_foot_id])
                g["rightFoot"].value = tuple(float(x) for x in p[rig.right_foot_id])
                if background is None:
                    self.quad.render(gl.TRIANGLE_STRIP)
                else:
                    fbo.clear(*background)
                c.enable_only(gl.DEPTH_TEST | gl.CULL_FACE | gl.BLEND)
                c.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA

            last_skin = 0 if self.shared_skin else -1
            for mat_idx, skin_idx, is_face, vao in self.draws:
                if not self.shared_skin and skin_idx != last_skin:
                    if skin_idx not in skin_mats:
                        skin_mats[skin_idx] = rig.skin_matrices(skin_idx, r, p)
                    self._upload_skin(skin_mats[skin_idx])
                    last_skin = skin_idx

                material = rig.doc["materials"][mat_idx]
                base_tex_idx = material["pbrMetallicRoughness"]["baseColorTexture"]["index"]
                self.textures[base_tex_idx].use(0)

                shade_idx = rig.mtoon_shade_tex.get(mat_idx, -1)
                if shade_idx >= 0 and shade_idx < len(self.textures):
                    self.textures[shade_idx].use(1)
                    h["hasShadeTex"].value = True
                else:
                    h["hasShadeTex"].value = False

                h["face"].value = is_face
                alpha_mode = material.get("alphaMode", "OPAQUE")
                if alpha_mode == "MASK":
                    h["cutoff"].value = float(material.get("alphaCutoff", 0.5))
                elif alpha_mode == "BLEND":
                    h["cutoff"].value = 0.12
                elif mat_idx in rig.mtoon_cutoff:
                    h["cutoff"].value = float(rig.mtoon_cutoff[mat_idx])
                else:
                    h["cutoff"].value = 0.0

                vao.render()

        c.copy_framebuffer(out, fbo)
        image = np.frombuffer(out.read(components=3, alignment=1), np.uint8).reshape(
            height, width, 3
        )
        return np.ascontiguousarray(image[::-1, :, ::-1])
