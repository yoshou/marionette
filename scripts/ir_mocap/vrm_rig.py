"""Generic VRM 0.x / glTF 2.0 rig loader, animation baker, and reader."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation


def _chunk(tag: bytes, data: bytes, pad: bytes) -> bytes:
    rem = (-len(data)) % 4
    if rem:
        data = data + pad * rem
    return struct.pack("<I4s", len(data), tag) + data


def apply_rot(m: np.ndarray, v: np.ndarray) -> np.ndarray:
    return (m @ np.asarray(v)[..., None])[..., 0]


def tr(m: np.ndarray) -> np.ndarray:
    return m.swapaxes(-1, -2)


class VrmRig:
    """Loads any VRM 0.x file or baked glTF 2.0 .glb with arbitrary node and skin joint counts."""

    def __init__(self, path: str | Path, *, zip_member: str | None = None):
        path = Path(path)
        if path.suffix.lower() == ".zip":
            with ZipFile(path) as zf:
                if zip_member is None:
                    vrms = [n for n in zf.namelist() if n.lower().endswith(".vrm")]
                    if not vrms:
                        raise ValueError(f"No .vrm found inside {path}")
                    zip_member = vrms[0]
                blob = zf.read(zip_member)
        else:
            blob = path.read_bytes()

        magic, ver, total, json_len, tag = struct.unpack_from("<4sIII4s", blob, 0)
        if (magic, ver, tag) != (b"glTF", 2, b"JSON"):
            raise ValueError(f"Invalid GLB/VRM header in {path}")
        self.doc = d = json.loads(blob[20 : 20 + json_len].decode("utf-8"))
        bin_len = d["buffers"][0]["byteLength"]
        self.raw = bytearray(blob[json_len + 28 : json_len + 28 + bin_len])
        self.nodes = d["nodes"]
        self.num_nodes = len(self.nodes)

        self.parent: dict[int, int] = {}
        self.children: list[list[int]] = [[] for _ in range(self.num_nodes)]
        for i, node in enumerate(self.nodes):
            for c in node.get("children", []):
                self.parent[c] = i
                self.children[i].append(c)

        self.bind = np.array(
            [n.get("translation", [0.0, 0.0, 0.0]) for n in self.nodes], dtype=np.float64
        )
        # Topological order (parent always before child).
        self.topo_order = self._build_topo_order()
        self.rest = self.bind.copy()
        for k in self.topo_order:
            p = self.parent.get(k)
            if p is not None:
                self.rest[k] = self.rest[p] + self.bind[k]

        self.name_to_id = {n.get("name", ""): i for i, n in enumerate(self.nodes)}

        # Resolve humanoid bones from VRM extension or extras / fallback node names.
        self.human_bones: dict[str, int] = {}
        vrm_ext = d.get("extensions", {}).get("VRM")
        if vrm_ext and "humanoid" in vrm_ext:
            for hb in vrm_ext["humanoid"].get("humanBones", []):
                self.human_bones[hb["bone"]] = int(hb["node"])
        elif "humanoidBones" in d.get("asset", {}).get("extras", {}):
            self.human_bones = {
                k: int(v) for k, v in d["asset"]["extras"]["humanoidBones"].items()
            }
        else:
            # Fallback by common VRM / Mixamo humanoid node names.
            fallback = {
                "hips": ["Hips", "hips"],
                "spine": ["Spine", "spine"],
                "chest": ["Spine2", "Chest", "chest"],
                "upperChest": ["Spine4", "UpperChest", "upperChest"],
                "neck": ["Neck", "neck"],
                "head": ["Head", "head"],
                "leftShoulder": ["LeftShoulder"],
                "rightShoulder": ["RightShoulder"],
                "leftUpperArm": ["LeftArm", "LeftUpperArm"],
                "rightUpperArm": ["RightArm", "RightUpperArm"],
                "leftLowerArm": ["LeftForeArm", "LeftLowerArm"],
                "rightLowerArm": ["RightForeArm", "RightLowerArm"],
                "leftHand": ["LeftHand"],
                "rightHand": ["RightHand"],
                "leftUpperLeg": ["LeftUpLeg", "LeftUpperLeg"],
                "rightUpperLeg": ["RightUpLeg", "RightUpperLeg"],
                "leftLowerLeg": ["LeftLeg", "LeftLowerLeg"],
                "rightLowerLeg": ["RightLeg", "RightLowerLeg"],
                "leftFoot": ["LeftFoot"],
                "rightFoot": ["RightFoot"],
                "leftToes": ["LeftToeBase", "LeftToes"],
                "rightToes": ["RightToeBase", "RightToes"],
            }
            for b, cands in fallback.items():
                for cn in cands:
                    if cn in self.name_to_id:
                        self.human_bones[b] = self.name_to_id[cn]
                        break

        self.hips_id = self.human_bones["hips"]
        self.left_foot_id = self.human_bones["leftFoot"]
        self.right_foot_id = self.human_bones["rightFoot"]
        self.head_id = self.human_bones["head"]

        # Resolve blink morph target (mesh index, node index, target index, target count).
        self.blink_mesh = -1
        self.blink_node = -1
        self.blink_target = -1
        self.blink_target_count = 0
        if vrm_ext and "blendShapeMaster" in vrm_ext:
            for grp in vrm_ext["blendShapeMaster"].get("blendShapeGroups", []):
                if grp.get("presetName") == "blink" and grp.get("binds"):
                    b0 = grp["binds"][0]
                    self.blink_mesh = int(b0["mesh"])
                    self.blink_target = int(b0["index"])
                    prim0 = d["meshes"][self.blink_mesh]["primitives"][0]
                    self.blink_target_count = len(prim0.get("targets", []))
                    for ni, n in enumerate(self.nodes):
                        if n.get("mesh") == self.blink_mesh:
                            self.blink_node = ni
                            break
                    break
        elif "blinkMeta" in d.get("asset", {}).get("extras", {}):
            bm = d["asset"]["extras"]["blinkMeta"]
            self.blink_mesh = int(bm["mesh"])
            self.blink_node = int(bm["node"])
            self.blink_target = int(bm["target"])
            self.blink_target_count = int(bm["count"])

        # Resolve secondary animation bone groups from VRM extension.
        self.secondary_groups: dict[str, list[list[int]]] = {}
        if vrm_ext and "secondaryAnimation" in vrm_ext:
            for bg in vrm_ext["secondaryAnimation"].get("boneGroups", []):
                label = bg.get("comment", "group")
                chains: list[list[int]] = []
                for root_b in bg.get("bones", []):
                    chain: list[int] = []
                    cur = int(root_b)
                    while cur is not None:
                        chain.append(cur)
                        ch = self.children[cur]
                        cur = ch[0] if ch else None
                    if len(chain) >= 2:
                        # Exclude leaf *_end dummy nodes from rotation list if leaf has no children
                        chains.append(chain[:-1] if self.nodes[chain[-1]].get("name", "").endswith("_end") else chain)
                self.secondary_groups[label] = chains

        # Resolve MToon shade textures and material cutout rules.
        self.mtoon_shade_tex: dict[int, int] = {}
        self.mtoon_cutoff: dict[int, float] = {}
        if vrm_ext and "materialProperties" in vrm_ext:
            for mi, mp in enumerate(vrm_ext["materialProperties"]):
                tp = mp.get("textureProperties", {})
                if "_ShadeTexture" in tp:
                    self.mtoon_shade_tex[mi] = int(tp["_ShadeTexture"])
                fp = mp.get("floatProperties", {})
                if fp.get("_BlendMode", 0) == 1:
                    self.mtoon_cutoff[mi] = float(fp.get("_Cutoff", 0.5))
        elif "mtoonMeta" in d.get("asset", {}).get("extras", {}):
            mm = d["asset"]["extras"]["mtoonMeta"]
            self.mtoon_shade_tex = {int(k): int(v) for k, v in mm.get("shadeTex", {}).items()}
            self.mtoon_cutoff = {int(k): float(v) for k, v in mm.get("cutoff", {}).items()}

        # Extract shoe sole contact vertices in foot-local coordinates.
        self.shoe = self._extract_shoe_vertices()

        # Cache skin inverse bind matrices.
        self._ibm_cache: dict[int, np.ndarray] = {}

    def _build_topo_order(self) -> list[int]:
        visited = [False] * self.num_nodes
        order: list[int] = []

        def dfs(k: int) -> None:
            if visited[k]:
                return
            p = self.parent.get(k)
            if p is not None:
                dfs(p)
            visited[k] = True
            order.append(k)

        for i in range(self.num_nodes):
            dfs(i)
        return order

    def _extract_shoe_vertices(self) -> list[np.ndarray]:
        d = self.doc
        cand_verts = []
        # Prefer boots / body_under mesh if present.
        pref = None
        for mi, m in enumerate(d.get("meshes", [])):
            mn = m.get("name", "").lower()
            if "boots" in mn or "shoe" in mn or "body_under" in mn:
                pref = mi
                break
        if pref is not None:
            for prim in d["meshes"][pref]["primitives"]:
                cand_verts.append(self.array(prim["attributes"]["POSITION"]))
        else:
            for m in d.get("meshes", []):
                for prim in m["primitives"]:
                    if "POSITION" in prim["attributes"]:
                        cand_verts.append(self.array(prim["attributes"]["POSITION"]))
        xyz = np.concatenate(cand_verts, axis=0) if cand_verts else np.zeros((0, 3))
        shoes = []
        for sign, fid in [(-1.0, self.left_foot_id), (1.0, self.right_foot_id)]:
            pts = xyz[(xyz[:, 0] * sign > 0.0) & (xyz[:, 1] < 0.04)]
            if len(pts) > 0:
                # Subsample dense sole vertices to keep fast while preserving convex hull extremes.
                local = pts - self.rest[fid]
                if len(local) > 256:
                    idx = np.linspace(0, len(local) - 1, 256).astype(int)
                    low_idx = np.argsort(local[:, 1])[:64]
                    sel = np.unique(np.concatenate([idx, low_idx]))
                    local = local[sel]
                shoes.append(local.astype(np.float64))
            else:
                sole_y = -self.rest[fid][1]
                shoes.append(
                    np.array(
                        [
                            [-0.04, sole_y, -0.14],
                            [0.04, sole_y, -0.14],
                            [-0.04, sole_y, 0.05],
                            [0.04, sole_y, 0.05],
                        ],
                        dtype=np.float64,
                    )
                )
        return shoes

    def trace_chain(self, ancestor: int, descendant: int) -> list[int]:
        rev = []
        cur = descendant
        while cur is not None:
            rev.append(cur)
            if cur == ancestor:
                break
            cur = self.parent.get(cur)
        if not rev or rev[-1] != ancestor:
            return [ancestor, descendant]
        return list(reversed(rev))

    def array(self, i: int) -> np.ndarray:
        a = self.doc["accessors"][i]
        v = self.doc["bufferViews"][a["bufferView"]]
        n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
        dtype = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
        return np.frombuffer(
            self.raw,
            dtype=dtype,
            count=n * a["count"],
            offset=v.get("byteOffset", 0) + a.get("byteOffset", 0),
        ).reshape(-1, n)

    def buffer(self, bv_idx: int) -> bytes:
        view = self.doc["bufferViews"][bv_idx]
        off = view.get("byteOffset", 0)
        return bytes(self.raw[off : off + view["byteLength"]])

    def fk(self, local: np.ndarray, hips: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Forward kinematics for T frames. local: (T, N, 3, 3), hips: (T, 3)."""
        rot = local.copy()
        pos = np.broadcast_to(self.bind, (len(hips), *self.bind.shape)).copy()
        pos[:, self.hips_id] = hips
        for k in self.topo_order:
            p = self.parent.get(k)
            if p is not None:
                pos[:, k] = pos[:, p] + apply_rot(rot[:, p], pos[:, k])
                rot[:, k] = rot[:, p] @ local[:, k]
        return rot, pos

    def _add_accessor(self, x: np.ndarray) -> int:
        a = np.ascontiguousarray(x, dtype="<f4")
        if a.ndim == 1:
            a = a[:, None]
        views = self.doc["bufferViews"]
        acc = self.doc["accessors"]
        self.raw.extend(b"\x00" * (-len(self.raw) % 4))
        views.append(dict(buffer=0, byteLength=a.nbytes, byteOffset=len(self.raw)))
        self.raw.extend(a.tobytes())
        acc.append(
            dict(
                bufferView=len(views) - 1,
                componentType=5126,
                count=len(a),
                type={1: "SCALAR", 3: "VEC3", 4: "VEC4"}[a.shape[1]],
                min=a.min(0).tolist(),
                max=a.max(0).tolist(),
            )
        )
        return len(acc) - 1

    def animate(
        self, name: str, local: np.ndarray, hips: np.ndarray, blink: np.ndarray, fps: float
    ) -> None:
        t = self._add_accessor(np.arange(len(local), dtype=np.float64) / fps)
        channels = []
        samplers = []

        def add_channel(node_idx: int, path: str, arr: np.ndarray) -> None:
            assert np.isfinite(arr).all(), f"Non-finite value in {path} for node {node_idx}"
            channels.append(dict(sampler=len(samplers), target=dict(node=node_idx, path=path)))
            samplers.append(dict(input=t, interpolation="LINEAR", output=self._add_accessor(arr)))

        add_channel(self.hips_id, "translation", hips)
        eye3 = np.eye(3)
        for i in range(self.num_nodes):
            if np.allclose(local[:, i], eye3, atol=1e-6):
                continue
            q = Rotation.from_matrix(local[:, i]).as_quat()
            if len(q) > 1:
                dots = (q[1:] * q[:-1]).sum(axis=1)
                q[1:] *= np.cumprod(np.where(dots < 0.0, -1.0, 1.0))[:, None]
            add_channel(i, "rotation", q)

        if (
            self.blink_node >= 0
            and self.blink_target >= 0
            and self.blink_target_count > 0
            and np.any(blink > 0)
        ):
            weights = np.zeros((len(local), self.blink_target_count), dtype=np.float32)
            weights[:, self.blink_target] = blink.astype(np.float32)
            add_channel(self.blink_node, "weights", weights.ravel())

        self.doc.setdefault("animations", []).append(
            dict(name=name, channels=channels, samplers=samplers)
        )

    def avatar_title(self) -> str:
        meta = self.doc.get("extensions", {}).get("VRM", {}).get("meta")
        if not meta:
            meta = self.doc.get("asset", {}).get("extras", {}).get("sourceVRM", {})
        return str(meta.get("title", "")).strip() or "Avatar"

    def avatar_credit(self) -> str:
        meta = self.doc.get("extensions", {}).get("VRM", {}).get("meta")
        if not meta:
            meta = self.doc.get("asset", {}).get("extras", {}).get("sourceVRM", {})
        title = str(meta.get("title", "")).strip()
        author = str(meta.get("author", "")).strip()
        if title:
            return f"{title} © {author}" if author else title
        return author or ""

    def save(
        self,
        path: str | Path,
        *,
        recording: str = "",
        dataset: str = "Marionette_IR",
    ) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        d = self.doc
        extras = d.setdefault("asset", {}).setdefault("extras", {})
        credit = self.avatar_credit()
        if "extensions" in d and "VRM" in d["extensions"]:
            vrm_meta = d["extensions"].pop("VRM").get("meta", {})
            extras["sourceVRM"] = vrm_meta
            if not d["extensions"]:
                d.pop("extensions")
        if "extensionsUsed" in d and "VRM" in d["extensionsUsed"]:
            d["extensionsUsed"].remove("VRM")

        # Preserve metadata needed for lossless reload & faithful studio rendering.
        extras["humanoidBones"] = self.human_bones
        if self.blink_mesh >= 0:
            extras["blinkMeta"] = dict(
                mesh=self.blink_mesh,
                node=self.blink_node,
                target=self.blink_target,
                count=self.blink_target_count,
            )
        if self.mtoon_shade_tex or self.mtoon_cutoff:
            extras["mtoonMeta"] = dict(
                shadeTex={str(k): v for k, v in self.mtoon_shade_tex.items()},
                cutoff={str(k): v for k, v in self.mtoon_cutoff.items()},
            )

        # Apply MToon cutout rules to standard glTF materials so external viewers render alpha cutouts cleanly.
        for mi, mat in enumerate(d.get("materials", [])):
            if mi in self.mtoon_cutoff:
                mat["alphaMode"] = "MASK"
                mat["alphaCutoff"] = self.mtoon_cutoff[mi]
            elif mat.get("alphaMode") != "MASK":
                mat.pop("alphaCutoff", None)

        d["buffers"][0]["byteLength"] = len(self.raw)
        source_label = f"{dataset} {recording}".strip() if recording else dataset
        d["asset"]["copyright"] = f"{credit} / {source_label}" if credit else source_label

        chunks = _chunk(
            b"JSON",
            json.dumps(d, separators=(",", ":"), allow_nan=False).encode("utf-8"),
            b" ",
        ) + _chunk(b"BIN\x00", bytes(self.raw), b"\x00")
        path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks)

    def read(self, anim_idx: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Read back baked glTF animation and return (world_rot, world_pos, blink, fps)."""
        anim = self.doc["animations"][anim_idx]
        times = self.array(anim["samplers"][0]["input"])[:, 0].astype(np.float64)
        nf = len(times)
        fps = float(1.0 / np.median(np.diff(times))) if nf >= 2 else 30.0
        local = np.broadcast_to(np.eye(3), (nf, self.num_nodes, 3, 3)).copy()
        hips = np.broadcast_to(self.bind[self.hips_id], (nf, 3)).copy()
        blink = np.zeros(nf, dtype=np.float64)

        for ch in anim["channels"]:
            arr = self.array(anim["samplers"][ch["sampler"]]["output"])
            k = int(ch["target"]["node"])
            p = ch["target"]["path"]
            if p == "translation" and k == self.hips_id:
                hips = arr.astype(np.float64)
            elif p == "weights" and k == self.blink_node and self.blink_target >= 0:
                blink = arr.reshape(nf, -1)[:, self.blink_target].astype(np.float64)
            elif p == "rotation":
                local[:, k] = Rotation.from_quat(arr).as_matrix()

        world_rot, world_pos = self.fk(local, hips)
        return world_rot, world_pos, blink, fps

    def skin_matrices(self, skin_idx: int, r: np.ndarray, p: np.ndarray) -> np.ndarray:
        """Compute (num_joints, 4, 4) skinning matrices for a single frame."""
        skin = self.doc["skins"][skin_idx]
        joints = skin["joints"]
        if skin_idx not in self._ibm_cache:
            self._ibm_cache[skin_idx] = tr(
                self.array(skin["inverseBindMatrices"]).reshape(-1, 4, 4).astype(np.float64)
            )
        ibm = self._ibm_cache[skin_idx]
        m = np.zeros((len(joints), 4, 4), dtype=np.float32)
        m[:, :3, :3] = r[joints]
        m[:, :3, 3] = p[joints]
        m[:, 3, 3] = 1.0
        return (m @ ibm).astype(np.float32)
