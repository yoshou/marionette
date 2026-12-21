"""Offline retargeting from Marionette 15-bone IR tracking (IRTR) to any VRM 0.x avatar.

Produces:
  - Baked standard glTF 2.0 animation (.glb)
  - Optional motion.npz with timestamps, root trajectory, and bone positions
  - Optional quality.json summary
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation, Slerp

from .vrm_rig import VrmRig, apply_rot, tr

FPS_OUT = 30000.0 / 1001.0  # Default output framerate (29.97 fps)
X_AXIS, Y_AXIS, Z_AXIS = np.eye(3)
S_XZ = np.diag([-1.0, 1.0, -1.0])

PARENTS_15 = {
    "Chest": "Spine",
    "Neck": "Chest",
    "upper_arm.L": "Chest",
    "lower_arm.L": "upper_arm.L",
    "hand.L": "lower_arm.L",
    "upper_arm.R": "Chest",
    "lower_arm.R": "upper_arm.R",
    "hand.R": "lower_arm.R",
    "upper_leg.L": "Spine",
    "lower_leg.L": "upper_leg.L",
    "foot.L": "lower_leg.L",
    "upper_leg.R": "Spine",
    "lower_leg.R": "upper_leg.R",
    "foot.R": "lower_leg.R",
}


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(1e-9, np.linalg.norm(v, axis=-1, keepdims=True))


def mag(v: np.ndarray) -> np.ndarray:
    return np.linalg.norm(v, axis=-1)


def dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a * b).sum(axis=-1)


def rv(w: np.ndarray) -> np.ndarray:
    return Rotation.from_rotvec(w).as_matrix()


def log_so3(R: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(R).as_rotvec()


def arc_rot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = unit(a), unit(b)
    c = np.cross(a, b)
    ang = np.arctan2(mag(c), dot(a, b))
    return rv(unit(c) * ang[..., None])


def axis_angle(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    return rv(axis * np.asarray(angle)[..., None])


def project_so3(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    det = np.linalg.det(R)
    neg = det < 0
    if np.any(neg):
        U[neg, :, 2] *= -1.0
        R = U @ Vt
    return R


def smooth_rotations(R_seq: np.ndarray, sigma: float) -> np.ndarray:
    """Zero-phase quaternion smoothing with hemisphere sign alignment."""
    if sigma <= 0.0 or len(R_seq) < 3:
        return R_seq.copy()
    q = Rotation.from_matrix(R_seq).as_quat()
    # Continuous hemisphere unwrapping.
    dots = (q[1:] * q[:-1]).sum(axis=1)
    flips = np.cumprod(np.where(dots < 0.0, -1.0, 1.0))
    q[1:] *= flips[:, None]
    q_s = gaussian_filter1d(q, sigma=sigma, axis=0, mode="nearest")
    q_s /= np.maximum(1e-9, np.linalg.norm(q_s, axis=1, keepdims=True))
    return Rotation.from_quat(q_s).as_matrix()


def resample_rotations(t_src: np.ndarray, R_src: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    slerp = Slerp(t_src, Rotation.from_matrix(R_src))
    return slerp(np.clip(t_dst, t_src[0], t_src[-1])).as_matrix()


def load_irtr(path: str | Path):
    with open(path, "rb") as f:
        magic, ver, nf, nb, fps, t0 = struct.unpack("<4sIIIdd", f.read(32))
        assert magic == b"IRTR" and ver == 1
        bones = []
        for _ in range(nb):
            (blen,) = struct.unpack("<I", f.read(4))
            bones.append(f.read(blen).decode("utf-8"))
        fnos = np.zeros(nf, dtype=np.uint64)
        ts = np.zeros(nf, dtype=np.float64)
        valid = np.zeros(nf, dtype=np.uint8)
        med_err = np.zeros(nf, dtype=np.float32)
        art_dist = np.zeros(nf, dtype=np.float32)
        poses = np.zeros((nf, nb, 4, 4), dtype=np.float64)
        for i in range(nf):
            fnos[i], ts[i], valid[i], med_err[i], art_dist[i] = struct.unpack("<QdBff", f.read(25))
            raw_m = np.frombuffer(f.read(nb * 64), dtype="<f4").reshape(nb, 4, 4)
            poses[i] = raw_m.swapaxes(-1, -2).astype(np.float64)
    return dict(
        bones=bones,
        fnos=fnos,
        ts=ts,
        t0=t0,
        fps=fps,
        valid=valid,
        med_err=med_err,
        art_dist=art_dist,
        poses=poses,
    )


def load_default_pose(path: str | Path) -> dict[str, np.ndarray]:
    with open(path) as f:
        d = json.load(f)
    out = {}
    for b in d["bones"]:
        m = np.array(b["transform"], dtype=np.float64).reshape(4, 4).T
        out[b["name"]] = m
    return out


def compute_facing_yaw(world_hips_R: np.ndarray) -> np.ndarray:
    """Compute constant horizontal rotation about Y so median avatar front faces -Z (toward camera)."""
    # In raw VRM 0.x coordinates, avatar front is -Z (column 2 negated).
    front = -world_hips_R[:, :, 2]
    front_xz = front.copy()
    front_xz[:, 1] = 0.0
    med = np.median(unit(front_xz), axis=0)
    # Current yaw of front relative to -Z = (0, 0, -1):
    # front = (sin(a), 0, -cos(a)) -> rotate by -a around Y to align to (0, 0, -1).
    yaw = np.arctan2(med[0], -med[2])
    return axis_angle(Y_AXIS, -yaw)


def apply_secondary_motion(
    rig: VrmRig,
    local: np.ndarray,
    world_rot: np.ndarray,
    world_pos: np.ndarray,
    fps: float,
) -> None:
    """Bake gravity drape, thigh clearance, and inertial lag for VRM secondary bone chains."""
    T = len(local)
    hips_pos = world_pos[:, rig.hips_id]
    # Smoothed root acceleration in world space.
    vel = np.gradient(gaussian_filter1d(hips_pos, 1.5, axis=0, mode="nearest"), axis=0) * fps
    acc = np.gradient(vel, axis=0) * fps
    acc = np.clip(acc, -12.0, 12.0)

    ul_l = rig.human_bones["leftUpperLeg"]
    ul_r = rig.human_bones["rightUpperLeg"]
    ll_l = rig.human_bones["leftLowerLeg"]
    ll_r = rig.human_bones["rightLowerLeg"]
    bind_ul_l = unit(rig.bind[ll_l])
    bind_ul_r = unit(rig.bind[ll_r])

    for grp_name, chains in rig.secondary_groups.items():
        if not chains:
            continue
        root_names = [rig.nodes[c[0]].get("name", "").lower() for c in chains]
        grp_lower = grp_name.lower()
        is_skirt = "skirt" in grp_lower or any(
            n.startswith("sk_") or "skirt" in n for n in root_names
        )
        is_hair = "hair" in grp_lower or any(
            "hair" in n or "mituami" in n for n in root_names
        )
        is_scarf = "scarf" in grp_lower or any(
            "scarf" in n or "ribbon" in n for n in root_names
        )
        is_frill = "frill" in grp_lower or any(
            n.startswith("fri_") or "frill" in n for n in root_names
        )

        # Precompute rest direction of each bone (vector toward its first child).
        for chain in chains:
            parent_root = rig.parent.get(chain[0])
            if parent_root is None:
                continue
            p_rot = world_rot[:, parent_root]  # (T, 3, 3)

            # Compute parent angular velocity in parent frame for lag inertia.
            dR = tr(p_rot[:-1]) @ p_rot[1:]
            ang_vel = np.zeros((T, 3), dtype=np.float64)
            ang_vel[1:] = log_so3(dR) * fps
            ang_vel[0] = ang_vel[1] if T > 1 else 0.0
            ang_vel = gaussian_filter1d(ang_vel, 1.5, axis=0, mode="nearest")

            # World down direction expressed in parent_root local frame.
            down_in_parent = apply_rot(tr(p_rot), np.broadcast_to(-Y_AXIS, (T, 3)))
            # World inertia force (-acc) in parent frame.
            inertia_in_parent = apply_rot(tr(p_rot), -acc)

            # Chain root radial direction in parent XZ plane (for skirt thigh clearance).
            b0 = rig.bind[chain[0]]
            radial_xz = unit(np.array([b0[0], 0.0, b0[2]], dtype=np.float64))

            if is_skirt:
                # Use the actual modeled rest direction of this skirt panel (already flared nicely).
                rest_dir = (
                    unit(rig.bind[chain[1]])
                    if len(chain) >= 2 and np.linalg.norm(rig.bind[chain[1]]) > 1e-4
                    else unit(np.array([radial_xz[0] * 0.35, -0.94, radial_xz[2] * 0.35]))
                )
                # Left and right thigh directions expressed in parent_root (Spine) frame.
                leg_l = apply_rot(tr(p_rot) @ world_rot[:, ul_l], bind_ul_l)
                leg_r = apply_rot(tr(p_rot) @ world_rot[:, ul_r], bind_ul_r)

                # Compute panel-specific thigh push only when a thigh actually approaches this panel.
                flare = np.zeros(T, dtype=np.float64)
                for s, leg in enumerate((leg_l, leg_r)):
                    side_sign = -1.0 if s == 0 else 1.0
                    bias = np.clip(0.8 + side_sign * radial_xz[0] * 1.3, 0.0, 1.0)
                    # Alignment between leg direction and this panel's outward XZ direction.
                    align = np.clip(dot(leg, radial_xz), 0.0, 1.0)
                    # Only flare when thigh swings outward past the rest panel angle (~25 deg).
                    reach = np.arctan2(dot(leg, radial_xz), np.maximum(0.15, -leg[:, 1]))
                    flare = np.maximum(flare, np.clip(reach - 0.38, 0.0, 0.85) * bias * (align > 0.15))

                # Blend rest direction gently toward world gravity (-Y in parent frame) + soft inertia.
                # Project gravity drape to stay below/along rest flare without ever flipping upward.
                grav_target = unit(
                    down_in_parent + 0.35 * radial_xz[None, :]
                )
                # Stronger drape on back panels so bowing lets the rear skirt/train hang down naturally.
                grav_w = 0.65 if radial_xz[2] > 0.15 else 0.45
                target_dir = unit(
                    (1.0 - grav_w) * rest_dir[None, :]
                    + grav_w * grav_target
                    + 0.015 * inertia_in_parent
                )
                # Apply outward thigh clearance rotation around tangent axis (-Y x radial_xz).
                if np.any(flare > 1e-4):
                    tan_axis = unit(np.cross(-Y_AXIS, radial_xz))
                    R_flare = axis_angle(tan_axis, flare * 0.75)
                    target_dir = unit(apply_rot(R_flare, target_dir))

                rot_total = log_so3(arc_rot(np.broadcast_to(rest_dir, (T, 3)), target_dir))
                rot_total = gaussian_filter1d(rot_total, 2.0, axis=0, mode="nearest")
                ang = mag(rot_total)
                rot_total *= np.minimum(1.0, 0.90 / np.maximum(ang, 1e-6))[:, None]

                weights = [0.60 * (0.48 ** ci) for ci in range(len(chain))]
                wsum = sum(weights)
                for ci, nid in enumerate(chain):
                    delay = min(ci, 2)
                    src = np.roll(rot_total, delay, axis=0)
                    src[:delay] = rot_total[0]
                    local[:, nid] = rv(src * (weights[ci] / wsum))

            elif is_hair:
                # Hair hangs toward world down with head rotation lag and acceleration sway.
                rest_dir = (
                    unit(rig.bind[chain[1]])
                    if len(chain) >= 2 and np.linalg.norm(rig.bind[chain[1]]) > 1e-4
                    else -Y_AXIS
                )
                # Only apply gravity correction when rest hair points roughly downward.
                grav_dir = unit(0.55 * rest_dir[None, :] + 0.45 * down_in_parent)
                grav_rv = log_so3(arc_rot(np.broadcast_to(rest_dir, (T, 3)), grav_dir))
                lag_rv = -0.055 * ang_vel + 0.015 * np.cross(rest_dir[None, :], inertia_in_parent)
                drive = gaussian_filter1d(grav_rv + lag_rv, 1.5, axis=0, mode="nearest")
                drive = np.clip(drive, -0.45, 0.45)

                for ci, nid in enumerate(chain):
                    w = 0.55 if ci == 0 else (0.35 / (ci + 1))
                    delay = min(ci, 3)
                    src = np.roll(drive, delay, axis=0)
                    src[:delay] = drive[0]
                    local[:, nid] = rv(src * w)

            elif is_scarf or is_frill:
                grav_w = 0.45 if is_scarf else 0.30
                target_dir = unit(
                    (1.0 - grav_w) * (-Y_AXIS)[None, :]
                    + grav_w * down_in_parent
                    + 0.012 * inertia_in_parent
                )
                drive = log_so3(arc_rot(np.broadcast_to(-Y_AXIS, (T, 3)), target_dir))
                drive = gaussian_filter1d(drive, 1.8, axis=0, mode="nearest")
                drive = np.clip(drive, -0.55, 0.55)
                for ci, nid in enumerate(chain):
                    w = 0.65 / (ci + 1)
                    local[:, nid] = rv(drive * w)


def highpass_jitter_mm(xyz_m: np.ndarray, fps: float, cutoff_hz: float = 5.0) -> float:
    """95th percentile of 5 Hz high-pass component magnitude in millimetres."""
    if len(xyz_m) < 30:
        return 0.0
    b, a = butter(4, cutoff_hz / (0.5 * fps), btype="high")
    hp = filtfilt(b, a, xyz_m, axis=0)
    return float(np.percentile(mag(hp) * 1000.0, 95))


def retarget_ir_to_vrm(
    irtr_path: Path,
    default_pose_path: Path,
    vrm_path: Path,
    output_glb: Path,
    output_npz: Path | None = None,
    output_quality: Path | None = None,
    *,
    clip_name: str = "IR_Mocap",
    recording: str = "",
    dataset: str = "Marionette_IR",
    fps_out: float = FPS_OUT,
    start_sec: float | None = None,
    stop_sec: float | None = None,
    smooth_sigma_90: float = 1.6,
) -> dict:
    irtr = load_irtr(irtr_path)
    default_pose = load_default_pose(default_pose_path)
    rig = VrmRig(vrm_path)

    bones = irtr["bones"]
    bone_idx = {b: i for i, b in enumerate(bones)}
    valid_mask = irtr["valid"] == 1
    t_rel_all = (irtr["ts"] - irtr["t0"]) * 1e-3

    # Trim exit tail where subject leaves capture volume (med_err spikes at very end).
    valid_indices = np.flatnonzero(valid_mask)
    if len(valid_indices) == 0:
        raise RuntimeError("No valid tracked frames in IRTR file")

    if start_sec is None:
        start_sec = float(t_rel_all[valid_indices[0]])
    if stop_sec is None:
        # Exclude trailing exit frames where med_err > 50mm at the end of sequence.
        last_good = valid_indices[-1]
        while last_good > valid_indices[0] and irtr["med_err"][last_good] > 0.045:
            last_good -= 1
        stop_sec = float(t_rel_all[last_good])

    sel = valid_mask & (t_rel_all >= start_sec) & (t_rel_all <= stop_sec)
    idx_90 = np.flatnonzero(sel)
    t_90 = t_rel_all[idx_90]
    ts_ms_90 = irtr["ts"][idx_90]
    poses_90 = irtr["poses"][idx_90]  # (N90, 15, 4, 4)
    med_err_90 = irtr["med_err"][idx_90]
    art_dist_90 = irtr["art_dist"][idx_90]

    # Ensure strictly increasing timestamps for Slerp.
    keep = np.concatenate([[True], np.diff(t_90) > 1e-6])
    idx_90 = idx_90[keep]
    t_90 = t_90[keep]
    ts_ms_90 = ts_ms_90[keep]
    poses_90 = poses_90[keep]
    med_err_90 = med_err_90[keep]
    art_dist_90 = art_dist_90[keep]

    # 1. Compute normalized world rotations in VRM 0.x space at 90 fps, smooth, then resample to 29.97 fps.
    duration = t_90[-1] - t_90[0]
    n_out = int(np.floor(duration * fps_out)) + 1
    t_out = t_90[0] + np.arange(n_out, dtype=np.float64) / fps_out
    ts_ms_out = np.interp(t_out, t_90, ts_ms_90)

    norm_world_vrm: dict[str, np.ndarray] = {}
    for b in bones:
        bi = bone_idx[b]
        R_raw = poses_90[:, bi, :3, :3]  # (N90, 3, 3)
        R_tpose = default_pose[b][:3, :3]
        # Normalized rotation in TrackingModel space: R_norm = R_raw @ R_tpose^T
        R_norm = project_so3(R_raw @ R_tpose.T)
        # Convert to VRM 0.x space (+Y up, -Z front, -X left) via S_xz conjugation.
        R_vrm_90 = S_XZ[None] @ R_norm @ S_XZ[None]
        # Gentle zero-phase smoothing at 90 fps removes marker jitter while preserving sharp motion.
        sig = smooth_sigma_90 * (1.25 if "hand" in b or "Neck" in b else 1.0)
        R_vrm_90 = smooth_rotations(R_vrm_90, sig)
        norm_world_vrm[b] = resample_rotations(t_90, R_vrm_90, t_out)

    # Constant facing alignment so the actor's median front faces -Z (toward studio camera).
    R_face = compute_facing_yaw(norm_world_vrm["Spine"])
    for b in bones:
        norm_world_vrm[b] = R_face[None] @ norm_world_vrm[b]

    # Root translation (Spine position in VRM space, smoothed & resampled).
    spine_pos_90 = (poses_90[:, bone_idx["Spine"], :3, 3] @ S_XZ.T) @ R_face.T
    spine_pos_90 = gaussian_filter1d(spine_pos_90, sigma=smooth_sigma_90, axis=0, mode="nearest")
    spine_pos = np.column_stack([np.interp(t_out, t_90, spine_pos_90[:, c]) for c in range(3)])

    # Leg-length scale factor from actual tracked subject legs to target VRM legs.
    ul_pos_90 = poses_90[:, bone_idx["upper_leg.L"], :3, 3]
    ft_pos_90 = poses_90[:, bone_idx["foot.L"], :3, 3]
    ur_pos_90 = poses_90[:, bone_idx["upper_leg.R"], :3, 3]
    fr_pos_90 = poses_90[:, bone_idx["foot.R"], :3, 3]
    # Use 90th percentile (straightest legs) for true extended leg length.
    src_leg_len = float(
        0.5 * (np.percentile(mag(ul_pos_90 - ft_pos_90), 90) + np.percentile(mag(ur_pos_90 - fr_pos_90), 90))
    )
    vrm_leg_len = float(
        np.linalg.norm(
            rig.rest[rig.human_bones["leftUpperLeg"]] - rig.rest[rig.human_bones["leftFoot"]]
        )
    )
    leg_scale = vrm_leg_len / max(0.3, src_leg_len)
    print(f"Leg scale: src={src_leg_len:.4f}m -> vrm={vrm_leg_len:.4f}m (scale={leg_scale:.4f})")

    # Center horizontal trajectory near origin (0, 0).
    origin_xz = np.median(spine_pos[:, [0, 2]], axis=0)
    hips_pos = spine_pos.copy()
    hips_pos[:, 0] = (hips_pos[:, 0] - origin_xz[0]) * leg_scale
    hips_pos[:, 2] = (hips_pos[:, 2] - origin_xz[1]) * leg_scale
    hips_pos[:, 1] = hips_pos[:, 1] * leg_scale

    # 2. Populate VRM local rotations for all nodes.
    T = n_out
    local = np.broadcast_to(np.eye(3), (T, rig.num_nodes, 3, 3)).copy()
    hb = rig.human_bones

    # Hips global rotation.
    R_hips = norm_world_vrm["Spine"]
    local[:, hb["hips"]] = R_hips

    # Smooth spine distribution across the VRM spine chain (spine -> ... -> upperChest/chest).
    spine_top = hb.get("upperChest", hb["chest"])
    spine_chain = rig.trace_chain(hb["spine"], spine_top)
    R_spine_rel = tr(R_hips) @ norm_world_vrm["Chest"]
    rv_spine = log_so3(R_spine_rel)
    if len(spine_chain) == 5:
        sw = [0.18, 0.20, 0.24, 0.20, 0.18]
    else:
        sw = [1.0 / len(spine_chain)] * len(spine_chain)
    R_chest_world = R_hips.copy()
    for nid, w in zip(spine_chain, sw):
        step_R = rv(rv_spine * w)
        local[:, nid] = step_R
        R_chest_world = R_chest_world @ step_R

    # Neck + Head smooth distribution with anatomical angle clamp.
    neck_chain = rig.trace_chain(hb["neck"], hb["head"])
    R_neck_rel = tr(R_chest_world) @ norm_world_vrm["Neck"]
    rv_neck = log_so3(R_neck_rel)
    rv_neck = np.clip(rv_neck, [-0.85, -1.25, -0.60], [0.85, 1.25, 0.60])
    if len(neck_chain) == 2:
        nw = [0.45, 0.55]
    else:
        nw = [1.0 / len(neck_chain)] * len(neck_chain)
    for nid, w in zip(neck_chain, nw):
        local[:, nid] = rv(rv_neck * w)

    # Arms with natural shoulder (clavicle) elevation.
    for side, sgn, sh_key, ua_key, la_key, ha_key, src_ua, src_la, src_ha in [
        (0, -1.0, "leftShoulder", "leftUpperArm", "leftLowerArm", "leftHand", "upper_arm.L", "lower_arm.L", "hand.L"),
        (1, 1.0, "rightShoulder", "rightUpperArm", "rightLowerArm", "rightHand", "upper_arm.R", "lower_arm.R", "hand.R"),
    ]:
        # Upper arm direction in chest frame to estimate natural clavicle elevation.
        rest_ua_dir = unit(rig.bind[hb[la_key]])
        ua_in_chest = apply_rot(tr(R_chest_world) @ norm_world_vrm[src_ua], rest_ua_dir)
        lift = np.clip((ua_in_chest[:, 1] + 0.35) * 0.28, 0.0, 0.38)
        R_sh_local = axis_angle(Z_AXIS, lift * sgn)
        if sh_key in hb:
            local[:, hb[sh_key]] = R_sh_local
            R_sh_world = R_chest_world @ R_sh_local
        else:
            R_sh_world = R_chest_world

        local[:, hb[ua_key]] = tr(R_sh_world) @ norm_world_vrm[src_ua]
        local[:, hb[la_key]] = tr(norm_world_vrm[src_ua]) @ norm_world_vrm[src_la]
        local[:, hb[ha_key]] = tr(norm_world_vrm[src_la]) @ norm_world_vrm[src_ha]

        # Soft natural finger curl.
        prefix = "left" if side == 0 else "right"
        for d_idx, dname in enumerate(["Index", "Middle", "Ring", "Little"]):
            for j_idx, (jsuf, base_r) in enumerate(
                [("Proximal", 0.14), ("Intermediate", 0.22), ("Distal", 0.12)]
            ):
                bkey = f"{prefix}{dname}{jsuf}"
                if bkey in hb:
                    local[:, hb[bkey]] = axis_angle(Z_AXIS, -sgn * base_r * (1.0 + d_idx * 0.22))
        # Subtle relaxed thumb curl inward toward palm.
        for jsuf, ang_y, ang_z in [("Proximal", -0.15, 0.12), ("Intermediate", 0.0, 0.16), ("Distal", 0.0, 0.12)]:
            bkey = f"{prefix}Thumb{jsuf}"
            if bkey in hb:
                local[:, hb[bkey]] = axis_angle(Y_AXIS, sgn * ang_y) @ axis_angle(Z_AXIS, -sgn * ang_z)

    # Legs & Feet.
    for ul_key, ll_key, ft_key, src_ul, src_ll, src_ft in [
        ("leftUpperLeg", "leftLowerLeg", "leftFoot", "upper_leg.L", "lower_leg.L", "foot.L"),
        ("rightUpperLeg", "rightLowerLeg", "rightFoot", "upper_leg.R", "lower_leg.R", "foot.R"),
    ]:
        local[:, hb[ul_key]] = tr(R_hips) @ norm_world_vrm[src_ul]
        local[:, hb[ll_key]] = tr(norm_world_vrm[src_ul]) @ norm_world_vrm[src_ll]
        local[:, hb[ft_key]] = tr(norm_world_vrm[src_ll]) @ norm_world_vrm[src_ft]

    # 3. Floor grounding & clearance using VRM shoe sole vertices (exact Y=0 contact, no floor penetration).
    world_rot, world_pos = rig.fk(local, hips_pos)

    sole_min_y = np.zeros((T, 2), dtype=np.float64)
    for side, fid in enumerate([rig.left_foot_id, rig.right_foot_id]):
        shoe = rig.shoe[side]  # (K, 3)
        # world y of all shoe vertices: pos[:, fid, 1] + (rot[:, fid, 1, :] @ shoe.T)
        shoe_y = world_pos[:, fid, 1:2] + world_rot[:, fid, 1, :] @ shoe.T
        sole_min_y[:, side] = shoe_y.min(axis=1)

    lowest_sole = sole_min_y.min(axis=1)
    # Estimate true jump / aerial lift from raw observed lowest foot height.
    obs_foot_l_y = np.interp(t_out, t_90, poses_90[:, bone_idx["foot.L"], 1, 3])
    obs_foot_r_y = np.interp(t_out, t_90, poses_90[:, bone_idx["foot.R"], 1, 3])
    obs_low_foot_y = np.minimum(obs_foot_l_y, obs_foot_r_y)
    obs_floor_foot = float(np.percentile(obs_low_foot_y, 5))
    aerial_lift = np.maximum(0.0, (obs_low_foot_y - obs_floor_foot - 0.045) * leg_scale)
    aerial_lift = gaussian_filter1d(aerial_lift, sigma=1.2, axis=0, mode="nearest")

    # Place lowest shoe sole cleanly at Y = aerial_lift (0.0005m during ground stance).
    target_sole_y = aerial_lift + 0.0005
    y_shift = target_sole_y - lowest_sole
    # Smooth y_shift gently so standing/walking vertical transitions are silky smooth,
    # then enforce hard floor constraint (min_y >= 0.0002m) everywhere including hands.
    y_shift_smooth = gaussian_filter1d(y_shift, sigma=1.2, axis=0, mode="nearest")
    hips_pos[:, 1] += y_shift_smooth

    # Re-run FK and enforce strict non-penetration for boots and hands (deep crouch frames!).
    world_rot, world_pos = rig.fk(local, hips_pos)
    min_all_y = np.full(T, 1e9, dtype=np.float64)
    for side, fid in enumerate([rig.left_foot_id, rig.right_foot_id]):
        shoe = rig.shoe[side]
        shoe_y = world_pos[:, fid, 1:2] + world_rot[:, fid, 1, :] @ shoe.T
        min_all_y = np.minimum(min_all_y, shoe_y.min(axis=1))
    # Also ensure hands/fingertips stay above floor during deep crouching.
    for hkey in ("leftHand", "rightHand"):
        min_all_y = np.minimum(min_all_y, world_pos[:, hb[hkey], 1] - 0.03)
    penetration = np.maximum(0.0, 0.0003 - min_all_y)
    hips_pos[:, 1] += penetration

    # Recompute FK before baking secondary motion.
    world_rot, world_pos = rig.fk(local, hips_pos)

    # 4. Bake VRM secondary animation chains (skirt, frills, scarf, hair) when present.
    apply_secondary_motion(rig, local, world_rot, world_pos, fps_out)

    # Final FK after secondary motion.
    world_rot, world_pos = rig.fk(local, hips_pos)

    # 5. Natural periodic blinking (3.8s cycle).
    seconds_rel = t_out - t_out[0]
    blink = np.exp(-0.5 * ((np.mod(seconds_rel, 3.8) - 2.4) / 0.051) ** 2)

    # 6. Bake and save standard glTF 2.0 .glb.
    rig.animate(clip_name, local, hips_pos, blink, fps_out)
    rig.save(output_glb, recording=recording, dataset=dataset)

    # 7. Compute motion quality metrics.
    sole_final = np.zeros((T, 2), dtype=np.float64)
    for side, fid in enumerate([rig.left_foot_id, rig.right_foot_id]):
        shoe = rig.shoe[side]
        shoe_y = world_pos[:, fid, 1:2] + world_rot[:, fid, 1, :] @ shoe.T
        sole_final[:, side] = shoe_y.min(axis=1)

    metrics = {
        "frames": int(T),
        "fps": float(fps_out),
        "duration_s": float(seconds_rel[-1]),
        "source_start_s": float(t_out[0]),
        "source_stop_s": float(t_out[-1]),
        "leg_scale": float(leg_scale),
        "tracking_med_err_p50_mm": float(np.median(med_err_90) * 1000.0),
        "tracking_med_err_p95_mm": float(np.percentile(med_err_90, 95) * 1000.0),
        "tracking_art_dist_p50_mm": float(np.median(art_dist_90) * 1000.0),
        "jitter_hips_mm": highpass_jitter_mm(world_pos[:, rig.hips_id], fps_out),
        "jitter_head_mm": highpass_jitter_mm(world_pos[:, rig.head_id], fps_out),
        "jitter_left_knee_mm": highpass_jitter_mm(world_pos[:, hb["leftLowerLeg"]], fps_out),
        "jitter_right_knee_mm": highpass_jitter_mm(world_pos[:, hb["rightLowerLeg"]], fps_out),
        "jitter_left_ankle_mm": highpass_jitter_mm(world_pos[:, rig.left_foot_id], fps_out),
        "jitter_right_ankle_mm": highpass_jitter_mm(world_pos[:, rig.right_foot_id], fps_out),
        "jitter_left_wrist_mm": highpass_jitter_mm(world_pos[:, hb["leftHand"]], fps_out),
        "jitter_right_wrist_mm": highpass_jitter_mm(world_pos[:, hb["rightHand"]], fps_out),
        "shoe_min_y_mm": float(sole_final.min() * 1000.0),
        "shoe_max_y_left_mm": float(sole_final[:, 0].max() * 1000.0),
        "shoe_max_y_right_mm": float(sole_final[:, 1].max() * 1000.0),
    }

    if output_npz is not None:
        output_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            output_npz,
            seconds=t_out,
            seconds_rel=seconds_rel,
            timestamp_ms=ts_ms_out,
            root=hips_pos,
            facing=R_face,
            origin_xz=origin_xz,
            leg_scale=np.array(leg_scale),
            fps=np.array(fps_out),
            bone_names=np.array(bones),
            # Save resampled raw scene-space 15-bone positions for optional camera overlay review.
            raw_bone_pos=np.stack(
                [
                    np.column_stack([np.interp(t_out, t_90, poses_90[:, bi, c, 3]) for c in range(3)])
                    for bi in range(len(bones))
                ],
                axis=1,
            ),
        )

    if output_quality is not None:
        output_quality.parent.mkdir(parents=True, exist_ok=True)
        output_quality.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> int:
    marionette_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description="Retarget IR marker tracking (IRTR) to a VRM 0.x GLB")
    ap.add_argument("--irtr", type=Path, required=True, help="Input IRTR tracked poses binary")
    ap.add_argument("--vrm", type=Path, required=True, help="Target VRM 0.x avatar file")
    ap.add_argument("--output-glb", type=Path, required=True, help="Output baked glTF 2.0 .glb")
    ap.add_argument(
        "--default-pose",
        type=Path,
        default=marionette_root / "data/DefaultPose.json",
        help="Reference T-pose JSON for the tracking model",
    )
    ap.add_argument("--output-npz", type=Path, default=None, help="Optional motion metadata .npz")
    ap.add_argument("--output-quality", type=Path, default=None, help="Optional quality metrics .json")
    ap.add_argument("--clip-name", type=str, default="IR_Mocap", help="glTF animation clip name")
    ap.add_argument("--recording", type=str, default="", help="Optional recording label in GLB metadata")
    ap.add_argument("--dataset", type=str, default="Marionette_IR", help="Dataset label in GLB metadata")
    ap.add_argument("--fps", type=float, default=FPS_OUT, help="Output animation framerate")
    ap.add_argument("--start-sec", type=float, default=None, help="Optional start offset in seconds")
    ap.add_argument("--stop-sec", type=float, default=None, help="Optional stop offset in seconds")
    ap.add_argument("--smooth-sigma", type=float, default=1.6, help="Gaussian smoothing sigma at source FPS")
    args = ap.parse_args()

    retarget_ir_to_vrm(
        args.irtr,
        args.default_pose,
        args.vrm,
        args.output_glb,
        args.output_npz,
        args.output_quality,
        clip_name=args.clip_name,
        recording=args.recording,
        dataset=args.dataset,
        fps_out=args.fps,
        start_sec=args.start_sec,
        stop_sec=args.stop_sec,
        smooth_sigma_90=args.smooth_sigma,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
