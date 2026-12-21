"""Render studio full-body video and multi-view IR camera comparison video for any baked VRM GLB."""

from __future__ import annotations

import argparse
import json
import sqlite3
import struct
from functools import lru_cache
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import PchipInterpolator

from .render_vrm import AvatarRenderer
from .vrm_rig import VrmRig

FPS_OUT = 30000.0 / 1001.0
INK = (28, 43, 65)
GREY = (84, 105, 130)
BLUE = (29, 96, 193)

# Skeleton edges among the 15 tracked IR bones for review overlay.
IR_BONE_EDGES = [
    ("Spine", "Chest"),
    ("Chest", "Neck"),
    ("Chest", "upper_arm.L"),
    ("upper_arm.L", "lower_arm.L"),
    ("lower_arm.L", "hand.L"),
    ("Chest", "upper_arm.R"),
    ("upper_arm.R", "lower_arm.R"),
    ("lower_arm.R", "hand.R"),
    ("Spine", "upper_leg.L"),
    ("upper_leg.L", "lower_leg.L"),
    ("lower_leg.L", "foot.L"),
    ("Spine", "upper_leg.R"),
    ("upper_leg.R", "lower_leg.R"),
    ("lower_leg.R", "foot.R"),
]


@lru_cache(None)
def _font(size: int, bold: bool):
    return ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size)


def _text(draw, pt, msg, size, color=INK, bold=False):
    draw.text(pt, msg, font=_font(size, bold), fill=color, anchor="lm")


def make_writer(
    filename: Path, size: tuple[int, int], *, fps: float = FPS_OUT, credit: str | None = None
):
    filename.parent.mkdir(parents=True, exist_ok=True)
    input_fps_arg = "30000/1001" if abs(fps - FPS_OUT) < 1e-3 else f"{fps:.6f}"
    output = imageio_ffmpeg.write_frames(
        str(filename),
        size,
        pix_fmt_in="bgr24",
        pix_fmt_out="yuv420p",
        fps=fps,
        codec="libx264",
        quality=None,
        macro_block_size=1,
        ffmpeg_log_level="error",
        input_params=["-r", input_fps_arg],
        output_params=[
            "-preset",
            "veryfast",
            "-crf",
            "16",
            "-threads",
            "8",
            "-movflags",
            "+faststart",
            *(["-metadata", f"copyright={credit}"] if credit else []),
        ],
    )
    output.send(None)
    return output


def studio_framing(root: np.ndarray, seconds_rel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Smooth actor-tracking orbit camera for full-body studio video rendering."""
    dur = max(1.0, float(seconds_rel[-1]))
    knot_fracs = np.array([0.0, 0.08, 0.18, 0.28, 0.40, 0.52, 0.64, 0.76, 0.88, 1.0])
    knot_deg = np.array([15.0, -28.0, 38.0, -52.0, 22.0, -35.0, 48.0, -24.0, 30.0, 12.0])
    azimuth = PchipInterpolator(knot_fracs * dur, knot_deg)(seconds_rel)
    theta = np.deg2rad(azimuth)

    center = root.copy()
    for i in range(1, len(center)):
        center[i] = center[i - 1] + 0.075 * (root[i] - center[i - 1])
    target_y = np.clip(0.855 + 0.55 * (center[:, 1] - 0.90), 0.52, 0.95)
    for i in range(1, len(target_y)):
        target_y[i] = target_y[i - 1] + 0.08 * (target_y[i] - target_y[i - 1])
    center[:, 1] = target_y

    eyes = center + np.column_stack(
        (
            4.7 * np.sin(theta),
            0.66 + 0.08 * np.cos(theta),
            -4.7 * np.cos(theta),
        )
    )
    return center, eyes


def render_studio_video(
    glb_path: Path,
    output_mp4: Path,
    *,
    npz_path: Path | None = None,
    width: int = 1920,
    height: int = 1080,
    preview_grid: Path | None = None,
) -> None:
    rig = VrmRig(glb_path)
    r, p, blink, fps = rig.read(0)
    if npz_path is not None:
        with np.load(npz_path) as z:
            root = z["root"]
            seconds_rel = z["seconds_rel"]
            if len(p) != len(root):
                raise ValueError(f"Frame count mismatch: GLB={len(p)} vs NPZ={len(root)}")
    else:
        root = p[:, rig.hips_id]
        seconds_rel = np.arange(len(r), dtype=np.float64) / fps

    center, eyes = studio_framing(root, seconds_rel)
    renderer = AvatarRenderer(rig, studio=True)
    credit = rig.avatar_credit() or None

    if preview_grid is not None:
        picks = np.linspace(0, len(r) - 1, 6, dtype=int)
        tiles = []
        for fi in picks:
            img = renderer.frame(r[fi], p[fi], blink[fi], center[fi], eyes[fi], 640, 360, span=2.04)
            cv2.putText(
                img,
                f"t={seconds_rel[fi]:6.2f}s  f={fi}",
                (16, 36),
                cv2.FONT_HERSHEY_DUPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            tiles.append(img)
        grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
        preview_grid.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(preview_grid), grid)
        print(f"Saved preview grid: {preview_grid}")

    video = make_writer(output_mp4, (width, height), fps=fps, credit=credit)
    try:
        for i in range(len(r)):
            frame_bgr = renderer.frame(
                r[i], p[i], blink[i], center[i], eyes[i], width, height, span=2.04
            )
            video.send(frame_bgr)
            if i % 500 == 0 or i + 1 == len(r):
                print(f"[studio] rendered {i + 1}/{len(r)} frames ({seconds_rel[i]:.1f}s)", flush=True)
    finally:
        video.close()
        renderer.ctx.release()
    print(f"Saved studio video: {output_mp4}")


def _load_ir_camera(calib_path: Path, cam_num: int):
    with open(calib_path) as f:
        params = json.load(f)
    cid = f"{cam_num:012d}"
    cam = params[cid]
    K = np.array(
        [
            [cam["intrin"]["fx"], 0.0, cam["intrin"]["cx"]],
            [0.0, cam["intrin"]["fy"], cam["intrin"]["cy"]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist = np.array(cam["intrin"]["coeffs"], dtype=np.float64)
    R_raw = np.array(cam["extrin"]["rotation"], dtype=np.float64).T
    t_raw = np.array(cam["extrin"]["translation"], dtype=np.float64)
    M_cam_raw = np.eye(4, dtype=np.float64)
    M_cam_raw[:3, :3] = R_raw
    M_cam_raw[:3, 3] = t_raw
    M_axis = np.array(params["scene"]["axis"], dtype=np.float64).T
    M_scene_to_cam = M_cam_raw @ np.linalg.inv(M_axis)
    col_scale = float(np.linalg.norm(M_scene_to_cam[:3, 0]))
    R = M_scene_to_cam[:3, :3] / col_scale
    t = M_scene_to_cam[:3, 3] / col_scale
    cam_center_scene = -R.T @ t
    return dict(K=K, dist=dist, R=R, t=t, center=cam_center_scene, rvec=cv2.Rodrigues(R)[0])


def _load_mk3d_timestamps_and_markers(mk3d_path: Path):
    ts_list = []
    markers_list = []
    with open(mk3d_path, "rb") as f:
        magic, ver, nf, nc, fps, t0 = struct.unpack("<4sIIIdd", f.read(32))
        assert magic == b"MK3D" and ver == 1
        for _ in range(nf):
            fno, ts_ms, nm = struct.unpack("<QdI", f.read(20))
            pts = np.frombuffer(f.read(nm * 12), dtype="<f4").reshape(-1, 3).copy()
            ts_list.append(ts_ms)
            markers_list.append(pts)
    return np.array(ts_list, dtype=np.float64), markers_list


def _project_scene(cam: dict, pts_scene: np.ndarray) -> np.ndarray:
    if len(pts_scene) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    proj, _ = cv2.projectPoints(
        pts_scene.astype(np.float64).reshape(-1, 1, 3), cam["rvec"], cam["t"], cam["K"], cam["dist"]
    )
    return proj.reshape(-1, 2)


def render_review_video(
    glb_path: Path,
    npz_path: Path,
    db_path: Path,
    calib_path: Path,
    mk3d_path: Path,
    output_mp4: Path,
    *,
    cam_top: int = 3,
    cam_bot: int = 15,
    max_frames: int | None = None,
) -> None:
    """Render 3-panel comparison video: two real IR cameras, 3D overlay, and retargeted avatar."""
    cv2.setNumThreads(1)
    rig = VrmRig(glb_path)
    r, p, blink, fps = rig.read(0)
    with np.load(npz_path, allow_pickle=False) as z:
        seconds = z["seconds"]
        seconds_rel = z["seconds_rel"]
        ts_ms = z["timestamp_ms"]
        root = z["root"]
        facing = z["facing"]
        bone_names = [str(x) for x in z["bone_names"]]
        raw_bone_pos = z["raw_bone_pos"]

    bone_idx = {b: i for i, b in enumerate(bone_names)}
    edges_idx = [(bone_idx[a], bone_idx[b]) for a, b in IR_BONE_EDGES]

    cam2 = _load_ir_camera(calib_path, cam_bot)
    mk_ts, mk_pts = _load_mk3d_timestamps_and_markers(mk3d_path)

    # Match avatar camera azimuth to real cam_bot direction in facing-aligned VRM space.
    S_XZ = np.diag([-1.0, 1.0, -1.0])
    cam_dir = (cam2["center"] @ S_XZ.T) @ facing.T
    cam_dir[1] = 0.0
    cam_dir = cam_dir / max(1e-6, float(np.linalg.norm(cam_dir)))
    eye_offset = 4.9 * cam_dir + np.array([0.0, 0.85, 0.0])

    centers = root.copy()
    for i in range(1, len(centers)):
        centers[i] = centers[i - 1] + 0.08 * (root[i] - centers[i - 1])
    centers[:, 1] = np.clip(0.84 + 0.45 * (centers[:, 1] - 0.90), 0.55, 0.92)

    avatar_title = rig.avatar_title()
    avatar_credit = rig.avatar_credit()

    bg = Image.new("RGB", (1440, 900), (245, 248, 251))
    draw = ImageDraw.Draw(bg)
    draw.rectangle((0, 0, 1440, 65), fill=INK)
    _text(draw, (24, 32), "MARIONETTE    /    IR  MOCAP  REVIEW", 22, "white", True)
    _text(draw, (24, 92), f"01    Source IR    /    Camera {cam_top:02d}", 20, INK, True)
    _text(
        draw,
        (24, 499),
        f"02    Projected 3D markers & skeleton    /    Camera {cam_bot:02d}",
        20,
        INK,
        True,
    )
    _text(
        draw,
        (687, 92),
        f"03    Retargeted {avatar_title}    /    Camera {cam_bot:02d} azimuth",
        20,
        BLUE,
        True,
    )
    if avatar_credit:
        _text(draw, (687, 857), avatar_credit, 15, GREY)
    bg_bgr = cv2.cvtColor(np.array(bg), cv2.COLOR_RGB2BGR)

    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cur = con.cursor()
    cam_indices = {}
    for cnum in (cam_top, cam_bot):
        tid = cur.execute("SELECT id FROM topics WHERE name=?", (f"image_{cnum}",)).fetchone()[0]
        rows = cur.execute(
            "SELECT timestamp, id FROM messages WHERE topic_id=? AND timestamp>=? AND timestamp<=? ORDER BY timestamp ASC",
            (tid, int(ts_ms[0] - 200), int(ts_ms[-1] + 200)),
        ).fetchall()
        cam_indices[cnum] = (
            np.array([row[0] for row in rows], dtype=np.float64),
            np.array([row[1] for row in rows], dtype=np.int64),
        )

    def fetch_ir_frame(cnum: int, target_ts: float) -> np.ndarray:
        t_arr, id_arr = cam_indices[cnum]
        if len(t_arr) == 0:
            return np.zeros((616, 820, 3), dtype=np.uint8)
        idx = int(np.searchsorted(t_arr, target_ts))
        idx = min(max(idx, 0), len(t_arr) - 1)
        if idx > 0 and abs(t_arr[idx - 1] - target_ts) < abs(t_arr[idx] - target_ts):
            idx -= 1
        blob = cur.execute("SELECT data FROM messages WHERE id=?", (int(id_arr[idx]),)).fetchone()[0]
        im = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            return np.zeros((616, 820, 3), dtype=np.uint8)
        return cv2.convertScaleAbs(im, alpha=1.35, beta=12)

    n_total = len(r) if max_frames is None else min(len(r), max_frames)
    renderer = AvatarRenderer(rig, studio=False)
    video = make_writer(output_mp4, (1440, 900), fps=fps, credit=avatar_credit or None)
    try:
        for i in range(n_total):
            panel = bg_bgr.copy()
            im_top = fetch_ir_frame(cam_top, ts_ms[i])
            im_bot = fetch_ir_frame(cam_bot, ts_ms[i])

            mk_i = int(np.argmin(np.abs(mk_ts - ts_ms[i])))
            pts2d_m = _project_scene(cam2, mk_pts[mk_i])
            for u, v in pts2d_m:
                if 0 <= u < im_bot.shape[1] and 0 <= v < im_bot.shape[0]:
                    cv2.circle(
                        im_bot, (int(round(u)), int(round(v))), 4, (80, 230, 255), -1, cv2.LINE_AA
                    )

            pts2d_b = _project_scene(cam2, raw_bone_pos[i])
            for a_i, b_i in edges_idx:
                pa = (int(round(pts2d_b[a_i, 0])), int(round(pts2d_b[a_i, 1])))
                pb = (int(round(pts2d_b[b_i, 0])), int(round(pts2d_b[b_i, 1])))
                cv2.line(im_bot, pa, pb, (25, 25, 25), 4, cv2.LINE_AA)
                cv2.line(im_bot, pa, pb, (80, 255, 140), 2, cv2.LINE_AA)
            for u, v in pts2d_b:
                cv2.circle(
                    im_bot, (int(round(u)), int(round(v))), 4, (255, 255, 255), -1, cv2.LINE_AA
                )

            for y_top, im in [(116, im_top), (522, im_bot)]:
                resized = cv2.resize(im, (480, 360), interpolation=cv2.INTER_AREA)
                panel[y_top : y_top + 360, 24:664] = (20, 24, 30)
                panel[y_top : y_top + 360, 104:584] = resized

            c_i = centers[i]
            panel[116:826, 687:1417] = renderer.frame(
                r[i], p[i], blink[i], c_i, c_i + eye_offset, 730, 710, span=2.18
            )
            cv2.putText(
                panel,
                f"DB   {seconds[i]:06.2f} s     /     {i:04d}",
                (1000, 41),
                cv2.FONT_HERSHEY_DUPLEX,
                0.74,
                (249, 250, 255),
                1,
                cv2.LINE_AA,
            )
            video.send(panel)
            if i % 500 == 0 or i + 1 == n_total:
                print(
                    f"[review] rendered {i + 1}/{n_total} frames ({seconds_rel[i]:.1f}s)", flush=True
                )
    finally:
        con.close()
        video.close()
        renderer.ctx.release()
    print(f"Saved review video: {output_mp4}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Render studio and IR review MP4 videos from a VRM GLB")
    ap.add_argument("mode", choices=["studio", "review", "all"])
    ap.add_argument("--glb", type=Path, required=True, help="Input baked glTF 2.0 .glb")
    ap.add_argument("--npz", type=Path, default=None, help="Motion metadata .npz (required for review)")
    ap.add_argument("--studio-mp4", type=Path, default=None, help="Output 1920x1080 studio MP4")
    ap.add_argument("--review-mp4", type=Path, default=None, help="Output 1440x900 review MP4")
    ap.add_argument("--db", type=Path, default=None, help="Source SQLite capture DB (for review)")
    ap.add_argument("--calib", type=Path, default=None, help="IR parameters JSON (for review)")
    ap.add_argument("--mk3d", type=Path, default=None, help="MK3D 3D markers binary (for review)")
    ap.add_argument("--cam-top", type=int, default=3, help="Top IR camera index for review")
    ap.add_argument("--cam-bot", type=int, default=15, help="Bottom overlay IR camera index for review")
    ap.add_argument("--preview-grid", type=Path, default=None, help="Optional 6-frame preview grid image")
    args = ap.parse_args()

    if args.mode in ("studio", "all"):
        if args.studio_mp4 is None:
            ap.error("--studio-mp4 is required for studio/all mode")
        render_studio_video(
            args.glb, args.studio_mp4, npz_path=args.npz, preview_grid=args.preview_grid
        )
    if args.mode in ("review", "all"):
        missing = [
            flag
            for flag, val in [
                ("--npz", args.npz),
                ("--db", args.db),
                ("--calib", args.calib),
                ("--mk3d", args.mk3d),
                ("--review-mp4", args.review_mp4),
            ]
            if val is None
        ]
        if missing:
            ap.error(f"review/all mode requires: {', '.join(missing)}")
        render_review_video(
            args.glb,
            args.npz,
            args.db,
            args.calib,
            args.mk3d,
            args.review_mp4,
            cam_top=args.cam_top,
            cam_bot=args.cam_bot,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
