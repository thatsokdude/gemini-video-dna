"""Single-Pass Sequential Optical-Flow Camera Trajectory, Handheld Jitter FFT Spectrum & Forensics.

Eliminates per-frame H.264 random seeking (10x-15x faster on long videos) and excludes
letterbox/pillarbox matte bars before computing motion and flat-vector ratios.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .color_science import crop_to_active
from .shots import ShotSegment


def _compute_motion_from_grays(
    shot: ShotSegment,
    grays: list[np.ndarray],
    eff_fps: float,
) -> dict[str, Any]:
    if len(grays) < 2:
        return {
            "shot_index": shot.index,
            "primary_camera_move": "static_locked",
            "camera_rig_feel": "locked_tripod",
            "net_pan_px": 0.0,
            "net_tilt_px": 0.0,
            "net_zoom_index": 0.0,
            "mean_motion_mag": 0.0,
            "parallax_score": 0.0,
            "handheld_jitter_hz": 0.0,
            "handheld_jitter_rms": 0.0,
            "speed_ramp_detected": False,
            "dup_frame_ratio": 0.0,
            "flat_vector_ratio": 0.0,
            "motion_energy_curve": [],
        }

    dx_list: list[float] = []
    dy_list: list[float] = []
    zoom_list: list[float] = []
    roll_list: list[float] = []
    mag_list: list[float] = []
    parallax_list: list[float] = []
    flat_ratios: list[float] = []
    dup_count = 0

    h, w = grays[0].shape
    cy, cx = h / 2.0, w / 2.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rx = (xx - cx) / max(1.0, cx)
    ry = (yy - cy) / max(1.0, cy)
    r_inv = 1.0 / np.sqrt(rx * rx + ry * ry + 1e-4)

    for idx, gray in enumerate(grays):
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
        flat_ratios.append(float((lap < 2.0).mean()))
        if idx == 0:
            continue
        prev = grays[idx - 1]
        mad = float(np.abs(gray.astype(np.float32) - prev.astype(np.float32)).mean())
        if mad < 0.35:
            dup_count += 1

        flow = cv2.calcOpticalFlowFarneback(
            prev,
            gray,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=13,
            iterations=2,
            poly_n=5,
            poly_sigma=1.1,
            flags=0,
        )
        u = flow[..., 0]
        v = flow[..., 1]

        tx = float(np.median(u))
        ty = float(np.median(v))
        u_c = u - tx
        v_c = v - ty
        div = float(np.median((u_c * rx + v_c * ry) * r_inv))
        curl = float(np.median((v_c * rx - u_c * ry) * r_inv))
        mag = float(np.hypot(u, v).mean())

        pred_u = tx + div * rx - curl * ry
        pred_v = ty + div * ry + curl * rx
        resid = float(np.hypot(u - pred_u, v - pred_v).mean())

        dx_list.append(tx)
        dy_list.append(ty)
        zoom_list.append(div)
        roll_list.append(curl)
        mag_list.append(mag)
        parallax_list.append(resid / (mag + 0.15))

    dx = np.array(dx_list, dtype=np.float32)
    dy = np.array(dy_list, dtype=np.float32)
    zm = np.array(zoom_list, dtype=np.float32)
    rl = np.array(roll_list, dtype=np.float32)
    mg = np.array(mag_list, dtype=np.float32)

    net_pan = float(dx.sum())
    net_tilt = float(dy.sum())
    net_zoom = float(zm.sum())
    mean_mag = float(mg.mean())
    parallax = float(np.median(parallax_list))

    detrend_x = dx - np.mean(dx)
    detrend_y = dy - np.mean(dy)
    jitter_rms = float(np.sqrt(np.mean(detrend_x**2 + detrend_y**2)))

    jitter_hz = 0.0
    if len(dx) >= 6 and jitter_rms >= 0.12:
        spec = np.abs(np.fft.rfft(detrend_x)) + np.abs(np.fft.rfft(detrend_y))
        freqs = np.fft.rfftfreq(len(dx), d=1.0 / max(1.0, eff_fps))
        if len(spec) > 1:
            spec[0] = 0.0
            jitter_hz = float(freqs[int(np.argmax(spec))])

    abs_pan = abs(net_pan)
    abs_tilt = abs(net_tilt)
    abs_zoom = abs(net_zoom)
    if mean_mag < 0.22 and abs_pan < 3.0 and abs_tilt < 3.0 and abs_zoom < 1.5:
        cam_move = "static_locked"
    elif abs_zoom > max(abs_pan, abs_tilt) * 0.7 and abs_zoom >= 2.0:
        cam_move = "dolly_or_zoom_in" if net_zoom > 0 else "dolly_or_zoom_out"
    elif abs_pan >= abs_tilt and abs_pan >= 4.5:
        cam_move = "pan_right" if net_pan < 0 else "pan_left"
    elif abs_tilt >= 4.5:
        cam_move = "tilt_down" if net_tilt < 0 else "tilt_up"
    elif abs(float(rl.sum())) > 3.0:
        cam_move = "dutch_roll"
    elif jitter_rms > 0.55:
        cam_move = "handheld_organic"
    else:
        cam_move = "subtle_drift_or_subject_motion"

    if jitter_rms < 0.12 and mean_mag < 0.35:
        rig_feel = "locked_tripod"
    elif jitter_rms < 0.32:
        rig_feel = "gimbal_or_slider_smooth"
    elif jitter_rms < 1.10:
        rig_feel = "subtle_handheld_breathe"
    else:
        rig_feel = "energetic_handheld_vlog"

    speed_ramp = bool(len(mg) >= 6 and float(np.percentile(mg, 95)) > max(1.2, float(np.median(mg)) * 3.2))

    if len(mg) > 16:
        idx_arr = np.linspace(0, len(mg) - 1, 16).astype(int)
        curve = [round(float(mg[i]), 3) for i in idx_arr]
    else:
        curve = [round(float(x), 3) for x in mg]

    return {
        "shot_index": shot.index,
        "primary_camera_move": cam_move,
        "camera_rig_feel": rig_feel,
        "net_pan_px": round(net_pan, 2),
        "net_tilt_px": round(net_tilt, 2),
        "net_zoom_index": round(net_zoom, 2),
        "mean_motion_mag": round(mean_mag, 3),
        "parallax_score": round(parallax, 3),
        "handheld_jitter_hz": round(jitter_hz, 2),
        "handheld_jitter_rms": round(jitter_rms, 3),
        "speed_ramp_detected": speed_ramp,
        "dup_frame_ratio": round(dup_count / max(1, len(dx_list)), 3),
        "flat_vector_ratio": round(float(np.mean(flat_ratios)) if flat_ratios else 0.0, 3),
        "motion_energy_curve": curve,
    }


def analyze_all_shots_motion(
    video_path: str | Path,
    shots: list[ShotSegment],
    *,
    sample_fps: float = 12.0,
    max_samples_per_shot: int = 48,
    active_crop: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Decode the entire video in ONE sequential pass and compute optical-flow motion for every shot."""
    if not shots:
        return []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for motion physics: {video_path}")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    # Build per-shot sample schedules
    shot_steps: dict[int, int] = {}
    wanted_frames: dict[int, int] = {}  # frame_idx -> shot_index
    for s in shots:
        span = max(2, s.end_frame - s.start_frame)
        desired = min(max_samples_per_shot, max(3, int(round(s.duration_s * sample_fps))))
        step = max(1, span // desired)
        shot_steps[s.index] = step
        for fi in range(s.start_frame, s.end_frame + 1, step):
            wanted_frames[fi] = s.index

    max_f = max(wanted_frames.keys()) if wanted_frames else 0
    shot_grays: dict[int, list[np.ndarray]] = {s.index: [] for s in shots}

    fidx = 0
    try:
        while fidx <= max_f:
            ok = cap.grab()
            if not ok:
                break
            s_idx = wanted_frames.get(fidx)
            if s_idx is not None:
                ret, frame = cap.retrieve()
                if ret:
                    act = crop_to_active(frame, active_crop)
                    small = cv2.resize(act, (192, 108), interpolation=cv2.INTER_AREA)
                    shot_grays[s_idx].append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
            fidx += 1
    finally:
        cap.release()

    return [
        _compute_motion_from_grays(s, shot_grays[s.index], native_fps / max(1, shot_steps[s.index]))
        for s in shots
    ]


def analyze_shot_motion(
    video_path: str | Path,
    shot: ShotSegment,
    *,
    sample_fps: float = 12.0,
    max_samples: int = 48,
    active_crop: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Single-shot convenience wrapper (seeks once to shot.start_frame, then grabs sequentially)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for motion physics: {video_path}")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    span = max(2, shot.end_frame - shot.start_frame)
    desired = min(max_samples, max(3, int(round(shot.duration_s * sample_fps))))
    step = max(1, span // desired)

    grays: list[np.ndarray] = []
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, shot.start_frame))
        fi = shot.start_frame
        while fi <= shot.end_frame:
            ok = cap.grab()
            if not ok:
                break
            if (fi - shot.start_frame) % step == 0:
                ret, frame = cap.retrieve()
                if ret:
                    act = crop_to_active(frame, active_crop)
                    small = cv2.resize(act, (192, 108), interpolation=cv2.INTER_AREA)
                    grays.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
            fi += 1
    finally:
        cap.release()

    return _compute_motion_from_grays(shot, grays, native_fps / max(1, step))


def summarize_video_motion(shot_motions: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize global camera movement vocabulary, stabilization style, and production cues."""
    if not shot_motions:
        return {}
    move_counts: dict[str, int] = {}
    rig_counts: dict[str, int] = {}
    for m in shot_motions:
        mv = m.get("primary_camera_move", "static_locked")
        rg = m.get("camera_rig_feel", "locked_tripod")
        move_counts[mv] = move_counts.get(mv, 0) + 1
        rig_counts[rg] = rig_counts.get(rg, 0) + 1

    dominant_move = max(move_counts.items(), key=lambda kv: kv[1])[0]
    dominant_rig = max(rig_counts.items(), key=lambda kv: kv[1])[0]
    flat_med = float(np.median([m["flat_vector_ratio"] for m in shot_motions]))
    dup_med = float(np.median([m["dup_frame_ratio"] for m in shot_motions]))
    parallax_med = float(np.median([m["parallax_score"] for m in shot_motions]))

    if flat_med > 0.72:
        det_prior = "code_render_or_motion_graphics"
    elif dup_med > 0.45 and flat_med > 0.40:
        det_prior = "screen_capture_or_slides"
    elif parallax_med < 0.25 and dominant_move in ("dolly_or_zoom_in", "dolly_or_zoom_out"):
        det_prior = "still_image_ken_burns_or_2d"
    else:
        det_prior = "live_action_or_cinematic_ai_needs_gemini4_verify"

    return {
        "dominant_camera_move": dominant_move,
        "dominant_rig_feel": dominant_rig,
        "camera_move_distribution": move_counts,
        "rig_feel_distribution": rig_counts,
        "median_motion_energy": round(float(np.median([m["mean_motion_mag"] for m in shot_motions])), 3),
        "median_parallax_score": round(parallax_med, 3),
        "median_handheld_jitter_hz": round(float(np.median([m["handheld_jitter_hz"] for m in shot_motions])), 2),
        "median_handheld_jitter_rms": round(float(np.median([m["handheld_jitter_rms"] for m in shot_motions])), 3),
        "speed_ramp_shot_count": sum(1 for m in shot_motions if m.get("speed_ramp_detected")),
        "median_flat_vector_ratio": round(flat_med, 3),
        "median_dup_frame_ratio": round(dup_med, 3),
        "deterministic_production_prior": det_prior,
    }
