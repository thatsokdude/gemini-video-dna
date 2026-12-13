"""Camera Trajectory, Optical-Flow Motion Physics, Handheld Jitter FFT Spectrum & Deterministic Forensics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .shots import ShotSegment


def analyze_shot_motion(
    video_path: str | Path,
    shot: ShotSegment,
    *,
    sample_fps: float = 12.0,
    max_samples: int = 72,
) -> dict[str, Any]:
    """Compute dense optical flow camera trajectory, parallax, handheld shake FFT, speed ramps, and production signals."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for motion physics: {video_path}")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    span_frames = max(2, shot.end_frame - shot.start_frame)
    desired_samples = min(max_samples, max(3, int(round(shot.duration_s * sample_fps))))
    step = max(1, span_frames // desired_samples)

    dx_list: list[float] = []
    dy_list: list[float] = []
    zoom_list: list[float] = []
    roll_list: list[float] = []
    mag_list: list[float] = []
    parallax_list: list[float] = []
    dup_count = 0
    total_pairs = 0
    flat_ratios: list[float] = []

    prev_gray: np.ndarray | None = None
    try:
        for fi in range(shot.start_frame, shot.end_frame + 1, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if not ok:
                break
            small = cv2.resize(frame, (192, 108), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

            # Flat-color pixel ratio (high for vector/code/UI/2D graphics)
            lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
            flat_ratios.append(float((lap < 2.0).mean()))

            if prev_gray is not None:
                total_pairs += 1
                mad = float(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32)).mean())
                if mad < 0.35:
                    dup_count += 1

                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray,
                    gray,
                    None,
                    pyr_scale=0.5,
                    levels=3,
                    winsize=13,
                    iterations=3,
                    poly_n=5,
                    poly_sigma=1.1,
                    flags=0,
                )
                u = flow[..., 0]
                v = flow[..., 1]
                h, w = u.shape
                cy, cx = h / 2.0, w / 2.0
                yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
                rx = (xx - cx) / max(1.0, cx)
                ry = (yy - cy) / max(1.0, cy)
                r2 = rx * rx + ry * ry + 1e-4

                # Median background translation (camera pan/tilt)
                tx = float(np.median(u))
                ty = float(np.median(v))
                # Radial divergence (zoom / dolly in-out)
                u_c = u - tx
                v_c = v - ty
                div = float(np.median((u_c * rx + v_c * ry) / np.sqrt(r2)))
                # Curl (camera roll)
                curl = float(np.median((v_c * rx - u_c * ry) / np.sqrt(r2)))
                mag = float(np.hypot(u, v).mean())

                # Residual non-rigid motion / 3D parallax (after removing global affine)
                pred_u = tx + div * rx - curl * ry
                pred_v = ty + div * ry + curl * rx
                resid = float(np.hypot(u - pred_u, v - pred_v).mean())

                dx_list.append(tx)
                dy_list.append(ty)
                zoom_list.append(div)
                roll_list.append(curl)
                mag_list.append(mag)
                parallax_list.append(resid / (mag + 0.15))

            prev_gray = gray
    finally:
        cap.release()

    if not dx_list:
        return {
            "shot_index": shot.index,
            "primary_camera_move": "static",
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
            "flat_vector_ratio": round(float(np.mean(flat_ratios)) if flat_ratios else 0.0, 3),
            "motion_energy_curve": [],
        }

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

    # Handheld micro-jitter FFT spectrum on high-pass detrended camera displacement
    eff_fps = native_fps / max(1, step)
    detrend_x = dx - np.mean(dx)
    detrend_y = dy - np.mean(dy)
    jitter_signal = np.hypot(detrend_x, detrend_y)
    jitter_rms = float(np.sqrt(np.mean(detrend_x**2 + detrend_y**2)))

    jitter_hz = 0.0
    if len(jitter_signal) >= 6:
        spec = np.abs(np.fft.rfft(detrend_x - np.mean(detrend_x))) + np.abs(np.fft.rfft(detrend_y - np.mean(detrend_y)))
        freqs = np.fft.rfftfreq(len(jitter_signal), d=1.0 / max(1.0, eff_fps))
        if len(spec) > 1:
            spec[0] = 0.0
            peak_idx = int(np.argmax(spec))
            jitter_hz = float(freqs[peak_idx])

    # Classify camera move
    abs_pan = abs(net_pan)
    abs_tilt = abs(net_tilt)
    abs_zoom = abs(net_zoom)
    if mean_mag < 0.25 and abs_pan < 3.0 and abs_tilt < 3.0 and abs_zoom < 1.5:
        cam_move = "static_locked"
    elif abs_zoom > max(abs_pan, abs_tilt) * 0.7 and abs_zoom >= 2.2:
        cam_move = "dolly_or_zoom_in" if net_zoom > 0 else "dolly_or_zoom_out"
    elif abs_pan >= abs_tilt and abs_pan >= 5.0:
        cam_move = "pan_right" if net_pan < 0 else "pan_left"
    elif abs_tilt >= 5.0:
        cam_move = "tilt_down" if net_tilt < 0 else "tilt_up"
    elif abs(float(rl.sum())) > 3.0:
        cam_move = "dutch_roll"
    elif jitter_rms > 0.65:
        cam_move = "handheld_organic"
    else:
        cam_move = "subtle_drift_or_subject_motion"

    # Classify stabilization / rig feel
    if jitter_rms < 0.12 and mean_mag < 0.35:
        rig_feel = "locked_tripod"
    elif jitter_rms < 0.32:
        rig_feel = "gimbal_or_slider_smooth"
    elif jitter_rms < 1.10:
        rig_feel = "subtle_handheld_breathe"
    else:
        rig_feel = "energetic_handheld_vlog"

    # Speed ramp detection: large ratio between peak motion window and median motion
    speed_ramp = bool(len(mg) >= 6 and float(np.percentile(mg, 95)) > max(1.2, float(np.median(mg)) * 3.2))

    # Downsample motion energy curve to <= 16 values for compact Vault storage
    if len(mg) > 16:
        idx = np.linspace(0, len(mg) - 1, 16).astype(int)
        curve = [round(float(mg[i]), 3) for i in idx]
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
        "dup_frame_ratio": round(dup_count / max(1, total_pairs), 3),
        "flat_vector_ratio": round(float(np.mean(flat_ratios)) if flat_ratios else 0.0, 3),
        "motion_energy_curve": curve,
    }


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

    # Deterministic production-method prior (always fused with Gemini 4 visual verification)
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
