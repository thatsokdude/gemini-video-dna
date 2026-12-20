"""Pre-Skill 10-Second Frame-by-Frame Proof-of-Fidelity Verification Gate.

Before finalizing and installing a reverse-engineered video's dedicated Antigravity
SKILL.md, this gate verifies that a 10-second test video on a DIFFERENT topic truly
reproduces every editing, color, lighting, framing, motion, caption, and audio detail
of the reference Style Vault — checked frame-by-frame with a side-by-side visual strip
and optional Gemini 4 Carbon visual critic.
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .audio_dna import analyze_audio_dna
from .color_science import analyze_color_science, crop_to_active, detect_active_frame_crop
from .gemini4_client import Gemini4Client, MediaAttachment, is_configured
from .lighting import analyze_lighting_rig
from .models import get_tier_routing
from .motion_physics import analyze_all_shots_motion, summarize_video_motion
from .prompts import STYLE_CRITIC_PROMPT, SYSTEM_INSTRUCTION_FORENSICS
from .shots import detect_shots, extract_shot_keyframes
from .typography import detect_caption_and_overlay_dna
from .vault import install_vault_skill


def _exp_score(delta: float, scale: float) -> float:
    return round(float(100.0 * np.exp(-abs(delta) / max(1e-6, scale))), 1)


def _sample_even_frames(video_path: Path, count: int = 8) -> list[tuple[float, np.ndarray]]:
    """Sample ``count`` evenly spaced frames sequentially across the video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open proof video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        # Fallback sequential count
        frames: list[tuple[float, np.ndarray]] = []
        idx = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append((idx / fps, fr))
            idx += 1
        cap.release()
        if not frames:
            return []
        idxs = np.linspace(0, len(frames) - 1, min(count, len(frames))).astype(int)
        return [frames[i] for i in idxs]

    targets = set(np.linspace(max(1, int(fps * 0.2)), max(1, total - 2), min(count, max(1, total))).astype(int).tolist())
    max_t = max(targets)
    out: list[tuple[float, np.ndarray]] = []
    fi = 0
    try:
        while fi <= max_t:
            ok = cap.grab()
            if not ok:
                break
            if fi in targets:
                ret, fr = cap.retrieve()
                if ret:
                    out.append((round(fi / fps, 2), fr))
            fi += 1
    finally:
        cap.release()
    return out


def _render_side_by_side_sheet(
    ref_imgs: list[Path],
    proof_frames: list[tuple[float, np.ndarray]],
    frame_audits: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    """Render a side-by-side Reference vs 10s Proof frame-by-frame comparison strip."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = min(max(1, len(proof_frames)), 6)
    tw, th = 360, 202
    pad = 14
    header_h = 52
    info_w = 270
    canvas_w = pad + tw + pad + tw + pad + info_w + pad
    canvas_h = header_h + pad + rows * (th + pad)

    canvas = Image.new("RGB", (canvas_w, canvas_h), (10, 14, 22))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text(
        (pad, 18),
        "FRAME-BY-FRAME PROOF AUDIT  |  LEFT: REFERENCE VAULT   |   MIDDLE: 10s PROOF VIDEO   |   RIGHT: PER-FRAME DELTAS",
        fill=(232, 238, 248),
        font=font,
    )

    for i in range(rows):
        y = header_h + pad + i * (th + pad)
        # Left: reference hero frame (cycled if fewer ref heroes than proof frames)
        if ref_imgs:
            ref_im = Image.open(ref_imgs[i % len(ref_imgs)]).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
            canvas.paste(ref_im, (pad, y))
        # Middle: proof frame
        t_s, bgr = proof_frames[i]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        prf_im = Image.fromarray(rgb).resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(prf_im, (pad + tw + pad, y))

        # Right: per-frame audit box
        ix = pad + tw + pad + tw + pad
        fa = frame_audits[i] if i < len(frame_audits) else {}
        f_score = fa.get("frame_score", 0.0)
        ok_col = (52, 211, 153) if f_score >= 75 else ((251, 191, 36) if f_score >= 60 else (244, 63, 94))
        draw.rounded_rectangle([ix, y, ix + info_w, y + th], radius=8, fill=(18, 24, 36), outline=ok_col)
        draw.text((ix + 10, y + 12), f"FRAME #{i + 1} @ {t_s:.2f}s", fill=(226, 232, 240), font=font)
        draw.text((ix + 10, y + 34), f"SCORE: {f_score:.1f}/100  [{'OK' if f_score >= 75 else 'DRIFT'}]", fill=ok_col, font=font)
        draw.text((ix + 10, y + 60), f"Delta L*: {fa.get('delta_l', 0):+.1f}", fill=(180, 195, 220), font=font)
        draw.text((ix + 10, y + 80), f"Delta a*: {fa.get('delta_a', 0):+.1f}  b*: {fa.get('delta_b', 0):+.1f}", fill=(180, 195, 220), font=font)
        draw.text((ix + 10, y + 100), f"Delta Sat: {fa.get('delta_sat', 0):+.3f}", fill=(180, 195, 220), font=font)
        draw.text((ix + 10, y + 120), f"Delta Con: {fa.get('delta_contrast', 0):+.3f}", fill=(180, 195, 220), font=font)
        draw.text((ix + 10, y + 140), f"Delta Black: {fa.get('delta_black', 0):+.1f}", fill=(180, 195, 220), font=font)

    canvas.save(out_path, quality=90)
    return out_path


def build_automated_proof_video(
    vault_dir: str | Path,
    *,
    topic: str = "Coffee Roasting Craft",
    duration_s: float = 10.0,
    out_path: str | Path | None = None,
) -> Path:
    """Build a real 10-second different-topic proof video applying EVERY Style Vault artifact:
    exact shot cadence, directional lighting gradient, camera move/jitter, active letterbox bars,
    33x33x33 dna/grade.cube 3D LUT via prompts/ffmpeg_grade_chain.sh, captions, and LUFS beat audio.
    """
    vault = Path(vault_dir).expanduser().resolve()
    color = json.loads((vault / "dna" / "color_grade.json").read_text(encoding="utf-8"))
    lc = json.loads((vault / "dna" / "lighting_camera.json").read_text(encoding="utf-8"))
    rhythm = json.loads((vault / "dna" / "editing_rhythm.json").read_text(encoding="utf-8"))
    typo = json.loads((vault / "dna" / "typography_hud.json").read_text(encoding="utf-8"))
    audio = json.loads((vault / "dna" / "audio_dna.json").read_text(encoding="utf-8"))
    forensics = json.loads((vault / "dna" / "production_forensics.json").read_text(encoding="utf-8"))
    meta = forensics.get("media_metadata") or {}

    proof_dir = vault / "proof"
    proof_dir.mkdir(parents=True, exist_ok=True)
    final_mp4 = Path(out_path).expanduser().resolve() if out_path else (proof_dir / "proof_10s.mp4")

    # Compact working resolution preserving exact source aspect ratio
    src_w = int(meta.get("width") or 640)
    src_h = int(meta.get("height") or 360)
    scale = min(1.0, 480.0 / max(1, max(src_w, src_h)))
    w = max(160, int(round(src_w * scale)) & ~1)
    h = max(160, int(round(src_h * scale)) & ~1)
    fps = 24

    # Shot cadence matching the vault's median shot length
    med_shot = float(np.clip(rhythm.get("median_shot_length_s") or 2.0, 0.8, 5.0))
    n_shots = max(2, min(10, int(round(duration_s / med_shot))))
    shot_len = duration_s / n_shots

    # Lighting gradient matching vault key azimuth & contrast
    key_l = (lc.get("lighting") or {}).get("key_light") or {}
    fill_l = (lc.get("lighting") or {}).get("fill_light") or {}
    az = float(key_l.get("azimuth_deg", -30.0))
    stops = float(np.clip(fill_l.get("contrast_stops", 1.0), 0.2, 3.0))
    falloff = float(np.clip(1.0 - (1.0 / (2.0 ** stops)), 0.15, 0.72))

    motion = lc.get("motion") or {}
    dom_move = str(motion.get("dominant_camera_move") or "pan_right")
    jitter_hz = float(motion.get("median_handheld_jitter_hz") or 0.0)
    jitter_rms = float(motion.get("median_handheld_jitter_rms") or 0.0)

    # Letterbox bars if reference had letterbox/pillarbox bars
    af = color.get("active_frame") or {}
    bar_top = bar_bot = bar_left = bar_right = 0
    if af.get("has_bars") and af.get("container_size"):
        cw, ch = af["container_size"]
        if cw > 0 and ch > 0:
            bar_top = int(round(af.get("top_bar_px", 0) * (h / ch)))
            bar_bot = int(round(af.get("bottom_bar_px", 0) * (h / ch)))
            bar_left = int(round(af.get("left_bar_px", 0) * (w / cw)))
            bar_right = int(round(af.get("right_bar_px", 0) * (w / cw)))

    # Neutral textured scenes (distinct per shot) representing a brand-new topic BEFORE vault LUT grading!
    # Built on neutral mid-gray/natural colors so the vault's dna/grade.cube does the actual styling!
    rng = np.random.default_rng(7)
    world_w, world_h = w * 2, h * 2
    yy, xx = np.mgrid[0:world_h, 0:world_w].astype(np.float32)
    x_norm = xx / max(1.0, world_w)
    if az < -10:
        light_grad = np.clip(1.05 - x_norm * falloff, 0.25, 1.08)
    elif az > 10:
        light_grad = np.clip(1.05 - (1.0 - x_norm) * falloff, 0.25, 1.08)
    else:
        light_grad = np.full((world_h, world_w), 0.88, dtype=np.float32)

    texture = ((np.sin(xx / 16.0) * np.sin(yy / 16.0)) * 0.14 + 0.52).astype(np.float32)
    scene_palettes_bgr = [
        (132, 138, 146),
        (120, 142, 134),
        (146, 132, 122),
        (128, 128, 148),
        (140, 144, 124),
    ]

    with tempfile.TemporaryDirectory(prefix="gvdna-proof-") as tmp:
        raw_avi = Path(tmp) / "raw_ungraded.avi"
        raw_mp4 = Path(tmp) / "raw_ungraded.mp4"
        wr = cv2.VideoWriter(str(raw_avi), cv2.VideoWriter_fourcc(*"MJPG"), float(fps), (w, h))

        total_frames = int(round(duration_s * fps))
        cap_present = bool(typo.get("captions_present"))
        cap_style = typo.get("caption_style") or {}
        cap_hex = str(cap_style.get("primary_color_hex") or "#FFFFFF").lstrip("#")
        cap_bgr = (int(cap_hex[4:6], 16), int(cap_hex[2:4], 16), int(cap_hex[0:2], 16)) if len(cap_hex) == 6 else (255, 255, 255)
        cap_zone = str(cap_style.get("position_zone") or "lower_third")

        for fi in range(total_frames):
            t = fi / float(fps)
            s_idx = min(n_shots - 1, int(t / max(0.2, shot_len)))
            local_t = (t - s_idx * shot_len) / max(0.1, shot_len)

            base_bgr = scene_palettes_bgr[s_idx % len(scene_palettes_bgr)]
            # Camera crop coordinates matching vault motion DNA
            ox = w // 2
            oy = h // 2
            if "pan_right" in dom_move:
                ox = int(w * (0.20 + 0.55 * local_t))
            elif "pan_left" in dom_move:
                ox = int(w * (0.75 - 0.55 * local_t))
            elif "tilt" in dom_move:
                oy = int(h * (0.25 + 0.45 * local_t))

            if jitter_rms > 0.25 and jitter_hz > 0.3:
                amp = min(8.0, jitter_rms * 3.5)
                ox += int(amp * math.sin(2.0 * math.pi * jitter_hz * t))
                oy += int(amp * 0.7 * math.cos(2.0 * math.pi * jitter_hz * t))

            ox = max(0, min(world_w - w, ox))
            oy = max(0, min(world_h - h, oy))

            l_patch = light_grad[oy : oy + h, ox : ox + w]
            t_patch = texture[oy : oy + h, ox : ox + w]
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            for ch in range(3):
                frame[..., ch] = np.clip(base_bgr[ch] * l_patch * (0.65 + 0.7 * t_patch), 14, 245).astype(np.uint8)

            # Distinct geometric subject per new-topic shot
            cx = int(w * (0.35 + 0.3 * ((s_idx % 2) * local_t + (1 - s_idx % 2) * (1 - local_t))))
            cy = int(h * 0.48)
            cv2.circle(frame, (cx, cy), max(16, min(w, h) // 7), (185, 190, 195), -1)
            cv2.rectangle(frame, (cx - 18, cy - 18), (cx + 18, cy + 18), (45, 50, 58), 2)

            if "zoom_in" in dom_move:
                z = 1.0 + 0.22 * local_t
                zw, zh = max(32, int(w / z)), max(32, int(h / z))
                zx, zy = (w - zw) // 2, (h - zh) // 2
                frame = cv2.resize(frame[zy : zy + zh, zx : zx + zw], (w, h), interpolation=cv2.INTER_LINEAR)

            # Burn styled topic captions in the matching safe zone if reference had captions
            if cap_present:
                label = f"{topic[:18].upper()} #{s_idx + 1}"
                if cap_zone == "upper_safe":
                    ty = bar_top + max(24, int(h * 0.14))
                elif cap_zone == "center_punch":
                    ty = int(h * 0.54)
                else:
                    ty = h - bar_bot - max(12, int(h * 0.08))
                fscale = max(0.5, min(1.0, w / 480.0 * 0.72))
                tx = max(14, int(w * 0.14))
                cv2.putText(frame, label, (tx, ty), cv2.FONT_HERSHEY_DUPLEX, fscale, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(frame, label, (tx, ty), cv2.FONT_HERSHEY_DUPLEX, fscale, cap_bgr, 2, cv2.LINE_AA)

            # Preserve exact letterbox/pillarbox bars if reference had them
            if bar_top > 0:
                frame[:bar_top, :] = 0
            if bar_bot > 0:
                frame[h - bar_bot :, :] = 0
            if bar_left > 0:
                frame[:, :bar_left] = 0
            if bar_right > 0:
                frame[:, w - bar_right :] = 0

            wr.write(frame)
        wr.release()

        # Mux rhythmic audio matching the vault's BPM (if source had audio)
        if audio.get("has_audio", True):
            bpm = float(np.clip(audio.get("bpm_estimate") or 110.0, 65.0, 170.0))
            beat_period = 60.0 / bpm
            subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(raw_avi),
                    "-f", "lavfi", "-i",
                    f"aevalsrc='0.35*sin(2*PI*180*t)*exp(-8*mod(t,{beat_period:.4f}))':d={duration_s:.3f}:s=48000",
                    "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000", "-shortest",
                    str(raw_mp4),
                ],
                check=True,
            )
        else:
            subprocess.run(
                ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(raw_avi), "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-an", str(raw_mp4)],
                check=True,
            )

        # Apply the Style Vault's ACTUAL prompts/ffmpeg_grade_chain.sh (33x33x33 .cube LUT + grain + vignette + LUFS)!
        grade_sh = vault / "prompts" / "ffmpeg_grade_chain.sh"
        subprocess.run(["bash", str(grade_sh), str(raw_mp4), str(final_mp4)], check=True, capture_output=True)

    return final_mp4


def run_frame_by_frame_proof_audit(
    vault_dir: str | Path,
    proof_video: str | Path,
    *,
    topic: str = "New-Topic Proof Test",
    min_score: float = 75.0,
    use_vlm: bool = False,
    tier: str = "balanced",
    provider: str = "auto",
    model_override: str | None = None,
    base_url: str | None = None,
    install_skill_on_pass: bool = False,
    global_skill: bool = False,
    agent: str = "antigravity",
    skill_target_root: Path | None = None,
) -> dict[str, Any]:
    """Run a strict frame-by-frame & 7-dimension Style Fidelity Proof Gate on a ~10s test video.

    Writes ``proof/proof_comparison_sheet.jpg`` and ``proof/proof_audit.json``.
    Only unlocks & installs the dedicated Style Vault SKILL.md when the Proof Gate PASSES.
    """
    vault = Path(vault_dir).expanduser().resolve()
    pvid = Path(proof_video).expanduser().resolve()
    if not (vault / "manifest.json").is_file():
        raise FileNotFoundError(f"Not a valid Style Vault (missing manifest.json): {vault}")
    if not pvid.is_file():
        raise FileNotFoundError(f"Proof video not found: {pvid}")

    ref_color = json.loads((vault / "dna" / "color_grade.json").read_text(encoding="utf-8"))
    ref_lc = json.loads((vault / "dna" / "lighting_camera.json").read_text(encoding="utf-8"))
    ref_rhythm = json.loads((vault / "dna" / "editing_rhythm.json").read_text(encoding="utf-8"))
    ref_typo = json.loads((vault / "dna" / "typography_hud.json").read_text(encoding="utf-8"))
    ref_audio = json.loads((vault / "dna" / "audio_dna.json").read_text(encoding="utf-8"))
    ref_heroes = sorted((vault / "refs" / "keyframes").glob("shot_*_hero.jpg"))

    proof_dir = vault / "proof"
    proof_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sample frames across the entire proof video for frame-by-frame color/tone/optics audit
    sampled = _sample_even_frames(pvid, count=8)
    if not sampled:
        raise RuntimeError(f"Proof video yielded zero readable frames: {pvid}")

    raw_frames = [fr for _, fr in sampled]
    cand_crop = detect_active_frame_crop(raw_frames)
    ref_lab = ref_color.get("mean_lab") or {"L": 50.0, "a": 0.0, "b": 0.0}
    ref_std = ref_color.get("std_lab") or {"L": 18.0, "a": 12.0, "b": 12.0}
    ref_sat = float(ref_color.get("saturation_mean", 0.30))
    ref_con = float(ref_color.get("contrast_std", 0.22))
    ref_blk = float(ref_color.get("black_point_l", 5.0))

    scale_l = max(28.0, float(ref_std.get("L", 18.0)) * 1.45)
    scale_a = max(16.0, float(ref_std.get("a", 12.0)) * 1.35)
    scale_b = max(18.0, float(ref_std.get("b", 12.0)) * 1.35)

    frame_audits: list[dict[str, Any]] = []
    outlier_frames: list[dict[str, Any]] = []
    for idx, (t_s, fr) in enumerate(sampled, start=1):
        fc = analyze_color_science([fr], active_crop=cand_crop)
        fl = fc["mean_lab"]
        dl = round(fl["L"] - float(ref_lab["L"]), 2)
        da = round(fl["a"] - float(ref_lab["a"]), 2)
        db = round(fl["b"] - float(ref_lab["b"]), 2)
        dsat = round(fc["saturation_mean"] - ref_sat, 3)
        dcon = round(fc["contrast_std"] - ref_con, 3)
        dblk = round(fc["black_point_l"] - ref_blk, 2)

        f_score = round(
            0.22 * _exp_score(dl, scale_l)
            + 0.22 * _exp_score(da, scale_a)
            + 0.22 * _exp_score(db, scale_b)
            + 0.14 * _exp_score(dsat, max(0.24, ref_sat * 0.45))
            + 0.10 * _exp_score(dcon, 0.16)
            + 0.10 * _exp_score(dblk, 22.0),
            1,
        )
        entry = {
            "frame_index": idx,
            "timestamp_s": t_s,
            "frame_score": f_score,
            "delta_l": dl,
            "delta_a": da,
            "delta_b": db,
            "delta_sat": dsat,
            "delta_contrast": dcon,
            "delta_black": dblk,
        }
        frame_audits.append(entry)
        if f_score < 58.0:
            outlier_frames.append(entry)

    frame_by_frame_color_score = round(float(np.mean([f["frame_score"] for f in frame_audits])), 1)

    # 2. Full video-level checks (shots/pacing, lighting, motion, active framing, captions, audio)
    with tempfile.TemporaryDirectory(prefix="gvdna-proof-audit-") as tmp:
        tmp_p = Path(tmp)
        c_shots, c_rhythm = detect_shots(pvid)
        c_kf_map = extract_shot_keyframes(pvid, c_shots, tmp_p / "kf")
        c_all = [img for fl in c_kf_map.values() for img in fl] or raw_frames
        c_light = analyze_lighting_rig(c_all, active_crop=cand_crop)
        c_motions = analyze_all_shots_motion(pvid, c_shots, active_crop=cand_crop)
        c_motion = summarize_video_motion(c_motions)
        c_typo = detect_caption_and_overlay_dna(c_all, active_crop=cand_crop)
        c_audio = analyze_audio_dna(pvid, c_rhythm.get("cut_timestamps_s") or [], tmp_p / "aud")

    # Lighting match
    rl, cl = ref_lc.get("lighting") or {}, c_light
    rk, ck = rl.get("key_light") or {}, cl.get("key_light") or {}
    rf, cf = rl.get("fill_light") or {}, cl.get("fill_light") or {}
    lighting_score = round(
        float(
            np.mean(
                [
                    _exp_score(rf.get("contrast_stops", 1.0) - cf.get("contrast_stops", 1.0), 1.6),
                    _exp_score(rk.get("kelvin_est", 5500) - ck.get("kelvin_est", 5500), 1600.0),
                    _exp_score((rl.get("optics_depth") or {}).get("bg_blur_ratio", 0.8) - (cl.get("optics_depth") or {}).get("bg_blur_ratio", 0.8), 0.55),
                ]
            )
        ),
        1,
    )

    # Active framing / letterbox match
    ref_af = ref_color.get("active_frame") or {}
    if bool(ref_af.get("has_bars")) == bool(cand_crop.get("has_bars")):
        framing_score = 100.0 if ref_af.get("active_aspect_ratio") == cand_crop.get("active_aspect_ratio") else 85.0
    else:
        framing_score = 45.0

    # Editing rhythm match
    rhythm_score = round(
        float(
            np.mean(
                [
                    _exp_score(ref_rhythm.get("median_shot_length_s", 2.0) - c_rhythm.get("median_shot_length_s", 2.0), 2.5),
                    _exp_score(ref_rhythm.get("cuts_per_minute", 20.0) - c_rhythm.get("cuts_per_minute", 20.0), 25.0),
                ]
            )
        ),
        1,
    )

    # Camera motion match
    rm = ref_lc.get("motion") or {}
    motion_score = round(
        float(
            np.mean(
                [
                    _exp_score(rm.get("median_motion_energy", 0.5) - c_motion.get("median_motion_energy", 0.5), 2.2),
                    _exp_score(rm.get("median_handheld_jitter_rms", 0.2) - c_motion.get("median_handheld_jitter_rms", 0.2), 1.1),
                ]
            )
        ),
        1,
    )

    # Caption / typography match
    ref_has_cap = bool(ref_typo.get("captions_present"))
    cand_has_cap = bool(c_typo.get("captions_present"))
    if ref_has_cap == cand_has_cap:
        if ref_has_cap and (ref_typo.get("caption_style") or {}).get("position_zone") != (c_typo.get("caption_style") or {}).get("position_zone"):
            caption_score = 72.0
        else:
            caption_score = 100.0
    else:
        caption_score = 50.0

    # Audio match
    if ref_audio.get("has_audio") and c_audio.get("has_audio"):
        audio_score = round(
            float(
                np.mean(
                    [
                        _exp_score(
                            (ref_audio.get("loudness") or {}).get("integrated_lufs", -14.0)
                            - (c_audio.get("loudness") or {}).get("integrated_lufs", -14.0),
                            6.0,
                        ),
                        _exp_score(ref_audio.get("bpm_estimate", 110.0) - c_audio.get("bpm_estimate", 110.0), 38.0),
                    ]
                )
            ),
            1,
        )
    elif not ref_audio.get("has_audio") and not c_audio.get("has_audio"):
        audio_score = 100.0
    else:
        audio_score = 40.0

    quant_overall = round(
        0.26 * frame_by_frame_color_score
        + 0.16 * lighting_score
        + 0.12 * framing_score
        + 0.16 * rhythm_score
        + 0.10 * motion_score
        + 0.10 * caption_score
        + 0.10 * audio_score,
        1,
    )

    # Render side-by-side frame-by-frame visual strip
    sheet_path = _render_side_by_side_sheet(ref_heroes, sampled, frame_audits, proof_dir / "proof_comparison_sheet.jpg")

    # Actionable discrepancies
    discrepancies: list[str] = []
    if framing_score < 70:
        discrepancies.append(
            f"Framing/letterbox mismatch: reference has_bars={ref_af.get('has_bars')} ({ref_af.get('active_aspect_ratio')}) vs proof has_bars={cand_crop.get('has_bars')} ({cand_crop.get('active_aspect_ratio')})."
        )
    if caption_score < 70:
        discrepancies.append(
            f"Caption mismatch: reference captions_present={ref_has_cap} vs proof captions_present={cand_has_cap}."
        )
    if frame_by_frame_color_score < 70:
        discrepancies.append(
            f"Color grade drift (frame-by-frame avg {frame_by_frame_color_score}/100): verify prompts/ffmpeg_grade_chain.sh (dna/grade.cube) was applied."
        )
    if rhythm_score < 65:
        discrepancies.append(
            f"Editing pace drift: reference median shot {ref_rhythm.get('median_shot_length_s')}s vs proof {c_rhythm.get('median_shot_length_s')}s."
        )
    if outlier_frames:
        ts_str = ", ".join(f"#{o['frame_index']}@{o['timestamp_s']}s({o['frame_score']})" for o in outlier_frames[:4])
        discrepancies.append(f"{len(outlier_frames)} frame(s) drifted below 60/100: {ts_str}.")

    # Optional Multimodal Visual Style Critic on the side-by-side comparison sheet
    vlm_critic: dict[str, Any] | None = None
    final_score = quant_overall
    if use_vlm:
        from .providers import create_multimodal_client, resolve_provider

        req = (provider or "auto").strip().lower()
        active_prov: str | None = None
        critic_client: Any = None
        if req == "gemini" or (req == "auto" and is_configured()):
            if is_configured():
                active_prov, critic_client = "gemini", Gemini4Client()
        else:
            res_p = resolve_provider(req)
            if res_p:
                active_prov, critic_client = create_multimodal_client(res_p, base_url=base_url)

        if critic_client is not None and active_prov is not None:
            routing = get_tier_routing(tier, provider=active_prov, model_override=model_override)
            vlm_critic = critic_client.generate_json(
                model=routing.critic_model,
                prompt=STYLE_CRITIC_PROMPT.format(
                    compare_json=json.dumps(
                        {
                            "proof_topic": topic,
                            "quant_overall": quant_overall,
                            "frame_by_frame_color": frame_by_frame_color_score,
                            "lighting": lighting_score,
                            "framing": framing_score,
                            "rhythm": rhythm_score,
                            "motion": motion_score,
                            "captions": caption_score,
                            "audio": audio_score,
                            "discrepancies": discrepancies,
                        },
                        indent=2,
                    )
                ),
                media=[MediaAttachment(path=sheet_path, mime_type="image/jpeg", resolution="HIGH")],
                system_instruction=SYSTEM_INSTRUCTION_FORENSICS,
                thinking_level=routing.critic_thinking,
            )
            if isinstance(vlm_critic.get("visual_style_match_score"), (int, float)):
                final_score = round(0.60 * quant_overall + 0.40 * float(vlm_critic["visual_style_match_score"]), 1)

    passed = final_score >= min_score and len(outlier_frames) <= max(1, len(sampled) // 3)
    installed_skill_path = ""
    if passed and install_skill_on_pass:
        installed_skill_path = str(
            install_vault_skill(vault, target_root=skill_target_root, global_install=global_skill, agent=agent)
        )

    # Stamp proof verification status into manifest.json (without touching file checksums)
    mf_path = vault / "manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    mf["proof_verified"] = bool(passed)
    mf["proof_score"] = final_score
    mf["proof_topic"] = topic
    mf_path.write_text(json.dumps(mf, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    audit = {
        "passed": passed,
        "overall_proof_score": final_score,
        "min_required_score": min_score,
        "proof_topic": topic,
        "proof_video": str(pvid),
        "comparison_sheet": str(sheet_path),
        "frames_audited": len(frame_audits),
        "outlier_frame_count": len(outlier_frames),
        "dimension_scores": {
            "frame_by_frame_color": frame_by_frame_color_score,
            "lighting_rig": lighting_score,
            "framing_and_letterbox": framing_score,
            "editing_rhythm": rhythm_score,
            "camera_and_motion": motion_score,
            "captions_and_typography": caption_score,
            "audio_dna": audio_score,
        },
        "frame_audits": frame_audits,
        "discrepancies": discrepancies,
        "gemini4_visual_critic": vlm_critic,
        "skill_installed": bool(installed_skill_path),
        "installed_skill_path": installed_skill_path,
    }
    (proof_dir / "proof_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return audit
