"""Shot boundary detection, transition classification, keyframe extraction, and storyboard generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass
class ShotSegment:
    index: int
    start_s: float
    end_s: float
    duration_s: float
    start_frame: int
    end_frame: int
    transition_in: str = "cut"
    transition_duration_s: float = 0.0
    transition_confidence: float = 1.0
    motion_peak_s: float = 0.0
    first_frame_path: str = ""
    mid_frame_path: str = ""
    last_frame_path: str = ""
    hero_frame_path: str = ""
    contact_sheet_path: str = ""
    motion_strip_path: str = ""
    mean_luma: float = 0.0
    mean_motion: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _hsv_hist(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten()


def _edge_map(gray: np.ndarray) -> np.ndarray:
    return (cv2.Canny(gray, 60, 150) > 0).astype(np.float32)


def detect_shots(
    video_path: str | Path,
    *,
    sample_fps: float = 6.0,
    min_shot_s: float = 0.45,
    hist_threshold: float = 0.42,
    luma_threshold: float = 0.20,
) -> tuple[list[ShotSegment], dict[str, Any]]:
    """Detect shot boundaries and classify transitions using dual-channel HSV + luminance + edge metrics.

    Returns ``(shots, rhythm_metrics)`` where ``rhythm_metrics`` captures the full
    frame-difference curve and editing cadence distribution.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for shot detection: {video_path}")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_s = total_frames / native_fps if total_frames > 0 and native_fps > 0 else 0.0
    step = max(1, int(round(native_fps / max(1.0, sample_fps))))

    times: list[float] = []
    frame_ids: list[int] = []
    hist_diffs: list[float] = []
    luma_diffs: list[float] = []
    edge_diffs: list[float] = []
    mean_lumas: list[float] = []

    prev_hist: np.ndarray | None = None
    prev_gray: np.ndarray | None = None
    prev_edge: np.ndarray | None = None
    fidx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if fidx % step == 0:
                small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
                h = _hsv_hist(small)
                ed = _edge_map((gray * 255).astype(np.uint8))

                times.append(fidx / native_fps)
                frame_ids.append(fidx)
                mean_lumas.append(float(gray.mean()))

                if prev_hist is not None and prev_gray is not None and prev_edge is not None:
                    h_diff = float(cv2.compareHist(prev_hist, h, cv2.HISTCMP_BHATTACHARYYA))
                    l_diff = float(np.abs(gray - prev_gray).mean())
                    union = float(np.maximum(ed, prev_edge).sum()) + 1e-6
                    inter = float(np.minimum(ed, prev_edge).sum())
                    e_diff = 1.0 - (inter / union)
                    hist_diffs.append(h_diff)
                    luma_diffs.append(l_diff)
                    edge_diffs.append(e_diff)
                else:
                    hist_diffs.append(0.0)
                    luma_diffs.append(0.0)
                    edge_diffs.append(0.0)

                prev_hist = h
                prev_gray = gray
                prev_edge = ed
            fidx += 1
    finally:
        cap.release()

    if duration_s <= 0 and times:
        duration_s = times[-1] + (step / native_fps)
    if not times:
        raise RuntimeError(f"Video produced zero readable frames: {video_path}")

    n = len(times)
    hd = np.array(hist_diffs, dtype=np.float32)
    ld = np.array(luma_diffs, dtype=np.float32)
    ed = np.array(edge_diffs, dtype=np.float32)
    lum = np.array(mean_lumas, dtype=np.float32)

    # Combined score with adaptive local baseline
    combined = 0.55 * hd + 0.30 * (ld * 2.5) + 0.15 * ed
    cuts: list[tuple[int, str, float, float]] = []  # (sample_idx, transition_type, trans_dur, conf)

    last_cut_t = -min_shot_s * 2.0
    for i in range(1, n):
        t = times[i]
        if t - last_cut_t < min_shot_s:
            continue
        lo = max(0, i - 6)
        hi = min(n, i + 7)
        neighbors = [float(combined[j]) for j in range(lo, hi) if abs(j - i) > 1]
        baseline = float(np.median(neighbors)) if neighbors else 0.05
        ratio = float(combined[i]) / max(baseline, 0.04)

        is_hard = (hd[i] >= hist_threshold or ld[i] >= luma_threshold) and ratio >= 2.2
        is_strong_spike = combined[i] >= 0.48 and ratio >= 1.8

        # Detect fade through black/white
        is_fade_black = i >= 2 and lum[i - 1] < 0.06 and lum[i] > 0.14 and lum[max(0, i - 3)] > 0.14
        is_fade_white = i >= 2 and lum[i - 1] > 0.93 and lum[i] < 0.85 and lum[max(0, i - 3)] < 0.85

        if is_fade_black:
            cuts.append((i, "fade_black", round(step / native_fps * 2.0, 3), 0.92))
            last_cut_t = t
        elif is_fade_white:
            cuts.append((i, "flash", round(step / native_fps * 1.5, 3), 0.90))
            last_cut_t = t
        elif is_hard or is_strong_spike:
            # Distinguish hard cut vs dissolve/whip-pan by checking adjacent frame ramp
            prev_hi = combined[i - 1] > baseline * 1.9 if i > 1 else False
            next_hi = combined[i + 1] > baseline * 1.9 if i + 1 < n else False
            if prev_hi and next_hi and ld[i] < 0.22:
                tr_type = "dissolve"
                tr_dur = round(step / native_fps * 3.0, 3)
            elif prev_hi or next_hi:
                tr_type = "whip_pan" if ed[i] > 0.82 else "dissolve"
                tr_dur = round(step / native_fps * 2.0, 3)
            else:
                tr_type = "hard_cut"
                tr_dur = 0.0
            conf = float(min(0.99, max(0.55, combined[i] * 1.35)))
            cuts.append((i, tr_type, tr_dur, round(conf, 3)))
            last_cut_t = t

    # Build ShotSegments
    boundaries = [(0, "start", 0.0, 1.0)] + cuts
    shots: list[ShotSegment] = []
    for idx, (si, tr_type, tr_dur, conf) in enumerate(boundaries):
        start_s = times[si] if idx > 0 else 0.0
        start_f = frame_ids[si] if idx > 0 else 0
        if idx + 1 < len(boundaries):
            next_si = boundaries[idx + 1][0]
            end_s = times[next_si]
            end_f = frame_ids[next_si]
            seg_slice = slice(si, max(si + 1, next_si))
        else:
            end_s = duration_s
            end_f = max(start_f + 1, total_frames - 1)
            seg_slice = slice(si, n)

        seg_dur = max(0.05, end_s - start_s)
        seg_ld = ld[seg_slice]
        peak_offset = int(np.argmax(seg_ld)) if len(seg_ld) > 0 else 0
        peak_t = times[min(n - 1, si + peak_offset)]
        shots.append(
            ShotSegment(
                index=idx + 1,
                start_s=round(start_s, 3),
                end_s=round(end_s, 3),
                duration_s=round(seg_dur, 3),
                start_frame=start_f,
                end_frame=end_f,
                transition_in="cut" if tr_type == "start" else tr_type,
                transition_duration_s=tr_dur,
                transition_confidence=conf,
                motion_peak_s=round(peak_t, 3),
                mean_luma=round(float(lum[seg_slice].mean()) if len(lum[seg_slice]) else 0.0, 4),
                mean_motion=round(float(seg_ld.mean()) if len(seg_ld) else 0.0, 4),
            )
        )

    durations = [s.duration_s for s in shots]
    hook_shots = [s for s in shots if s.start_s < 5.0]
    body_shots = [s for s in shots if 5.0 <= s.start_s < max(5.0, duration_s - 5.0)]
    outro_shots = [s for s in shots if s.start_s >= max(5.0, duration_s - 5.0)]

    transition_counts: dict[str, int] = {}
    for s in shots[1:]:
        transition_counts[s.transition_in] = transition_counts.get(s.transition_in, 0) + 1

    rhythm_metrics = {
        "shot_count": len(shots),
        "duration_s": round(duration_s, 3),
        "cuts_per_minute": round((max(0, len(shots) - 1) / max(duration_s, 0.1)) * 60.0, 2),
        "avg_shot_length_s": round(float(np.mean(durations)), 3),
        "median_shot_length_s": round(float(np.median(durations)), 3),
        "p10_shot_length_s": round(float(np.percentile(durations, 10)), 3),
        "p90_shot_length_s": round(float(np.percentile(durations, 90)), 3),
        "min_shot_length_s": round(float(min(durations)), 3),
        "max_shot_length_s": round(float(max(durations)), 3),
        "hook_avg_shot_s": round(float(np.mean([s.duration_s for s in hook_shots])), 3) if hook_shots else 0.0,
        "body_avg_shot_s": round(float(np.mean([s.duration_s for s in body_shots])), 3) if body_shots else 0.0,
        "outro_avg_shot_s": round(float(np.mean([s.duration_s for s in outro_shots])), 3) if outro_shots else 0.0,
        "pattern_interrupt_interval_s": round(float(np.median(durations)), 2),
        "transition_taxonomy": transition_counts,
        "cut_timestamps_s": [s.start_s for s in shots[1:]],
        "pacing_profile": (
            "hyper_fast_shortform"
            if float(np.median(durations)) < 1.5
            else "punchy_editorial"
            if float(np.median(durations)) < 3.2
            else "measured_cinematic"
            if float(np.median(durations)) < 6.5
            else "long_take_contemplative"
        ),
    }
    return shots, rhythm_metrics


def _read_frame_at(cap: cv2.VideoCapture, frame_idx: int) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_idx))
    ok, frame = cap.read()
    return frame if ok else None


def _sharpness_score(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def extract_shot_keyframes(
    video_path: str | Path,
    shots: list[ShotSegment],
    keyframes_dir: str | Path,
    *,
    max_width: int = 1280,
) -> dict[int, list[np.ndarray]]:
    """Extract first, mid, last, and sharpest hero frames + 3-up contact sheet per shot.

    Returns ``{shot_index: [first_bgr, mid_bgr, last_bgr]}`` for downstream pixel analysis.
    """
    out_dir = Path(keyframes_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for keyframe extraction: {video_path}")

    shot_frames: dict[int, list[np.ndarray]] = {}
    try:
        for s in shots:
            span = max(1, s.end_frame - s.start_frame)
            f_first = s.start_frame + min(2, max(0, span // 10))
            f_mid = s.start_frame + span // 2
            f_last = max(f_first, s.end_frame - min(2, max(0, span // 10)))

            candidates: list[tuple[str, np.ndarray]] = []
            for label, fi in (("first", f_first), ("mid", f_mid), ("last", f_last)):
                img = _read_frame_at(cap, fi)
                if img is not None:
                    candidates.append((label, img))

            if not candidates:
                continue

            bgr_list = [img for _, img in candidates]
            shot_frames[s.index] = bgr_list

            # Resize helper preserving aspect ratio
            def _save(img: np.ndarray, dest: Path) -> str:
                h, w = img.shape[:2]
                if w > max_width:
                    nh = max(2, int(round(h * (max_width / w))))
                    img = cv2.resize(img, (max_width, nh), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(dest), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                return str(dest)

            saved_map: dict[str, str] = {}
            for label, img in candidates:
                p = out_dir / f"shot_{s.index:03d}_{label}.jpg"
                saved_map[label] = _save(img, p)

            # Pick sharpest candidate as hero frame for ULTRA_HIGH Gemini 4 inspection
            hero_img = max(bgr_list, key=_sharpness_score)
            hero_path = out_dir / f"shot_{s.index:03d}_hero.jpg"
            s.hero_frame_path = _save(hero_img, hero_path)
            s.first_frame_path = saved_map.get("first", s.hero_frame_path)
            s.mid_frame_path = saved_map.get("mid", s.hero_frame_path)
            s.last_frame_path = saved_map.get("last", s.hero_frame_path)

            # Build 3-panel contact sheet for the shot
            thumbs = []
            tw = 360
            for _, img in candidates:
                h, w = img.shape[:2]
                th = max(2, int(round(h * (tw / max(1, w)))))
                thumbs.append(cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA))
            sheet = np.hstack(thumbs)
            sheet_path = out_dir / f"shot_{s.index:03d}_sheet.jpg"
            cv2.imwrite(str(sheet_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
            s.contact_sheet_path = str(sheet_path)
    finally:
        cap.release()

    return shot_frames


def render_master_storyboard(
    shots: list[ShotSegment],
    out_path: str | Path,
    *,
    cols: int = 4,
    tile_width: int = 360,
) -> Path:
    """Render an annotated dark-mode master storyboard contact sheet across all shots."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    valid = [s for s in shots if s.hero_frame_path and Path(s.hero_frame_path).is_file()]
    if not valid:
        img = Image.new("RGB", (640, 180), (15, 17, 23))
        draw = ImageDraw.Draw(img)
        draw.text((24, 72), "No keyframes available", fill=(200, 205, 215))
        img.save(out, quality=90)
        return out

    sample = Image.open(valid[0].hero_frame_path)
    tile_h = max(120, int(round(sample.height * (tile_width / max(1, sample.width)))))
    pad = 14
    label_h = 34
    header_h = 54
    cols = max(1, min(cols, len(valid)))
    rows = (len(valid) + cols - 1) // cols

    canvas_w = pad + cols * (tile_width + pad)
    canvas_h = header_h + pad + rows * (tile_h + label_h + pad)
    canvas = Image.new("RGB", (canvas_w, canvas_h), (11, 14, 20))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    draw.text(
        (pad, 18),
        f"GEMINI-VIDEO-DNA MASTER STORYBOARD  |  {len(valid)} SHOTS",
        fill=(230, 236, 248),
        font=font,
    )

    for idx, s in enumerate(valid):
        r, c = divmod(idx, cols)
        x = pad + c * (tile_width + pad)
        y = header_h + pad + r * (tile_h + label_h + pad)
        im = Image.open(s.hero_frame_path).convert("RGB").resize((tile_width, tile_h), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y))
        draw.rectangle([x, y + tile_h, x + tile_width, y + tile_h + label_h], fill=(22, 27, 38))
        tag = f"#{s.index:02d}  {s.start_s:.1f}s-{s.end_s:.1f}s ({s.duration_s:.1f}s)  [{s.transition_in}]"
        draw.text((x + 8, y + tile_h + 10), tag[:52], fill=(185, 208, 255), font=font)

    canvas.save(out, quality=90)
    return out
