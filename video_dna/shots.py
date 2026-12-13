"""Multi-Cue Shot Boundary Detection (12 FPS Spatial-Grid + Histogram + Edge + Jump-Cut + Fade/Flash),
Keyframe Extraction, and Annotated Master Storyboard Generator."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .color_science import crop_to_active, detect_active_frame_crop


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


def _edge_map(gray_u8: np.ndarray) -> np.ndarray:
    return (cv2.Canny(gray_u8, 60, 150) > 0).astype(np.float32)


def _spatial_grid_diff(g1: np.ndarray, g2: np.ndarray, rows: int = 4, cols: int = 6) -> tuple[float, float]:
    """Compute top-quartile and mean 6x4 grid-cell pixel diff.

    Crucial for catching jump cuts and same-set tabletop/product cuts where the
    background stays identical so global HSV histograms barely shift.
    """
    diff = np.abs(g1 - g2)
    h, w = diff.shape
    ch = max(1, h // rows)
    cw = max(1, w // cols)
    trimmed = diff[: ch * rows, : cw * cols].reshape(rows, ch, cols, cw)
    cell_means = trimmed.mean(axis=(1, 3)).ravel()
    return float(np.percentile(cell_means, 80)), float(cell_means.mean())


def detect_shots(
    video_path: str | Path,
    *,
    sample_fps: float = 12.0,
    min_shot_s: float = 0.40,
    hist_threshold: float = 0.34,
    luma_threshold: float = 0.14,
) -> tuple[list[ShotSegment], dict[str, Any]]:
    """Detect shot boundaries and classify transitions using 4 complementary cues at 12 FPS.

    Uses sequential `cap.grab()` decoding, active-frame letterbox exclusion, spatial grid
    jump-cut detection, and active-luma fade-through-black / flash-white detection.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for shot detection: {video_path}")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_s = total_frames / native_fps if total_frames > 0 and native_fps > 0 else 0.0
    step = max(1, int(round(native_fps / max(1.0, sample_fps))))

    # First grab a lightweight sequence of resized frames to detect any letterbox/pillarbox bars
    sampled_small: list[tuple[int, float, np.ndarray]] = []
    fidx = 0
    try:
        while True:
            ok = cap.grab()
            if not ok:
                break
            if fidx % step == 0:
                ret, frame = cap.retrieve()
                if not ret:
                    break
                small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
                sampled_small.append((fidx, fidx / native_fps, small))
            fidx += 1
    finally:
        cap.release()

    if not sampled_small:
        raise RuntimeError(f"Video produced zero readable frames: {video_path}")
    if duration_s <= 0:
        duration_s = sampled_small[-1][1] + (step / native_fps)

    # Detect letterbox/pillarbox bars on evenly spaced frames so matte bars never bias cuts/fades
    probe_idx = np.linspace(0, len(sampled_small) - 1, min(14, len(sampled_small))).astype(int)
    active_crop = detect_active_frame_crop([sampled_small[i][2] for i in probe_idx])

    times: list[float] = []
    frame_ids: list[int] = []
    hist_diffs: list[float] = []
    luma_diffs: list[float] = []
    spatial_diffs: list[float] = []
    edge_diffs: list[float] = []
    mean_lumas: list[float] = []

    prev_hist: np.ndarray | None = None
    prev_gray: np.ndarray | None = None
    prev_edge: np.ndarray | None = None

    for fi, t_s, small in sampled_small:
        act = crop_to_active(small, active_crop)
        gray_u8 = cv2.cvtColor(act, cv2.COLOR_BGR2GRAY)
        gray = gray_u8.astype(np.float32) / 255.0
        h_vec = _hsv_hist(act)
        ed_map = _edge_map(gray_u8)

        times.append(t_s)
        frame_ids.append(fi)
        mean_lumas.append(float(gray.mean()))

        if prev_hist is not None and prev_gray is not None and prev_edge is not None:
            h_diff = float(cv2.compareHist(prev_hist, h_vec, cv2.HISTCMP_BHATTACHARYYA))
            sp_q80, l_diff = _spatial_grid_diff(gray, prev_gray)
            union = float(np.maximum(ed_map, prev_edge).sum()) + 1e-6
            inter = float(np.minimum(ed_map, prev_edge).sum())
            e_diff = 1.0 - (inter / union)
            hist_diffs.append(h_diff)
            luma_diffs.append(l_diff)
            spatial_diffs.append(sp_q80)
            edge_diffs.append(e_diff)
        else:
            hist_diffs.append(0.0)
            luma_diffs.append(0.0)
            spatial_diffs.append(0.0)
            edge_diffs.append(0.0)

        prev_hist = h_vec
        prev_gray = gray
        prev_edge = ed_map

    n = len(times)
    hd = np.array(hist_diffs, dtype=np.float32)
    ld = np.array(luma_diffs, dtype=np.float32)
    sp = np.array(spatial_diffs, dtype=np.float32)
    ed = np.array(edge_diffs, dtype=np.float32)
    lum = np.array(mean_lumas, dtype=np.float32)

    # Combined multi-cue discontinuity score
    combined = 0.42 * hd + 0.28 * (sp * 2.1) + 0.18 * (ld * 2.5) + 0.12 * ed
    dt_step = step / native_fps

    # Step A: First detect true Fade-Through-Black and Flash-White valleys/peaks on active luma
    cuts: list[tuple[int, str, float, float]] = []
    fade_black_indices: set[int] = set()
    for i in range(2, n - 1):
        # Local luminance minimum < 0.065 surrounded by lit frames (> 0.16) within +-0.6s
        win = max(2, int(round(0.65 / max(0.02, dt_step))))
        if lum[i] < 0.065 and lum[i] <= lum[i - 1] and lum[i] <= lum[i + 1]:
            pre_hi = float(lum[max(0, i - win) : i].max()) if i > 0 else 0.0
            post_hi = float(lum[i + 1 : min(n, i + win + 1)].max()) if i + 1 < n else 0.0
            if pre_hi > 0.16 and post_hi > 0.16:
                fade_black_indices.add(i)

    # Step B: Multi-cue adaptive local-maximum cut detection
    last_cut_t = -min_shot_s * 2.0
    for i in range(1, n):
        t = times[i]
        if t - last_cut_t < min_shot_s:
            continue

        # Direct fade-through-black boundary
        if i in fade_black_indices:
            cuts.append((i, "fade_black", round(dt_step * 4.0, 3), 0.94))
            last_cut_t = t
            continue

        # Direct flash-white transition
        if i >= 2 and i + 1 < n and lum[i] > 0.92 and lum[i - 2] < 0.78 and lum[min(n - 1, i + 2)] < 0.78:
            cuts.append((i, "flash", round(dt_step * 2.0, 3), 0.91))
            last_cut_t = t
            continue

        # Require local peak in a 3-sample neighborhood so one transition never double-fires
        if i + 1 < n and combined[i] < combined[i + 1] * 0.98:
            continue
        if combined[i] < combined[i - 1] * 0.98:
            continue

        # Check if a fade_black valley sits right next to this cut (avoid mislabeling fade as whip_pan!)
        near_fade = any(abs(i - fb) <= max(2, int(round(0.30 / max(0.02, dt_step)))) for fb in fade_black_indices)
        if near_fade:
            continue

        lo = max(0, i - 10)
        hi = min(n, i + 11)
        neighbors = [float(combined[j]) for j in range(lo, hi) if abs(j - i) > 2]
        baseline = float(np.median(neighbors)) if neighbors else 0.04
        sp_neighbors = [float(sp[j]) for j in range(lo, hi) if abs(j - i) > 2]
        sp_base = float(np.median(sp_neighbors)) if sp_neighbors else 0.02

        ratio = float(combined[i]) / max(baseline, 0.035)
        sp_ratio = float(sp[i]) / max(sp_base, 0.015)

        is_hard = (hd[i] >= hist_threshold or ld[i] >= luma_threshold) and ratio >= 2.0
        is_strong_spike = combined[i] >= 0.42 and ratio >= 1.85
        # Same-set / tabletop / talking-head jump-cut detector (spatial grid spikes sharply on a calm shot)
        is_jump_cut = sp[i] >= 0.185 and sp_ratio >= 5.0 and hd[i] >= 0.17 and ratio >= 2.5

        if is_hard or is_strong_spike or is_jump_cut:
            prev_hi = combined[i - 1] > max(baseline * 2.1, 0.20) if i > 1 else False
            next_hi = combined[i + 1] > max(baseline * 2.1, 0.20) if i + 1 < n else False
            sharp_spike = combined[i] >= 2.2 * max(combined[i - 1], combined[i + 1] if i + 1 < n else 0.0)
            if is_jump_cut and not is_hard and not is_strong_spike:
                tr_type = "jump_cut"
                tr_dur = 0.0
            elif prev_hi and next_hi and ld[i] < 0.18 and not sharp_spike:
                tr_type = "dissolve"
                tr_dur = round(dt_step * 4.0, 3)
            elif (prev_hi and next_hi) and ed[i] > 0.84 and ld[i] >= 0.12 and not sharp_spike:
                tr_type = "whip_pan"
                tr_dur = round(dt_step * 2.5, 3)
            else:
                tr_type = "hard_cut"
                tr_dur = 0.0
            conf = float(min(0.99, max(0.58, combined[i] * 1.4)))
            cuts.append((i, tr_type, tr_dur, round(conf, 3)))
            last_cut_t = t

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
    """Extract first, mid, last, and sharpest hero frames + 3-up contact sheet in ONE sequential pass."""
    out_dir = Path(keyframes_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Plan all target frame indices in ascending order so we decode sequentially (no random seeks!)
    targets: dict[int, list[tuple[int, str]]] = {}
    for s in shots:
        span = max(1, s.end_frame - s.start_frame)
        f_first = s.start_frame + min(3, max(0, span // 10))
        f_mid = s.start_frame + span // 2
        f_last = max(f_first, s.end_frame - min(3, max(0, span // 10)))
        for label, fi in (("first", f_first), ("mid", f_mid), ("last", f_last)):
            targets.setdefault(fi, []).append((s.index, label))

    max_target = max(targets.keys()) if targets else 0
    captured: dict[int, dict[str, np.ndarray]] = {}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for keyframe extraction: {video_path}")

    fidx = 0
    try:
        while fidx <= max_target:
            ok = cap.grab()
            if not ok:
                break
            if fidx in targets:
                ret, frame = cap.retrieve()
                if ret:
                    for s_idx, label in targets[fidx]:
                        captured.setdefault(s_idx, {})[label] = frame.copy()
            fidx += 1
    finally:
        cap.release()

    shot_frames: dict[int, list[np.ndarray]] = {}
    for s in shots:
        cmap = captured.get(s.index) or {}
        candidates = [(lbl, cmap[lbl]) for lbl in ("first", "mid", "last") if lbl in cmap]
        if not candidates:
            continue

        bgr_list = [img for _, img in candidates]
        shot_frames[s.index] = bgr_list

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

        hero_img = max(bgr_list, key=_sharpness_score)
        hero_path = out_dir / f"shot_{s.index:03d}_hero.jpg"
        s.hero_frame_path = _save(hero_img, hero_path)
        s.first_frame_path = saved_map.get("first", s.hero_frame_path)
        s.mid_frame_path = saved_map.get("mid", s.hero_frame_path)
        s.last_frame_path = saved_map.get("last", s.hero_frame_path)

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
