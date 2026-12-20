"""Pixel-level Color Science, Active-Frame Letterbox Detection, Immerkaer Grain,
Symmetric Vignette, Vectorized Perceptual LAB 3D .cube LUT Export & FFmpeg Grade Chain."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import PchipInterpolator


def _rgb_to_hex(rgb: tuple[int, int, int] | list[int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(
        max(0, min(255, int(rgb[0]))),
        max(0, min(255, int(rgb[1]))),
        max(0, min(255, int(rgb[2]))),
    )


def _aspect_label(w: int, h: int) -> str:
    if w <= 0 or h <= 0:
        return "unknown"
    r = w / h
    presets = [
        (2.39, "2.39:1"),
        (21 / 9, "21:9"),
        (1.85, "1.85:1"),
        (16 / 9, "16:9"),
        (4 / 3, "4:3"),
        (1.0, "1:1"),
        (4 / 5, "4:5"),
        (3 / 4, "3:4"),
        (9 / 16, "9:16"),
    ]
    best = min(presets, key=lambda p: abs(r - p[0]))
    if abs(r - best[0]) < 0.08:
        return best[1]
    g = math.gcd(w, h)
    return f"{w // g}:{h // g}"


def detect_active_frame_crop(frames: list[np.ndarray], *, dark_thresh: float = 14.0) -> dict[str, Any]:
    """Detect persistent letterbox (top/bottom) or pillarbox (left/right) matte bars across frames.

    Prevents black cinema bars from corrupting black-point, contrast, vignette, and LUT extraction.
    """
    if not frames:
        return {"has_bars": False, "bar_type": "none", "bbox": [0, 0, 0, 0], "active_aspect_ratio": "unknown"}

    h, w = frames[0].shape[:2]
    # Take pixel-wise 90th percentile across sampled frames: true matte bars stay dark in EVERY frame
    sample = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames[:16] if f.shape[:2] == (h, w)]
    if not sample:
        return {"has_bars": False, "bar_type": "none", "bbox": [0, 0, w, h], "active_aspect_ratio": _aspect_label(w, h)}

    stack = np.stack(sample, axis=0)
    hi_proj = np.percentile(stack, 90, axis=0)
    row_max = hi_proj.mean(axis=1)
    col_max = hi_proj.mean(axis=0)

    max_bar_y = int(h * 0.28)
    max_bar_x = int(w * 0.28)

    y0 = 0
    while y0 < max_bar_y and row_max[y0] < dark_thresh:
        y0 += 1
    y1 = h
    while y1 > h - max_bar_y and row_max[y1 - 1] < dark_thresh:
        y1 -= 1

    x0 = 0
    while x0 < max_bar_x and col_max[x0] < dark_thresh:
        x0 += 1
    x1 = w
    while x1 > w - max_bar_x and col_max[x1 - 1] < dark_thresh:
        x1 -= 1

    # Require symmetric or meaningful matte bar (>= 3% of dimension) to avoid cropping accidental shadows
    if y0 < max(4, int(h * 0.03)) or (h - y1) < max(4, int(h * 0.03)):
        y0, y1 = 0, h
    if x0 < max(4, int(w * 0.03)) or (w - x1) < max(4, int(w * 0.03)):
        x0, x1 = 0, w

    # Ensure active frame stays valid
    if (y1 - y0) < h * 0.40:
        y0, y1 = 0, h
    if (x1 - x0) < w * 0.40:
        x0, x1 = 0, w

    has_lb = y0 > 0 or y1 < h
    has_pb = x0 > 0 or x1 < w
    bar_type = "letterbox_and_pillarbox" if (has_lb and has_pb) else ("letterbox" if has_lb else ("pillarbox" if has_pb else "none"))
    return {
        "has_bars": bool(has_lb or has_pb),
        "bar_type": bar_type,
        "bbox": [int(x0), int(y0), int(x1), int(y1)],
        "top_bar_px": int(y0),
        "bottom_bar_px": int(h - y1),
        "left_bar_px": int(x0),
        "right_bar_px": int(w - x1),
        "container_size": [int(w), int(h)],
        "active_size": [int(x1 - x0), int(y1 - y0)],
        "active_aspect_ratio": _aspect_label(x1 - x0, y1 - y0),
    }


def crop_to_active(frame: np.ndarray, active_crop: dict[str, Any] | None) -> np.ndarray:
    if not active_crop or not active_crop.get("has_bars"):
        return frame
    x0, y0, x1, y1 = active_crop["bbox"]
    h, w = frame.shape[:2]
    # Scale bbox if frame was resized relative to container_size
    cw, ch = active_crop.get("container_size") or [w, h]
    if cw > 0 and ch > 0 and (cw != w or ch != h):
        sx, sy = w / cw, h / ch
        x0, x1 = int(round(x0 * sx)), int(round(x1 * sx))
        y0, y1 = int(round(y0 * sy)), int(round(y1 * sy))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 >= 16 and y1 - y0 >= 16:
        return frame[y0:y1, x0:x1]
    return frame


def _extract_palette(frames: list[np.ndarray], k: int = 8) -> list[dict[str, Any]]:
    """Extract perceptual dominant palette via k-means in CIE LAB space."""
    samples = []
    for f in frames[:16]:
        small = cv2.resize(f, (96, 54), interpolation=cv2.INTER_AREA)
        samples.append(small.reshape(-1, 3))
    if not samples:
        return []
    bgr = np.vstack(samples)
    lab = cv2.cvtColor(bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)

    k = min(k, max(1, len(lab) // 20))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    _, labels, centers = cv2.kmeans(lab, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.flatten(), minlength=k).astype(np.float64)
    order = np.argsort(-counts)
    total = float(counts.sum()) or 1.0

    palette = []
    for cid in order:
        c_lab = np.clip(centers[cid], 0, 255).astype(np.uint8).reshape(1, 1, 3)
        c_bgr = cv2.cvtColor(c_lab, cv2.COLOR_LAB2BGR).reshape(3)
        rgb = [int(c_bgr[2]), int(c_bgr[1]), int(c_bgr[0])]
        palette.append(
            {
                "hex": _rgb_to_hex(rgb),
                "rgb": rgb,
                "lab": [
                    round(float(centers[cid][0] * 100.0 / 255.0), 1),
                    round(float(centers[cid][1] - 128.0), 1),
                    round(float(centers[cid][2] - 128.0), 1),
                ],
                "coverage_pct": round(float(counts[cid] / total * 100.0), 2),
            }
        )
    return palette


_IMMERKAER_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)


def _measure_immerkaer_grain(gray_u8: np.ndarray) -> float:
    """Fast Immerkaer noise estimator restricted to strictly flat, mid-tone, non-edge pixels.

    Prevents sharp UI text or crisp vector graphics from inflating film-grain measurements.
    """
    gray_f = gray_u8.astype(np.float32)
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    # Strictly flat interior regions away from edges & clipped blacks/whites
    flat = (grad < 12.0) & (gray_u8 > 22) & (gray_u8 < 234)
    if flat.sum() < 120:
        return 0.0
    conv = np.abs(cv2.filter2D(gray_f, cv2.CV_32F, _IMMERKAER_KERNEL))
    # Median-based robust Immerkaer scaling (less sensitive to stray UI edges than mean)
    med = float(np.median(conv[flat]))
    sigma = med * (math.sqrt(math.pi / 2.0) / 6.0) * 1.4826
    return round(float(np.clip(sigma, 0.0, 20.0)), 3)


def _measure_symmetric_vignette(frames: list[np.ndarray]) -> float:
    """Measure true optical lens vignette across median-stacked frames, requiring >= 3 dark corners."""
    resized = [cv2.cvtColor(cv2.resize(f, (240, 135), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0 for f in frames[:16]]
    if not resized:
        return 0.0
    med = np.median(np.stack(resized, axis=0), axis=0)
    h, w = med.shape
    ch, cw = max(8, h // 4), max(8, w // 4)
    center = float(med[h // 2 - ch // 2 : h // 2 + ch // 2, w // 2 - cw // 2 : w // 2 + cw // 2].mean())
    if center < 0.12:
        return 0.0

    # Check all 4 outer corners individually (lens vignette darkens ALL 4 corners symmetrically)
    kh, kw = max(6, h // 6), max(6, w // 6)
    corners = [
        float(med[:kh, :kw].mean()),
        float(med[:kh, w - kw :].mean()),
        float(med[h - kh :, :kw].mean()),
        float(med[h - kh :, w - kw :].mean()),
    ]
    ratios = [c / (center + 1e-4) for c in corners]
    dark_corners = sum(1 for r in ratios if r < 0.85)
    if dark_corners < 3:
        return 0.0
    # Use the 2nd brightest corner so one dark foreground object never exaggerates vignette
    sym_ratio = float(sorted(ratios)[2])
    return round(float(np.clip(1.0 - sym_ratio, 0.0, 0.55)), 3)


def _measure_frame_optics(bgr: np.ndarray) -> dict[str, float]:
    """Measure grain (Immerkaer), halation/bloom glow, and chromatic aberration on an active frame."""
    h, w = bgr.shape[:2]
    gray_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = gray_u8.astype(np.float32) / 255.0

    grain_sigma = _measure_immerkaer_grain(gray_u8)

    b_ch, g_ch, r_ch = cv2.split(bgr.astype(np.float32) / 255.0)
    hot = (gray > 0.88).astype(np.uint8)
    if hot.sum() > 20:
        dilated = cv2.dilate(hot, np.ones((15, 15), np.uint8))
        halo_ring = (dilated > 0) & (hot == 0)
        if halo_ring.sum() > 20:
            halation_red_bias = float((r_ch[halo_ring] - b_ch[halo_ring]).mean())
            bloom_luma = float(gray[halo_ring].mean())
        else:
            halation_red_bias, bloom_luma = 0.0, 0.0
    else:
        halation_red_bias, bloom_luma = 0.0, 0.0

    edge_r = np.abs(cv2.Sobel(r_ch, cv2.CV_32F, 1, 0, ksize=3))
    edge_b = np.abs(cv2.Sobel(b_ch, cv2.CV_32F, 1, 0, ksize=3))
    border = np.ones((h, w), dtype=bool)
    border[h // 5 : 4 * h // 5, w // 5 : 4 * w // 5] = False
    ca_score = float(np.abs(edge_r[border] - edge_b[border]).mean()) if border.any() else 0.0

    return {
        "grain_sigma": grain_sigma,
        "bloom_glow_index": round(bloom_luma, 3),
        "halation_red_bias": round(halation_red_bias, 3),
        "chromatic_aberration_index": round(ca_score, 4),
    }


def _zone_rgb_offset(rgb_f: np.ndarray, luma: np.ndarray, mask: np.ndarray) -> list[float]:
    if mask.sum() < 40:
        return [0.0, 0.0, 0.0]
    zone_rgb = rgb_f[mask]
    zone_l = luma[mask][:, None]
    diff = (zone_rgb - zone_l).mean(axis=0)
    return [round(float(x), 4) for x in diff]


def analyze_color_science(
    frames: list[np.ndarray],
    *,
    active_crop: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Perform deep quantitative color grading, active-frame cropping, and optical texture forensics."""
    if not frames:
        raise ValueError("analyze_color_science requires at least one frame")

    crop_info = active_crop if active_crop is not None else detect_active_frame_crop(frames)
    cropped = [crop_to_active(f, crop_info) for f in frames[:24]]

    tone_percentiles = [1, 5, 10, 20, 35, 50, 65, 80, 90, 95, 99]
    curves = []
    lift_list, gamma_list, gain_list = [], [], []
    sat_vals, contrast_vals, black_vals, white_vals = [], [], [], []
    shadow_a_vals, shadow_b_vals, mid_a_vals, mid_b_vals, hi_a_vals, hi_b_vals = [], [], [], [], [], []
    mean_l_vals, mean_a_vals, mean_b_vals = [], [], []
    std_l_vals, std_a_vals, std_b_vals = [], [], []
    optics_list = []

    for bgr in cropped:
        small = cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA)
        rgb_f = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)

        L = lab[..., 0] * (100.0 / 255.0)
        a_ch = lab[..., 1] - 128.0
        b_ch = lab[..., 2] - 128.0
        luma = 0.2126 * rgb_f[..., 0] + 0.7152 * rgb_f[..., 1] + 0.0722 * rgb_f[..., 2]

        curves.append([float(np.percentile(luma, p)) for p in tone_percentiles])

        # Wide chroma gate (< 75) captures bold teal-orange & neon cyberpunk split-toning accurately
        chroma = np.hypot(a_ch, b_ch)
        soft_neutral = chroma < 75.0
        lo_cut, hi_cut = float(np.percentile(L, 28)), float(np.percentile(L, 72))
        sh_mask = (L <= max(32.0, lo_cut)) & (L > 2.0) & soft_neutral
        if sh_mask.sum() < 40:
            sh_mask = (L <= max(32.0, lo_cut)) & (L > 1.0)
        md_mask = (L > max(32.0, lo_cut)) & (L < min(68.0, hi_cut)) & soft_neutral
        if md_mask.sum() < 40:
            md_mask = (L > 28.0) & (L < 72.0)
        hi_mask = (L >= min(68.0, hi_cut)) & (L < 99.0) & soft_neutral
        if hi_mask.sum() < 40:
            hi_mask = (L >= min(68.0, hi_cut)) & (L < 99.5)

        lift_list.append(_zone_rgb_offset(rgb_f, luma, sh_mask))
        gamma_list.append(_zone_rgb_offset(rgb_f, luma, md_mask))
        gain_list.append(_zone_rgb_offset(rgb_f, luma, hi_mask))

        lit = hsv[..., 2] > 30
        sat_vals.append(float((hsv[..., 1][lit] / 255.0).mean()) if lit.any() else 0.0)
        contrast_vals.append(float(L.std() / 100.0))
        black_vals.append(float(np.percentile(L, 2)))
        white_vals.append(float(np.percentile(L, 98)))

        mean_l_vals.append(float(L.mean()))
        mean_a_vals.append(float(a_ch.mean()))
        mean_b_vals.append(float(b_ch.mean()))
        std_l_vals.append(float(L.std()))
        std_a_vals.append(float(a_ch.std()))
        std_b_vals.append(float(b_ch.std()))

        shadow_a_vals.append(float(np.median(a_ch[sh_mask])) if sh_mask.sum() >= 20 else 0.0)
        shadow_b_vals.append(float(np.median(b_ch[sh_mask])) if sh_mask.sum() >= 20 else 0.0)
        mid_a_vals.append(float(np.median(a_ch[md_mask])) if md_mask.sum() >= 20 else 0.0)
        mid_b_vals.append(float(np.median(b_ch[md_mask])) if md_mask.sum() >= 20 else 0.0)
        hi_a_vals.append(float(np.median(a_ch[hi_mask])) if hi_mask.sum() >= 20 else 0.0)
        hi_b_vals.append(float(np.median(b_ch[hi_mask])) if hi_mask.sum() >= 20 else 0.0)

        optics_list.append(_measure_frame_optics(bgr))

    med_curve = [round(float(x), 4) for x in np.median(curves, axis=0)]
    lift_rgb = [round(float(x), 4) for x in np.median(lift_list, axis=0)]
    gamma_rgb = [round(float(x), 4) for x in np.median(gamma_list, axis=0)]
    gain_rgb = [round(float(x), 4) for x in np.median(gain_list, axis=0)]

    sat = round(float(np.median(sat_vals)), 3)
    contrast = round(float(np.median(contrast_vals)), 3)
    black_point = round(float(np.median(black_vals)), 2)
    white_point = round(float(np.median(white_vals)), 2)
    mean_l = round(float(np.median(mean_l_vals)), 2)
    mean_a = round(float(np.median(mean_a_vals)), 2)
    mean_b = round(float(np.median(mean_b_vals)), 2)
    std_l = round(float(np.median(std_l_vals)), 2)
    std_a = round(float(np.median(std_a_vals)), 2)
    std_b = round(float(np.median(std_b_vals)), 2)
    shadow_a = round(float(np.median(shadow_a_vals)), 2)
    shadow_b = round(float(np.median(shadow_b_vals)), 2)
    mid_a = round(float(np.median(mid_a_vals)), 2)
    mid_b = round(float(np.median(mid_b_vals)), 2)
    highlight_a = round(float(np.median(hi_a_vals)), 2)
    highlight_b = round(float(np.median(hi_b_vals)), 2)

    optics = {k: round(float(np.median([o[k] for o in optics_list])), 4) for k in optics_list[0].keys()}
    optics["vignette_strength"] = _measure_symmetric_vignette(cropped)

    est_kelvin = int(np.clip(5600 - mean_b * 85, 2800, 9500))

    lifted_blacks = black_point > 9.0
    split_teal_orange = (shadow_b < -2.5 and highlight_b > 4.5) or ((highlight_b - shadow_b) > 10.5 and shadow_b < 0.5)
    if sat < 0.07:
        grade_archetype = "monochrome_noir"
    elif split_teal_orange:
        grade_archetype = "cinematic_teal_orange"
    elif lifted_blacks and mean_l > 55 and sat < 0.30:
        grade_archetype = "airy_pastel_film"
    elif lifted_blacks and mean_b > 5.0:
        grade_archetype = "warm_vintage_kodak"
    elif mean_l < 38 and contrast > 0.20:
        grade_archetype = "moody_low_key_cinema"
    elif sat > 0.44 and contrast > 0.22:
        grade_archetype = "vivid_commercial_pop"
    elif mean_b < -4.0:
        grade_archetype = "cool_cyber_editorial"
    else:
        grade_archetype = "clean_natural_editorial"

    palette = _extract_palette(cropped, k=8)
    s_curve_strength = round(float((med_curve[7] - med_curve[3]) - 0.60), 3)

    return {
        "grade_archetype": grade_archetype,
        "estimated_kelvin": est_kelvin,
        "saturation_mean": sat,
        "contrast_std": contrast,
        "s_curve_strength": s_curve_strength,
        "black_point_l": black_point,
        "white_point_l": white_point,
        "lifted_blacks": lifted_blacks,
        "active_frame": crop_info,
        "mean_lab": {"L": mean_l, "a": mean_a, "b": mean_b},
        "std_lab": {"L": std_l, "a": std_a, "b": std_b},
        "shadow_lab": {"L": round(max(5.0, black_point + 12.0), 2), "a": shadow_a, "b": shadow_b},
        "midtone_lab": {"L": mean_l, "a": mid_a, "b": mid_b},
        "highlight_lab": {"L": round(min(96.0, white_point - 8.0), 2), "a": highlight_a, "b": highlight_b},
        "split_toning": {
            "shadow_a_green_magenta": shadow_a,
            "shadow_b_cool_warm": shadow_b,
            "mid_a_green_magenta": mid_a,
            "mid_b_cool_warm": mid_b,
            "highlight_a_green_magenta": highlight_a,
            "highlight_b_cool_warm": highlight_b,
            "is_teal_orange_split": split_teal_orange,
        },
        "three_way_wheels_rgb": {
            "lift_shadows": lift_rgb,
            "gamma_midtones": gamma_rgb,
            "gain_highlights": gain_rgb,
        },
        "tone_curve": {
            "percentiles": tone_percentiles,
            "luma_values": med_curve,
        },
        "optics_texture": optics,
        "dominant_palette": palette,
    }


def export_cube_lut(color_dna: dict[str, Any], out_path: str | Path, *, size: int = 33, title: str = "GeminiVideoDNA") -> Path:
    """Generate a vectorized, perceptual CIE LAB + PCHIP tone-curve + 3-zone split-tone 33x33x33 .cube 3D LUT.

    Accurately transfers the reference video's luminance curve, black floor, highlight roll-off,
    Reinhard LAB chromatic balance, shadow/midtone/highlight split-toning, and saturation onto
    new footage in ~15 ms.
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # 1. Build identity 3D RGB cube in standard .cube order (R fastest, then G, then B)
    grid = np.linspace(0.0, 1.0, size, dtype=np.float32)
    bb, gg, rr = np.meshgrid(grid, grid, grid, indexing="ij")
    rgb_cube = np.stack([rr, gg, bb], axis=-1).reshape(-1, 1, 3)  # (N, 1, 3)

    # Convert identity cube -> perceptual CIE LAB (OpenCV float32 expects RGB in [0,1] -> L:[0,100], a/b:[-127,127])
    lab_cube = cv2.cvtColor(rgb_cube, cv2.COLOR_RGB2LAB).reshape(-1, 3)
    L = lab_cube[:, 0].copy()
    a = lab_cube[:, 1].copy()
    b = lab_cube[:, 2].copy()

    # 2. Tone-curve L* remapping via monotonic PCHIP spline blended cleanly for natural dynamic range
    tc = color_dna.get("tone_curve") or {}
    pcts = tc.get("percentiles") or []
    vals = tc.get("luma_values") or []
    mean_lab = color_dna.get("mean_lab") or {"L": 50.0, "a": 0.0, "b": 0.0}
    std_lab = color_dna.get("std_lab") or {"L": 22.0, "a": 10.0, "b": 10.0}

    if len(pcts) >= 5 and len(pcts) == len(vals):
        # Anchor endpoints faithfully (supports moody low-key AND airy high-key 2D motion palettes)
        black_l = float(np.clip(color_dna.get("black_point_l", 3.0), 0.0, 75.0))
        white_l = float(np.clip(color_dna.get("white_point_l", 97.0), 55.0, 100.0))
        xs = np.array([0.0] + [float(p) for p in pcts] + [100.0], dtype=np.float32)
        ys = np.array([black_l * 0.92] + [float(v) * 100.0 for v in vals] + [max(white_l, float(vals[-1]) * 100.0)], dtype=np.float32)
        ys = np.maximum.accumulate(np.clip(ys, 0.0, 100.0))
        uniq_x, uniq_idx = np.unique(xs, return_index=True)
        spline = PchipInterpolator(uniq_x, ys[uniq_idx])
        L_curve = np.clip(spline(L), 0.0, 100.0)
        L_reinhard = np.clip((L - 50.0) * float(np.clip(std_lab.get("L", 22.0) / 22.0, 0.55, 1.40)) + float(mean_lab.get("L", 50.0)), 0.0, 100.0)
        L_new = 0.72 * L_curve + 0.28 * L_reinhard
    else:
        L_new = np.clip((L - 50.0) * float(np.clip(std_lab.get("L", 22.0) / 22.0, 0.55, 1.40)) + float(mean_lab.get("L", 50.0)), 0.0, 100.0)
        black_pt = float(color_dna.get("black_point_l", 3.0))
        if black_pt > 6.0:
            floor = min(55.0, black_pt * 0.88)
            L_new = floor + (L_new / 100.0) * (100.0 - floor)

    # 3. Chromatic LAB transfer + Smooth 3-Zone Shadow/Midtone/Highlight Split-Toning
    sat_target = float(color_dna.get("saturation_mean", 0.30))
    if sat_target < 0.07:
        chroma_scale = 0.04
    else:
        ref_chroma_std = math.hypot(float(std_lab.get("a", 12.0)), float(std_lab.get("b", 12.0)))
        chroma_scale = float(np.clip((sat_target / 0.30) * 0.72 + (ref_chroma_std / 24.0) * 0.28, 0.40, 1.65))

    a_new = a * chroma_scale
    b_new = b * chroma_scale

    split = color_dna.get("split_toning") or {}
    sh_a = float(split.get("shadow_a_green_magenta", 0.0))
    sh_b = float(split.get("shadow_b_cool_warm", 0.0))
    md_a = float(split.get("mid_a_green_magenta", float(mean_lab.get("a", 0.0))))
    md_b = float(split.get("mid_b_cool_warm", float(mean_lab.get("b", 0.0))))
    hi_a = float(split.get("highlight_a_green_magenta", 0.0))
    hi_b = float(split.get("highlight_b_cool_warm", 0.0))

    # Smooth 3-zone tonal weights anchored to the REFERENCE video's measured shadow/highlight quantiles!
    # Matches analyze_color_science's shadow/midtone/highlight boundaries even when shadows are lifted.
    ln = np.clip(L_new / 100.0, 0.0, 1.0)
    if len(vals) >= 9:
        lo_q = float(np.clip(vals[3], 0.22, 0.48))   # ~20th percentile of reference luminance
        hi_q = float(np.clip(vals[7], 0.54, 0.84))   # ~80th percentile of reference luminance
    else:
        lo_q, hi_q = 0.34, 0.66
    mid_q = 0.5 * (lo_q + hi_q)
    w_sh = np.clip((mid_q - ln) / max(0.12, mid_q - lo_q), 0.0, 1.0)
    w_hi = np.clip((ln - mid_q) / max(0.12, hi_q - mid_q), 0.0, 1.0)
    w_md = np.clip(1.0 - w_sh - w_hi, 0.0, 1.0)
    w_sum = np.maximum(1e-6, w_sh + w_md + w_hi)
    w_sh, w_md, w_hi = w_sh / w_sum, w_md / w_sum, w_hi / w_sum

    # Smooth plateau across [L=6..94] tapering gently only at extreme pure black/white tips
    chroma_env = np.clip(np.maximum(0.0, np.sin(ln * math.pi)) ** 0.22, 0.25, 1.0)
    zone_a = w_sh * sh_a + w_md * md_a + w_hi * hi_a
    zone_b = w_sh * sh_b + w_md * md_b + w_hi * hi_b
    # Preserve pure 3-zone split-toning when teal-orange/split is active; gently stabilize otherwise
    is_split = bool(split.get("is_teal_orange_split")) or abs(hi_b - sh_b) > 10.0
    if is_split:
        a_shift = zone_a * 0.92 * chroma_env
        b_shift = zone_b * 0.92 * chroma_env
    else:
        a_shift = (0.72 * zone_a + 0.28 * float(mean_lab.get("a", 0.0))) * 0.86 * chroma_env
        b_shift = (0.72 * zone_b + 0.28 * float(mean_lab.get("b", 0.0))) * 0.86 * chroma_env

    # Apply any explicit 3-way RGB wheel shifts (subtle weight prevents double-counting LAB split-tone while preserving Kelvin personalization)
    wheels = color_dna.get("three_way_wheels_rgb") or {}
    lift = np.array(wheels.get("lift_shadows") or [0.0, 0.0, 0.0], dtype=np.float32)
    gamma_w = np.array(wheels.get("gamma_midtones") or [0.0, 0.0, 0.0], dtype=np.float32)
    gain = np.array(wheels.get("gain_highlights") or [0.0, 0.0, 0.0], dtype=np.float32)

    lab_out = np.stack(
        [
            np.clip(L_new, 0.0, 100.0),
            np.clip(a_new + a_shift, -120.0, 120.0),
            np.clip(b_new + b_shift, -120.0, 120.0),
        ],
        axis=-1,
    ).astype(np.float32).reshape(-1, 1, 3)

    rgb_out = cv2.cvtColor(lab_out, cv2.COLOR_LAB2RGB).reshape(-1, 3)

    rgb_offset = w_sh[:, None] * lift[None, :] + w_md[:, None] * gamma_w[None, :] + w_hi[:, None] * gain[None, :]
    rgb_out = np.clip(rgb_out + np.clip(rgb_offset * 0.14, -0.10, 0.10), 0.0, 1.0)

    header = [
        f'TITLE "{title}"',
        "# Generated by gemini-video-dna v2.0 (3-Zone Split-Tone CIE LAB + PCHIP 3D LUT Engine)",
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
        "",
    ]
    body_lines = [f"{r:.6f} {g:.6f} {b_v:.6f}" for r, g, b_v in rgb_out]
    out.write_text("\n".join(header + body_lines) + "\n", encoding="utf-8")
    return out


def build_ffmpeg_grade_filter(
    color_dna: dict[str, Any],
    lut_rel_path: str = "dna/grade.cube",
    *,
    flat_vector_ratio: float = 0.0,
) -> str:
    """Build an FFmpeg -vf filtergraph applying the 3D LUT + calibrated grain + symmetric vignette + Output Blanking."""
    parts = [f"lut3d=file='{lut_rel_path}':interp=trilinear"]
    optics = color_dna.get("optics_texture") or {}
    grain = float(optics.get("grain_sigma", 0.0))
    # Never inject film grain onto clean vector/UI/code motion graphics
    if grain >= 2.5 and flat_vector_ratio < 0.65:
        strength = int(np.clip(round(grain * 1.15), 3, 10))
        parts.append(f"noise=alls={strength}:allf=t+u")
    vig = float(optics.get("vignette_strength", 0.0))
    if vig >= 0.14:
        angle = round(float(np.clip(vig * 0.95, 0.22, 0.55)), 3)
        parts.append(f"vignette=angle={angle}")

    # Post-grade Hollywood Output Blanking: re-matte pure black letterbox/pillarbox bars AFTER LUT & grain
    af = color_dna.get("active_frame") or {}
    if af.get("has_bars") and af.get("container_size"):
        cw, ch = af["container_size"]
        if cw and ch:
            top_f = float(af.get("top_bar_px", 0)) / float(ch)
            bot_f = float(af.get("bottom_bar_px", 0)) / float(ch)
            left_f = float(af.get("left_bar_px", 0)) / float(cw)
            right_f = float(af.get("right_bar_px", 0)) / float(cw)
            if top_f >= 0.04:
                parts.append(f"drawbox=x=0:y=0:w=iw:h=round(ih*{top_f:.4f}):color=black:t=fill")
            if bot_f >= 0.04:
                parts.append(f"drawbox=x=0:y=ih-round(ih*{bot_f:.4f}):w=iw:h=round(ih*{bot_f:.4f}):color=black:t=fill")
            if left_f >= 0.04:
                parts.append(f"drawbox=x=0:y=0:w=round(iw*{left_f:.4f}):h=ih:color=black:t=fill")
            if right_f >= 0.04:
                parts.append(f"drawbox=x=iw-round(iw*{right_f:.4f}):y=0:w=round(iw*{right_f:.4f}):h=ih:color=black:t=fill")

    return ",".join(parts)


def render_color_palette_card(color_dna: dict[str, Any], out_path: str | Path) -> Path:
    """Render a crisp dark-mode Color DNA swatch & tone-curve visual card."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    w, h = 1120, 360
    img = Image.new("RGB", (w, h), (13, 16, 23))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    af = color_dna.get("active_frame") or {}
    bar_txt = f"  |  {af.get('bar_type').upper()} ({af.get('active_aspect_ratio')})" if af.get("has_bars") else ""
    draw.text(
        (24, 18),
        f"COLOR & OPTICS DNA  |  {color_dna.get('grade_archetype', '').upper()}  |  ~{color_dna.get('estimated_kelvin', 5600)}K  |  "
        f"SAT {color_dna.get('saturation_mean', 0):.2f}  |  CONTRAST {color_dna.get('contrast_std', 0):.2f}{bar_txt}",
        fill=(232, 238, 248),
        font=font,
    )

    palette = color_dna.get("dominant_palette") or []
    sw_x = 24
    sw_y = 54
    sw_h = 155
    total_w = 720
    if palette:
        sw_w = max(40, (total_w - 8 * (len(palette) - 1)) // len(palette))
        for p in palette:
            rgb = tuple(p["rgb"])
            draw.rounded_rectangle([sw_x, sw_y, sw_x + sw_w, sw_y + sw_h], radius=10, fill=rgb, outline=(45, 55, 72))
            draw.text((sw_x + 4, sw_y + sw_h + 8), p["hex"], fill=(220, 226, 238), font=font)
            draw.text((sw_x + 4, sw_y + sw_h + 24), f"{p['coverage_pct']:.1f}%", fill=(140, 154, 178), font=font)
            sw_x += sw_w + 8

    cx0, cy0, cw, ch = 780, 54, 310, 220
    draw.rounded_rectangle([cx0, cy0, cx0 + cw, cy0 + ch], radius=10, fill=(20, 25, 36), outline=(50, 62, 82))
    draw.line([(cx0 + 14, cy0 + ch - 14), (cx0 + cw - 14, cy0 + 14)], fill=(58, 70, 92), width=1)
    curve = (color_dna.get("tone_curve") or {}).get("luma_values") or []
    pcts = (color_dna.get("tone_curve") or {}).get("percentiles") or []
    if len(curve) >= 2 and len(curve) == len(pcts):
        pts = [
            (
                cx0 + 14 + (p / 100.0) * (cw - 28),
                cy0 + ch - 14 - float(np.clip(v, 0.0, 1.0)) * (ch - 28),
            )
            for p, v in zip(pcts, curve)
        ]
        draw.line(pts, fill=(96, 188, 255), width=3)
    draw.text((cx0 + 12, cy0 + ch + 10), "TONE CURVE (Luma P1 -> P99)", fill=(165, 180, 205), font=font)

    optics = color_dna.get("optics_texture") or {}
    draw.text(
        (24, 295),
        f"OPTICS:  Grain sigma={optics.get('grain_sigma', 0):.2f}   |   Bloom={optics.get('bloom_glow_index', 0):.2f}   |   "
        f"Halation={optics.get('halation_red_bias', 0):+.3f}   |   Vignette={optics.get('vignette_strength', 0):.2f}   |   "
        f"Black Floor L*={color_dna.get('black_point_l', 0):.1f}",
        fill=(170, 185, 210),
        font=font,
    )

    img.save(out)
    return out
