"""Pixel-level Color Science, Optics Texture Forensics, 3D .cube LUT Export & FFmpeg Grade Chain."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _rgb_to_hex(rgb: tuple[int, int, int] | list[int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(
        max(0, min(255, int(rgb[0]))),
        max(0, min(255, int(rgb[1]))),
        max(0, min(255, int(rgb[2]))),
    )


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
                "lab": [round(float(centers[cid][0] * 100.0 / 255.0), 1), round(float(centers[cid][1] - 128.0), 1), round(float(centers[cid][2] - 128.0), 1)],
                "coverage_pct": round(float(counts[cid] / total * 100.0), 2),
            }
        )
    return palette


def _measure_optics_texture(bgr: np.ndarray) -> dict[str, float]:
    """Measure film grain sigma, halation/bloom glow, chromatic aberration, and radial vignette."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    # 1. Film grain / sensor noise via high-pass residual MAD on low-gradient regions
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    residual = gray - blur
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    flat_mask = grad < np.percentile(grad, 40)
    if flat_mask.sum() > 50:
        mad = float(np.median(np.abs(residual[flat_mask] - np.median(residual[flat_mask]))))
        grain_sigma = round(mad * 1.4826 * 255.0, 3)
    else:
        grain_sigma = round(float(residual.std() * 255.0), 3)

    # 2. Halation / bloom glow around specular highlights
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

    # 3. Chromatic aberration proxy (R vs B edge misalignment near frame borders)
    edge_r = np.abs(cv2.Sobel(r_ch, cv2.CV_32F, 1, 0, ksize=3))
    edge_b = np.abs(cv2.Sobel(b_ch, cv2.CV_32F, 1, 0, ksize=3))
    border = np.ones((h, w), dtype=bool)
    border[h // 5 : 4 * h // 5, w // 5 : 4 * w // 5] = False
    ca_score = float(np.abs(edge_r[border] - edge_b[border]).mean()) if border.any() else 0.0

    # 4. Radial vignette (ratio of outer corner luma to center luma)
    yy, xx = np.ogrid[:h, :w]
    dist = np.hypot((xx - w / 2.0) / max(1.0, w / 2.0), (yy - h / 2.0) / max(1.0, h / 2.0))
    center_luma = float(gray[dist < 0.35].mean()) + 1e-4
    corner_luma = float(gray[dist > 0.85].mean()) if (dist > 0.85).any() else center_luma
    vignette_ratio = float(np.clip(corner_luma / center_luma, 0.1, 1.5))
    vignette_strength = round(max(0.0, 1.0 - vignette_ratio), 3)

    return {
        "grain_sigma": grain_sigma,
        "bloom_glow_index": round(bloom_luma, 3),
        "halation_red_bias": round(halation_red_bias, 3),
        "chromatic_aberration_index": round(ca_score, 4),
        "vignette_strength": vignette_strength,
    }


def _zone_rgb_offset(rgb_f: np.ndarray, luma: np.ndarray, mask: np.ndarray) -> list[float]:
    """Compute RGB tint shift relative to neutral luminance in a tonal zone."""
    if mask.sum() < 50:
        return [0.0, 0.0, 0.0]
    zone_rgb = rgb_f[mask]
    zone_l = luma[mask][:, None]
    diff = (zone_rgb - zone_l).mean(axis=0)
    return [round(float(x), 4) for x in diff]


def analyze_color_science(frames: list[np.ndarray]) -> dict[str, Any]:
    """Perform deep quantitative color grading and optical texture forensics across frames."""
    if not frames:
        raise ValueError("analyze_color_science requires at least one frame")

    sampled = frames[:24]
    tone_percentiles = [1, 5, 10, 20, 35, 50, 65, 80, 90, 95, 99]
    curves = []
    lift_list, gamma_list, gain_list = [], [], []
    sat_vals, contrast_vals, black_vals, white_vals = [], [], [], []
    shadow_b_vals, highlight_b_vals, mean_a_vals, mean_b_vals, mean_l_vals = [], [], [], [], []
    optics_list = []

    for bgr in sampled:
        small = cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA)
        rgb_f = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)

        L = lab[..., 0] * (100.0 / 255.0)
        a_ch = lab[..., 1] - 128.0
        b_ch = lab[..., 2] - 128.0
        luma = 0.2126 * rgb_f[..., 0] + 0.7152 * rgb_f[..., 1] + 0.0722 * rgb_f[..., 2]

        curves.append([float(np.percentile(luma, p)) for p in tone_percentiles])

        # Near-neutral pixels reveal true grading tint rather than saturated objects
        neutral = np.hypot(a_ch, b_ch) < 22.0
        sh_mask = (luma >= 0.02) & (luma <= 0.28) & neutral
        md_mask = (luma > 0.28) & (luma <= 0.72) & neutral
        hi_mask = (luma > 0.72) & (luma <= 0.98) & neutral

        lift_list.append(_zone_rgb_offset(rgb_f, luma, sh_mask))
        gamma_list.append(_zone_rgb_offset(rgb_f, luma, md_mask))
        gain_list.append(_zone_rgb_offset(rgb_f, luma, hi_mask))

        lit = hsv[..., 2] > 35
        sat_vals.append(float((hsv[..., 1][lit] / 255.0).mean()) if lit.any() else 0.0)
        contrast_vals.append(float(L.std() / 100.0))
        black_vals.append(float(np.percentile(L, 2)))
        white_vals.append(float(np.percentile(L, 98)))
        mean_l_vals.append(float(L.mean()))
        mean_a_vals.append(float(a_ch.mean()))
        mean_b_vals.append(float(b_ch.mean()))
        shadow_b_vals.append(float(b_ch[sh_mask].mean()) if sh_mask.sum() > 30 else 0.0)
        highlight_b_vals.append(float(b_ch[hi_mask].mean()) if hi_mask.sum() > 30 else 0.0)
        optics_list.append(_measure_optics_texture(small))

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
    shadow_b = round(float(np.median(shadow_b_vals)), 2)
    highlight_b = round(float(np.median(highlight_b_vals)), 2)

    optics = {
        k: round(float(np.median([o[k] for o in optics_list])), 4)
        for k in optics_list[0].keys()
    }

    # Estimate correlated Kelvin color temperature from overall LAB b* warmth
    est_kelvin = int(np.clip(5600 - mean_b * 85, 2800, 9500))

    # Classify named color grade archetype
    lifted_blacks = black_point > 9.5
    split_teal_orange = shadow_b < -3.5 and highlight_b > 5.0
    if sat < 0.07:
        grade_archetype = "monochrome_noir"
    elif split_teal_orange:
        grade_archetype = "cinematic_teal_orange"
    elif lifted_blacks and mean_l > 55 and sat < 0.30:
        grade_archetype = "airy_pastel_film"
    elif lifted_blacks and mean_b > 6.0:
        grade_archetype = "warm_vintage_kodak"
    elif mean_l < 38 and contrast > 0.20:
        grade_archetype = "moody_low_key_cinema"
    elif sat > 0.44 and contrast > 0.22:
        grade_archetype = "vivid_commercial_pop"
    elif mean_b < -4.0:
        grade_archetype = "cool_cyber_editorial"
    else:
        grade_archetype = "clean_natural_editorial"

    palette = _extract_palette(sampled, k=8)

    # S-curve contrast strength (deviation of P20/P80 from linear ramp)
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
        "mean_lab": {"L": mean_l, "a": mean_a, "b": mean_b},
        "split_toning": {
            "shadow_b_cool_warm": shadow_b,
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
    """Generate a standards-compliant Adobe/Resolve/FFmpeg 3D .cube LUT matching the extracted Color DNA."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    wheels = color_dna.get("three_way_wheels_rgb") or {}
    lift = np.array(wheels.get("lift_shadows") or [0.0, 0.0, 0.0], dtype=np.float32)
    gamma_shift = np.array(wheels.get("gamma_midtones") or [0.0, 0.0, 0.0], dtype=np.float32)
    gain = np.array(wheels.get("gain_highlights") or [0.0, 0.0, 0.0], dtype=np.float32)

    black_lift = max(0.0, (float(color_dna.get("black_point_l", 4.0)) - 3.0) / 100.0) * 0.45
    white_cap = min(1.0, max(0.85, float(color_dna.get("white_point_l", 96.0)) / 100.0))
    sat_target = float(color_dna.get("saturation_mean", 0.30))
    sat_mult = float(np.clip(sat_target / 0.32, 0.05 if sat_target < 0.07 else 0.65, 1.45))
    contrast_std = float(color_dna.get("contrast_std", 0.22))
    contrast_gain = float(np.clip(1.0 + (contrast_std - 0.22) * 1.4, 0.80, 1.35))

    grid = np.linspace(0.0, 1.0, size, dtype=np.float32)
    lines = [
        f'TITLE "{title}"',
        "# Generated by gemini-video-dna (Gemini 4-Native Color Science Engine)",
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
        "",
    ]

    # Standard .cube order: R varies fastest, then G, then B
    for b in grid:
        for g in grid:
            for r in grid:
                rgb = np.array([r, g, b], dtype=np.float32)
                lum = float(0.2126 * r + 0.7152 * g + 0.0722 * b)

                # Smooth tonal weights for shadows / midtones / highlights
                w_sh = max(0.0, 1.0 - lum * 2.5)
                w_hi = max(0.0, (lum - 0.55) / 0.45)
                w_md = max(0.0, 1.0 - w_sh - w_hi)

                # Apply 3-way color wheel offsets (clamped for natural transfer)
                offset = np.clip(lift * w_sh + gamma_shift * w_md + gain * w_hi, -0.18, 0.18)
                rgb = rgb + offset

                # Contrast S-curve around mid-gray 0.5
                rgb = 0.5 + (rgb - 0.5) * contrast_gain

                # Saturation adjustment in luminance-preserving space
                new_lum = float(0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])
                rgb = new_lum + (rgb - new_lum) * sat_mult

                # Black floor lift & white highlight roll-off
                rgb = black_lift + rgb * (white_cap - black_lift)
                rgb = np.clip(rgb, 0.0, 1.0)
                lines.append(f"{rgb[0]:.6f} {rgb[1]:.6f} {rgb[2]:.6f}")

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def build_ffmpeg_grade_filter(color_dna: dict[str, Any], lut_rel_path: str = "dna/grade.cube") -> str:
    """Build an FFmpeg -vf filtergraph applying the extracted 3D LUT + grain + vignette."""
    parts = [f"lut3d=file='{lut_rel_path}':interp=trilinear"]
    optics = color_dna.get("optics_texture") or {}
    grain = float(optics.get("grain_sigma", 0.0))
    if grain >= 2.2:
        strength = int(np.clip(round(grain * 1.6), 3, 18))
        parts.append(f"noise=alls={strength}:allf=t+u")
    vig = float(optics.get("vignette_strength", 0.0))
    if vig >= 0.12:
        angle = round(float(np.clip(vig * 1.15, 0.25, 0.78)), 3)
        parts.append(f"vignette=angle={angle}")
    return ",".join(parts)


def render_color_palette_card(color_dna: dict[str, Any], out_path: str | Path) -> Path:
    """Render a crisp dark-mode Color DNA swatch & tone-curve visual card."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    w, h = 1120, 360
    img = Image.new("RGB", (w, h), (13, 16, 23))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    draw.text(
        (24, 18),
        f"COLOR & OPTICS DNA  |  {color_dna.get('grade_archetype', '').upper()}  |  ~{color_dna.get('estimated_kelvin', 5600)}K  |  "
        f"SAT {color_dna.get('saturation_mean', 0):.2f}  |  CONTRAST {color_dna.get('contrast_std', 0):.2f}",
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

    # Tone curve plot on the right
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
