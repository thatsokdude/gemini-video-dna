"""Quantitative Lighting Rig & Depth-of-Field Forensics + Top-Down 2D Studio Lighting Diagram SVG."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _linear_luma(gray_u8: np.ndarray) -> np.ndarray:
    return (gray_u8.astype(np.float32) / 255.0) ** 2.2


def _detect_subject_box(bgr: np.ndarray) -> tuple[float, float, float, float, str]:
    """Locate primary subject (face via Haar cascade, else sharpest high-saliency central region)."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    cascade_path = getattr(cv2.data, "haarcascades", "") + "haarcascade_frontalface_default.xml"
    if cascade_path and Path(cascade_path).is_file():
        clf = cv2.CascadeClassifier(cascade_path)
        faces = clf.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(max(24, w // 12), max(24, h // 12)))
        if len(faces) > 0:
            fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])
            return fx / w, fy / h, fw / w, fh / h, "face"

    # Fallback: find highest-sharpness block in inner 70% of frame
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    gh, gw = 4, 4
    best_score = -1.0
    best_box = (0.25, 0.20, 0.50, 0.60)
    for r in range(gh):
        for c in range(gw):
            y0, y1 = int(r * h / gh), int((r + 1) * h / gh)
            x0, x1 = int(c * w / gw), int((c + 1) * w / gw)
            center_weight = 1.25 if (1 <= r <= 2 and 1 <= c <= 2) else 0.85
            score = float(lap[y0:y1, x0:x1].mean()) * center_weight
            if score > best_score:
                best_score = score
                best_box = (
                    max(0.05, x0 / w - 0.08),
                    max(0.05, y0 / h - 0.08),
                    min(0.60, (x1 - x0) / w + 0.16),
                    min(0.65, (y1 - y0) / h + 0.16),
                )
    return (*best_box, "subject")


def measure_frame_lighting(bgr: np.ndarray) -> dict[str, Any]:
    """Measure key-to-fill contrast ratio, azimuth, elevation, softness, Kelvin, DOF blur, and practicals."""
    h, w = bgr.shape[:2]
    bx, by, bw, bh, subj_kind = _detect_subject_box(bgr)
    x0 = max(0, int(bx * w))
    y0 = max(0, int(by * h))
    x1 = min(w, int((bx + bw) * w))
    y1 = min(h, int((by + bh) * h))
    xm = (x0 + x1) // 2
    if x1 - x0 < 16 or y1 - y0 < 16:
        x0, y0, x1, y1 = w // 4, h // 4, 3 * w // 4, 3 * h // 4
        xm = w // 2

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    left_lin = float(_linear_luma(gray[y0:y1, x0:xm]).mean()) + 1e-4
    right_lin = float(_linear_luma(gray[y0:y1, xm:x1]).mean()) + 1e-4
    ratio = max(left_lin, right_lin) / min(left_lin, right_lin)
    stops = math.log2(max(1.0, ratio))
    key_side = "left" if left_lin >= right_lin else "right"

    # Estimate key azimuth degrees from camera axis (-90 left, 0 frontal, +90 right)
    if ratio < 1.25:
        azimuth_deg = 0.0
    else:
        mag = min(85.0, 22.0 + math.log2(ratio) * 28.0)
        azimuth_deg = -mag if key_side == "left" else mag

    # Vertical key elevation
    top_lin = float(_linear_luma(gray[y0 : y0 + max(4, (y1 - y0) // 3), x0:x1]).mean()) + 1e-4
    bot_lin = float(_linear_luma(gray[y1 - max(4, (y1 - y0) // 3) : y1, x0:x1]).mean()) + 1e-4
    top_bottom_ratio = top_lin / bot_lin
    if top_bottom_ratio > 1.30:
        elevation = "high_overhead"
        elevation_deg = 42.0
    elif top_bottom_ratio < 0.82:
        elevation = "low_underlit"
        elevation_deg = -20.0
    else:
        elevation = "eye_level"
        elevation_deg = 12.0

    # Penumbra softness (lit-to-shadow ramp width across subject)
    softness = 0.65
    if ratio >= 1.35:
        band = _linear_luma(gray[y0 + (y1 - y0) // 4 : y0 + 3 * (y1 - y0) // 4, x0:x1]).mean(axis=0)
        if len(band) > 10:
            prof = band if key_side == "right" else band[::-1]
            lo, hi = float(np.percentile(prof, 10)), float(np.percentile(prof, 90))
            if hi - lo > 1e-3:
                i20 = int(np.argmax(prof >= lo + 0.2 * (hi - lo)))
                i80 = int(np.argmax(prof >= lo + 0.8 * (hi - lo)))
                softness = float(np.clip(max(0, i80 - i20) / len(prof), 0.05, 1.0))

    # Background separation & shallow DOF proxy
    bg_mask = np.ones((h, w), dtype=bool)
    bg_mask[y0:y1, x0:x1] = False
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    subj_sharp = float(lap[y0:y1, x0:x1].mean()) + 1e-3
    bg_sharp = float(lap[bg_mask].mean()) if bg_mask.any() else subj_sharp
    bg_blur_ratio = float(np.clip(bg_sharp / subj_sharp, 0.05, 2.0))

    subj_luma = float(np.median(gray[y0:y1, x0:x1]))
    bg_luma = float(np.median(gray[bg_mask])) if bg_mask.any() else subj_luma
    subj_warmth = float(lab[y0:y1, x0:x1, 2].mean() - 128.0)
    bg_warmth = float(lab[..., 2][bg_mask].mean() - 128.0) if bg_mask.any() else subj_warmth

    # Practical / rim specular point lights in background
    hot_bg = ((gray > 235) & bg_mask).astype(np.uint8)
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(hot_bg, connectivity=8)
    point_lights = sum(1 for i in range(1, n_cc) if 2 <= stats[i, cv2.CC_STAT_AREA] <= 0.008 * h * w)

    # Rim / edge highlight proxy along subject boundary
    rim_band = np.zeros((h, w), dtype=bool)
    pad = max(3, int(0.03 * min(w, h)))
    rim_band[max(0, y0 - pad) : min(h, y1 + pad), max(0, x0 - pad) : min(w, x1 + pad)] = True
    rim_band[y0:y1, x0:x1] = False
    rim_luma = float(np.percentile(gray[rim_band], 92)) if rim_band.any() else 0.0
    has_rim = rim_luma > max(185.0, subj_luma + 55.0)

    return {
        "subject_kind": subj_kind,
        "key_side": key_side,
        "key_azimuth_deg": round(azimuth_deg, 1),
        "key_elevation": elevation,
        "key_elevation_deg": elevation_deg,
        "contrast_ratio": round(ratio, 2),
        "contrast_stops": round(stops, 2),
        "softness_index": round(softness, 3),
        "subject_luma": round(subj_luma, 1),
        "bg_luma": round(bg_luma, 1),
        "subject_bg_separation": round(subj_luma - bg_luma, 1),
        "subject_kelvin_est": int(np.clip(5600 - subj_warmth * 90, 2700, 9000)),
        "bg_kelvin_est": int(np.clip(5600 - bg_warmth * 90, 2700, 9000)),
        "mixed_color_temp": abs(subj_warmth - bg_warmth) > 9.0,
        "bg_blur_ratio": round(bg_blur_ratio, 3),
        "shallow_dof": bg_blur_ratio < 0.55,
        "practical_point_lights": int(point_lights),
        "rim_light_detected": bool(has_rim),
        "dark_pixel_share": round(float((gray < 28).mean()), 3),
    }


def analyze_lighting_rig(
    frames: list[np.ndarray],
    *,
    active_crop: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate per-frame lighting metrics (on active picture area) into a unified 3D Virtual Lighting Blueprint."""
    from .color_science import crop_to_active

    if not frames:
        raise ValueError("analyze_lighting_rig requires at least one frame")

    per = [measure_frame_lighting(crop_to_active(f, active_crop)) for f in frames[:20]]
    ratio = round(float(np.median([p["contrast_ratio"] for p in per])), 2)
    stops = round(float(np.median([p["contrast_stops"] for p in per])), 2)
    az = round(float(np.median([p["key_azimuth_deg"] for p in per])), 1)
    el_deg = round(float(np.median([p["key_elevation_deg"] for p in per])), 1)
    soft = round(float(np.median([p["softness_index"] for p in per])), 3)
    subj_k = int(np.median([p["subject_kelvin_est"] for p in per]))
    bg_k = int(np.median([p["bg_kelvin_est"] for p in per]))
    blur = round(float(np.median([p["bg_blur_ratio"] for p in per])), 3)
    sep = round(float(np.median([p["subject_bg_separation"] for p in per])), 1)
    dark_share = round(float(np.median([p["dark_pixel_share"] for p in per])), 3)
    subj_luma = round(float(np.median([p["subject_luma"] for p in per])), 1)
    bg_luma = round(float(np.median([p["bg_luma"] for p in per])), 1)
    rim_rate = float(np.mean([1.0 if p["rim_light_detected"] else 0.0 for p in per]))
    practicals = int(round(float(np.median([p["practical_point_lights"] for p in per]))))

    key_side = "frontal" if abs(az) < 15 else ("camera_left" if az < 0 else "camera_right")
    quality = "soft_diffused" if soft >= 0.34 or ratio < 1.35 else ("hard_directional" if soft <= 0.16 else "medium_softbox")

    if dark_share > 0.38 and bg_luma < 45:
        lighting_style = "low_key_chiaroscuro"
    elif subj_luma > 165 and dark_share < 0.05 and ratio < 1.6:
        lighting_style = "high_key_commercial"
    elif sep < -25:
        lighting_style = "backlit_silhouette_rim"
    elif ratio >= 2.2:
        lighting_style = "rembrandt_dramatic_side_key"
    elif abs(subj_k - bg_k) > 900:
        lighting_style = "motivated_dual_temp_cinematic"
    else:
        lighting_style = "soft_frontal_studio_key"

    dof_label = (
        "shallow_cinematic_bokeh (est. f/1.4-f/2.2)"
        if blur < 0.45
        else "moderate_separation (est. f/2.8-f/4)"
        if blur < 0.80
        else "deep_focus (est. f/5.6-f/8+)"
    )

    return {
        "lighting_style": lighting_style,
        "key_light": {
            "side": key_side,
            "azimuth_deg": az,
            "elevation_deg": el_deg,
            "quality": quality,
            "softness_index": soft,
            "kelvin_est": subj_k,
        },
        "fill_light": {
            "contrast_ratio": f"{ratio:.1f}:1",
            "contrast_ratio_numeric": ratio,
            "contrast_stops": stops,
            "fill_level": "strong_bounce" if ratio < 1.5 else ("balanced_negative_fill" if ratio < 2.6 else "minimal_deep_shadow"),
        },
        "rim_and_background": {
            "rim_light_present": rim_rate >= 0.35,
            "rim_detection_rate": round(rim_rate, 2),
            "background_kelvin_est": bg_k,
            "mixed_color_temperature": abs(subj_k - bg_k) > 750,
            "subject_bg_luma_separation": sep,
            "practical_lights_avg": practicals,
        },
        "optics_depth": {
            "bg_blur_ratio": blur,
            "dof_character": dof_label,
        },
        "exposure": {
            "subject_luma": subj_luma,
            "bg_luma": bg_luma,
            "dark_pixel_share": dark_share,
        },
    }


def _kelvin_to_svg_color(kelvin: int) -> str:
    if kelvin <= 3600:
        return "#FFAA4C"
    if kelvin <= 4700:
        return "#FFD28A"
    if kelvin <= 6000:
        return "#F4F8FF"
    return "#7CC6FF"


def render_lighting_rig_svg(lighting_dna: dict[str, Any], out_path: str | Path) -> Path:
    """Generate a top-down 2D studio lighting & camera blueprint SVG."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    key = lighting_dna.get("key_light") or {}
    fill = lighting_dna.get("fill_light") or {}
    rim = lighting_dna.get("rim_and_background") or {}
    optics = lighting_dna.get("optics_depth") or {}

    az = float(key.get("azimuth_deg", -35.0))
    rad = math.radians(az)
    # Subject at (260, 185), Camera at (260, 325)
    sx, sy = 260.0, 185.0
    cx, cy = 260.0, 325.0
    # Key placed at radius 120 around subject, angle 0 = towards camera (+Y)
    kx = sx + math.sin(rad) * 120.0
    ky = sy + math.cos(rad) * 120.0
    key_color = _kelvin_to_svg_color(int(key.get("kelvin_est", 5200)))
    bg_color = _kelvin_to_svg_color(int(rim.get("background_kelvin_est", 5600)))

    # Opposite side fill
    fx = sx - math.sin(rad) * 115.0 if abs(az) >= 15 else sx + 95.0
    fy = sy + math.cos(rad) * 105.0 if abs(az) >= 15 else sy + 80.0
    fill_opacity = 0.75 if float(fill.get("contrast_ratio_numeric", 2.0)) < 1.8 else 0.35

    rim_svg = ""
    if rim.get("rim_light_present"):
        rx = sx - math.sin(rad) * 95.0
        ry = sy - 95.0
        rim_svg = f"""
  <line x1="{rx:.1f}" y1="{ry:.1f}" x2="{sx:.1f}" y2="{sy:.1f}" stroke="{bg_color}" stroke-width="2" stroke-dasharray="5,5" opacity="0.8"/>
  <circle cx="{rx:.1f}" cy="{ry:.1f}" r="14" fill="{bg_color}" fill-opacity="0.25" stroke="{bg_color}" stroke-width="2"/>
  <text x="{rx:.1f}" y="{ry - 20:.1f}" text-anchor="middle" fill="{bg_color}" font-size="11" font-family="monospace">RIM / HAIR</text>"""

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 400" width="720" height="400">
  <defs>
    <radialGradient id="keyGlow" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="{key_color}" stop-opacity="0.55"/>
      <stop offset="100%" stop-color="{key_color}" stop-opacity="0.0"/>
    </radialGradient>
  </defs>
  <rect width="720" height="400" rx="14" fill="#0B0F17"/>
  <text x="24" y="30" fill="#E6EEF9" font-size="14" font-weight="bold" font-family="monospace">3D VIRTUAL LIGHTING &amp; CAMERA RIG  |  {str(lighting_dna.get('lighting_style', '')).upper()}</text>

  <!-- Studio Floor Grid -->
  <rect x="24" y="48" width="470" height="328" rx="10" fill="#121826" stroke="#243047"/>
  <line x1="260" y1="58" x2="260" y2="366" stroke="#1E293B" stroke-dasharray="4,4"/>
  <line x1="34" y1="185" x2="484" y2="185" stroke="#1E293B" stroke-dasharray="4,4"/>
  <text x="260" y="70" text-anchor="middle" fill="#64748B" font-size="11" font-family="monospace">BACKGROUND ({rim.get('background_kelvin_est', 5600)}K)</text>

  <!-- Camera FOV Cone -->
  <polygon points="{cx},{cy} 160,90 360,90" fill="#38BDF8" fill-opacity="0.07" stroke="#38BDF8" stroke-opacity="0.25"/>

  <!-- Key Light -->
  <circle cx="{kx:.1f}" cy="{ky:.1f}" r="42" fill="url(#keyGlow)"/>
  <line x1="{kx:.1f}" y1="{ky:.1f}" x2="{sx:.1f}" y2="{sy:.1f}" stroke="{key_color}" stroke-width="2.5"/>
  <circle cx="{kx:.1f}" cy="{ky:.1f}" r="16" fill="{key_color}" fill-opacity="0.3" stroke="{key_color}" stroke-width="2.5"/>
  <text x="{kx:.1f}" y="{ky + 30:.1f}" text-anchor="middle" fill="{key_color}" font-size="11" font-weight="bold" font-family="monospace">KEY {key.get('kelvin_est', 5200)}K ({az:+.0f}°)</text>

  <!-- Fill / Negative Fill -->
  <line x1="{fx:.1f}" y1="{fy:.1f}" x2="{sx:.1f}" y2="{sy:.1f}" stroke="#94A3B8" stroke-width="1.5" stroke-dasharray="4,4" opacity="{fill_opacity}"/>
  <circle cx="{fx:.1f}" cy="{fy:.1f}" r="13" fill="#94A3B8" fill-opacity="{fill_opacity * 0.35:.2f}" stroke="#94A3B8" stroke-width="1.5"/>
  <text x="{fx:.1f}" y="{fy + 26:.1f}" text-anchor="middle" fill="#94A3B8" font-size="10" font-family="monospace">FILL ({fill.get('contrast_ratio', '2.0:1')})</text>
  {rim_svg}

  <!-- Subject -->
  <circle cx="{sx:.1f}" cy="{sy:.1f}" r="22" fill="#1E293B" stroke="#F8FAFC" stroke-width="2.5"/>
  <text x="{sx:.1f}" y="{sy + 4:.1f}" text-anchor="middle" fill="#F8FAFC" font-size="11" font-weight="bold" font-family="monospace">SUBJ</text>

  <!-- Camera -->
  <rect x="{cx - 22:.1f}" y="{cy - 14:.1f}" width="44" height="28" rx="6" fill="#0EA5E9" fill-opacity="0.25" stroke="#38BDF8" stroke-width="2"/>
  <text x="{cx:.1f}" y="{cy + 4:.1f}" text-anchor="middle" fill="#E0F2FE" font-size="11" font-weight="bold" font-family="monospace">CAM</text>

  <!-- Telemetry Panel -->
  <rect x="510" y="48" width="186" height="328" rx="10" fill="#121826" stroke="#243047"/>
  <text x="524" y="76" fill="#38BDF8" font-size="12" font-weight="bold" font-family="monospace">TELEMETRY</text>
  <text x="524" y="106" fill="#CBD5E1" font-size="11" font-family="monospace">Key Side: {key.get('side', 'frontal')}</text>
  <text x="524" y="130" fill="#CBD5E1" font-size="11" font-family="monospace">Azimuth:  {az:+.0f} deg</text>
  <text x="524" y="154" fill="#CBD5E1" font-size="11" font-family="monospace">Elev:     {key.get('elevation_deg', 12):+.0f} deg</text>
  <text x="524" y="178" fill="#CBD5E1" font-size="11" font-family="monospace">Quality:  {key.get('quality', 'soft')}</text>
  <text x="524" y="202" fill="#CBD5E1" font-size="11" font-family="monospace">Ratio:    {fill.get('contrast_ratio', '2.0:1')}</text>
  <text x="524" y="226" fill="#CBD5E1" font-size="11" font-family="monospace">Stops:    {fill.get('contrast_stops', 1.0):.1f} EV</text>
  <text x="524" y="250" fill="#CBD5E1" font-size="11" font-family="monospace">Subj CT:  {key.get('kelvin_est', 5200)}K</text>
  <text x="524" y="274" fill="#CBD5E1" font-size="11" font-family="monospace">BG CT:    {rim.get('background_kelvin_est', 5600)}K</text>
  <text x="524" y="298" fill="#CBD5E1" font-size="11" font-family="monospace">Rim:      {'YES' if rim.get('rim_light_present') else 'NO'}</text>
  <text x="524" y="322" fill="#CBD5E1" font-size="11" font-family="monospace">DOF Blur: {optics.get('bg_blur_ratio', 0.8):.2f}</text>
  <text x="524" y="346" fill="#94A3B8" font-size="10" font-family="monospace">Practicals: {rim.get('practical_lights_avg', 0)}</text>
</svg>
"""
    out.write_text(svg, encoding="utf-8")
    return out
