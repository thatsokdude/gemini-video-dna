"""Zero-dependency Computer-Vision Caption, Text-Overlay & Safe-Zone Detector.

Detects burned-in subtitles/captions across sampled active frames even in --offline mode,
extracting presence, safe-zone position (lower_third / center_punch / upper_safe),
approximate text height %, primary glyph hex color, and outline/backdrop contrast.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .color_science import crop_to_active


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(
        max(0, min(255, int(rgb[0]))),
        max(0, min(255, int(rgb[1]))),
        max(0, min(255, int(rgb[2]))),
    )


def _find_aligned_text_line(
    mask: np.ndarray,
    edges: np.ndarray,
    *,
    h: int,
    rw: int,
    ref_dim: int,
) -> tuple[list[tuple[int, int, int, int, int]], np.ndarray]:
    """Find horizontally aligned crisp character blobs in a binary polarity mask."""
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    char_boxes: list[tuple[int, int, int, int, int]] = []
    min_h = max(5, int(ref_dim * 0.032))
    max_h = max(min_h + 6, int(ref_dim * 0.28))
    for i in range(1, n_cc):
        x, y, bw, bh, area = stats[i]
        # Allow both single characters and bold outlined word-blobs on narrow 9:16 portrait videos
        if min_h <= bh <= max_h and 2 <= bw <= int(rw * 0.58) and area >= 8:
            e_density = float((edges[y : y + bh, x : x + bw] > 0).mean())
            if e_density >= 0.14:
                char_boxes.append((x, y, bw, bh, i))
    if len(char_boxes) < 3:
        return [], labels

    ys = np.array([b[1] + b[3] / 2.0 for b in char_boxes], dtype=np.float32)
    hs = np.array([b[3] for b in char_boxes], dtype=np.float32)
    med_y = float(np.median(ys))
    med_h = float(np.median(hs))
    aligned = [b for b in char_boxes if abs((b[1] + b[3] / 2.0) - med_y) <= max(6.0, med_h * 0.95)]
    if len(aligned) < 3:
        return [], labels
    xs = [b[0] for b in aligned]
    x2s = [b[0] + b[2] for b in aligned]
    span_w = (max(x2s) - min(xs)) / max(1.0, rw)
    if span_w < (0.20 if len(aligned) == 3 else 0.12):
        return [], labels
    return aligned, labels


def _scan_band(bgr: np.ndarray, y0_frac: float, y1_frac: float) -> dict[str, Any]:
    """Detect crisp high-contrast horizontal caption glyph bands (dual-polarity: dark & light/neon backgrounds)."""
    h, w = bgr.shape[:2]
    y0 = max(0, int(h * y0_frac))
    y1 = min(h, int(h * y1_frac))
    if y1 - y0 < 14 or w < 40:
        return {"detected": False, "score": 0.0}

    roi = bgr[y0:y1, :]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    rh, rw = gray.shape
    ref_dim = min(h, w)

    # Scale stroke kernel by min(h, w) so both 16:9 landscape and 9:16 vertical videos isolate letters crisply
    k_sz = max(7, int(round(ref_dim * 0.085)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_sz, k_sz))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    edges = cv2.Canny(gray, 75, 185)

    # Polarity 1: Bright glyph fills (white/yellow text on dark/mid/colored backgrounds)
    bright_mask = ((tophat > 26) & (gray > 130)).astype(np.uint8)
    b_aligned, b_labels = _find_aligned_text_line(bright_mask, edges, h=h, rw=rw, ref_dim=ref_dim)

    # Polarity 2: Dark strokes/outlines (black text or dark-outlined yellow/white captions on bright/pastel/neon backgrounds)
    dark_mask = ((blackhat > 30) & (gray < 115)).astype(np.uint8)
    d_aligned, d_labels = _find_aligned_text_line(dark_mask, edges, h=h, rw=rw, ref_dim=ref_dim)

    if len(b_aligned) >= len(d_aligned) and b_aligned:
        aligned, labels, polarity = b_aligned, b_labels, "bright"
    elif d_aligned:
        aligned, labels, polarity = d_aligned, d_labels, "dark"
    else:
        return {"detected": False, "score": 0.0}

    xs = [b[0] for b in aligned]
    x2s = [b[0] + b[2] for b in aligned]
    med_h = float(np.median([b[3] for b in aligned]))

    # Sample interior glyph pixels for true caption fill color!
    glyph_mask = np.zeros((rh, rw), dtype=bool)
    for _, _, _, _, cid in aligned:
        glyph_mask |= labels == cid

    rgb_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    if polarity == "bright":
        glyph_rgb = rgb_roi[glyph_mask]
        glyph_lum = 0.2126 * glyph_rgb[:, 0] + 0.7152 * glyph_rgb[:, 1] + 0.0722 * glyph_rgb[:, 2]
        core = glyph_rgb[glyph_lum >= np.percentile(glyph_lum, 60)]
        if len(core) == 0:
            core = glyph_rgb
        med_rgb = (int(np.median(core[:, 0])), int(np.median(core[:, 1])), int(np.median(core[:, 2])))
        dil = cv2.dilate(glyph_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        ring = dil & (~glyph_mask)
        ring_luma = float(gray[ring].mean()) if ring.any() else 128.0
        has_dark_outline = ring_luma < 70.0
    else:
        # For dark-outlined captions on light backgrounds, sample inside the tight text bbox for bright fill vs dark fill
        x_min, x_max = max(0, min(xs)), min(rw, max(x2s))
        y_min = max(0, min(b[1] for b in aligned))
        y_max = min(rh, max(b[1] + b[3] for b in aligned))
        box_rgb = rgb_roi[y_min:y_max, x_min:x_max]
        box_sat = cv2.cvtColor(roi[y_min:y_max, x_min:x_max], cv2.COLOR_BGR2HSV)[..., 1]
        vivid = box_rgb[box_sat > 110]
        if len(vivid) >= 12:
            med_rgb = (int(np.median(vivid[:, 0])), int(np.median(vivid[:, 1])), int(np.median(vivid[:, 2])))
        else:
            dark_rgb = rgb_roi[glyph_mask]
            med_rgb = (int(np.median(dark_rgb[:, 0])), int(np.median(dark_rgb[:, 1])), int(np.median(dark_rgb[:, 2])))
        has_dark_outline = True

    score = min(1.0, len(aligned) / 12.0) * (1.2 if has_dark_outline else 0.9)
    return {
        "detected": True,
        "score": round(float(score), 3),
        "char_count": len(aligned),
        "primary_color_hex": _rgb_to_hex(med_rgb),
        "has_dark_outline": has_dark_outline,
        "text_height_pct": round(float(med_h / max(1.0, h) * 100.0), 2),
        "bbox_norm": [
            round(min(xs) / rw, 3),
            round((y0 + min(b[1] for b in aligned)) / h, 3),
            round((max(x2s) - min(xs)) / rw, 3),
            round(med_h / h, 3),
        ],
    }


def detect_caption_and_overlay_dna(
    frames: list[np.ndarray],
    *,
    active_crop: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Scan sampled active frames to measure caption presence, zone, hex color, outline, and scale."""
    if not frames:
        return {"captions_present": False, "detection_rate": 0.0}

    bands = (
        ("lower_third", 0.68, 0.98),
        ("center_punch", 0.38, 0.68),
        ("upper_safe", 0.04, 0.28),
    )
    sampled = [crop_to_active(f, active_crop) for f in frames[:16]]
    hits: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in bands}

    for f in sampled:
        for name, y0, y1 in bands:
            res = _scan_band(f, y0, y1)
            if res.get("detected") and res.get("score", 0.0) >= 0.35:
                hits[name].append(res)

    best_zone = max(hits.keys(), key=lambda z: len(hits[z]))
    best_hits = hits[best_zone]
    rate = len(best_hits) / max(1, len(sampled))
    present = rate >= 0.25 and len(best_hits) >= 2

    if not present:
        return {
            "captions_present": False,
            "detection_rate": round(rate, 2),
            "caption_style": {
                "font_archetype": "bold_geometric_sans",
                "case_style": "UPPERCASE",
                "primary_color_hex": "#FFFFFF",
                "highlight_color_hex": "#FACC15",
                "stroke_and_shadow": "4px black outline + soft drop shadow",
                "position_zone": "lower_third",
                "animation_feel": "word_pop_bounce",
                "words_per_caption_chunk": 3,
            },
            "graphics_and_hud": [],
        }

    # Aggregate measured hex color (pick mode / median RGB across detected caption frames)
    rgbs = []
    for h_item in best_hits:
        hx = h_item["primary_color_hex"].lstrip("#")
        rgbs.append((int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)))
    med_rgb = tuple(int(np.median([c[i] for c in rgbs])) for i in range(3))
    primary_hex = _rgb_to_hex(med_rgb)

    # Check if text is already colored (e.g. yellow captions) vs white captions
    is_colored = (max(med_rgb) - min(med_rgb)) > 45
    highlight_hex = primary_hex if is_colored else "#FACC15"
    outline_rate = sum(1 for x in best_hits if x.get("has_dark_outline")) / len(best_hits)
    med_h_pct = round(float(np.median([x["text_height_pct"] for x in best_hits])), 2)

    return {
        "captions_present": True,
        "detection_rate": round(rate, 2),
        "measured_text_height_pct": med_h_pct,
        "sample_bbox_norm": best_hits[0]["bbox_norm"],
        "caption_style": {
            "font_archetype": "bold_geometric_sans",
            "case_style": "UPPERCASE",
            "primary_color_hex": primary_hex,
            "highlight_color_hex": highlight_hex,
            "stroke_and_shadow": "thick dark outline + shadow" if outline_rate >= 0.5 else "clean drop shadow",
            "position_zone": best_zone,
            "animation_feel": "word_pop_bounce",
            "words_per_caption_chunk": 3,
        },
        "graphics_and_hud": [f"detected_caption_band:{best_zone} ({primary_hex}, h~{med_h_pct}%)"],
    }
