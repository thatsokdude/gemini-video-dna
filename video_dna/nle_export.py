"""Pro NLE Export Pack (CMX 3600 EDL, FCPXML v1.10, DaVinci Resolve Recipe, Remotion Theme) & Sellable Style Packager."""

from __future__ import annotations

import json
import xml.sax.saxutils as xml_esc
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__


def _sec_to_smpte(seconds: float, fps: float = 24.0) -> str:
    """Convert seconds to SMPTE non-drop timecode HH:MM:SS:FF (1-hour timeline start)."""
    tb = max(1, int(round(fps)))
    total_frames = max(0, int(round(max(0.0, seconds) * tb)))
    # Standard NLE timeline starts at 01:00:00:00
    total_frames += 3600 * tb
    ff = total_frames % tb
    total_sec = total_frames // tb
    ss = total_sec % 60
    mm = (total_sec // 60) % 60
    hh = total_sec // 3600
    return f"{hh:02d}:{mm:02d}:{ss:02d}:{ff:02d}"


def export_cmx3600_edl(
    *,
    title: str,
    shots: list[dict[str, Any]],
    fps: float,
    out_path: Path,
) -> Path:
    """Generate an industry-standard CMX 3600 EDL (opens in DaVinci Resolve, Premiere Pro, Final Cut Pro, Avid)."""
    tb = max(1, int(round(fps or 24.0)))
    lines = [
        f"TITLE: {title[:64]}",
        "FCM: NON-DROP FRAME",
        "",
    ]
    for i, s in enumerate(shots, start=1):
        start_s = float(s.get("start_s") or 0.0)
        end_s = float(s.get("end_s") or (start_s + 2.0))
        dur_s = max(0.05, end_s - start_s)
        src_in = _sec_to_smpte(0.0, tb)
        src_out = _sec_to_smpte(dur_s, tb)
        rec_in = _sec_to_smpte(start_s, tb)
        rec_out = _sec_to_smpte(end_s, tb)
        tr = str(s.get("transition_in") or "hard_cut").lower()
        edit_type = "D    012" if ("dissolve" in tr or "fade" in tr) else "C       "
        reel = f"SHOT{i:03d}"[:8].ljust(8)
        lines.append(f"{i:03d}  {reel} V     {edit_type} {src_in} {src_out} {rec_in} {rec_out}")
        move = ((s.get("motion") or {}).get("camera_move") or "static")
        lines.append(f"* FROM CLIP NAME: SHOT_{i:03d}_{move.upper()}")
        lines.append(f"* COMMENT: TRANSITION={tr.upper()} DURATION={dur_s:.2f}s")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def export_fcpxml_template(
    *,
    title: str,
    meta: dict[str, Any],
    shots: list[dict[str, Any]],
    audio_dna: dict[str, Any],
    out_path: Path,
) -> Path:
    """Generate a Final Cut Pro / DaVinci Resolve FCPXML v1.10 template with shot & beat markers."""
    fps = int(round(float(meta.get("fps") or 24.0)))
    fps = fps if fps in (24, 25, 30, 50, 60) else 24
    w = int(meta.get("width") or 1920)
    h = int(meta.get("height") or 1080)
    total_dur = max(1.0, float(meta.get("duration_s") or sum(float(s.get("duration_s") or 2.0) for s in shots)))
    total_frames = max(1, int(round(total_dur * fps)))

    clip_nodes: list[str] = []
    for i, s in enumerate(shots, start=1):
        st_f = int(round(float(s.get("start_s") or 0.0) * fps))
        du_f = max(1, int(round(float(s.get("duration_s") or 2.0) * fps)))
        move = str((s.get("motion") or {}).get("camera_move") or "static")
        tr = str(s.get("transition_in") or "hard_cut")
        cname = xml_esc.escape(f"Shot {i:02d} [{move} / {tr}]")
        clip_nodes.append(
            f'          <gap name="{cname}" offset="{st_f}/{fps}s" duration="{du_f}/{fps}s" start="0s">\n'
            f'            <marker start="0s" duration="1/{fps}s" value="{cname}"/>\n'
            f"          </gap>"
        )

    beats = (audio_dna.get("beat_timestamps_s") or [])[:40]
    beat_markers = "\n".join(
        f'        <marker start="{int(round(float(bt) * fps))}/{fps}s" duration="1/{fps}s" value="BEAT"/>'
        for bt in beats
    )

    safe_title = xml_esc.escape(title)
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE fcpxml>
<fcpxml version="1.10">
  <resources>
    <format id="r1" name="FFVideoFormat{h}p{fps}" frameDuration="1/{fps}s" width="{w}" height="{h}" colorSpace="1-1-1 (Rec. 709)"/>
  </resources>
  <library>
    <event name="{safe_title} Style Blueprint">
      <project name="{safe_title} — Director Cut Template">
        <sequence format="r1" duration="{total_frames}/{fps}s" tcStart="3600s" tcFormat="NDF">
          <spine>
{chr(10).join(clip_nodes)}
          </spine>
{beat_markers}
        </sequence>
      </project>
    </event>
  </library>
</fcpxml>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(xml, encoding="utf-8")
    return out_path


def export_davinci_resolve_recipe(
    *,
    title: str,
    color_dna: dict[str, Any],
    lighting_dna: dict[str, Any],
    audio_dna: dict[str, Any],
    out_path: Path,
) -> Path:
    """Write a pro colorist grading recipe for DaVinci Resolve, Premiere Lumetri, Final Cut & CapCut."""
    wheels = color_dna.get("three_way_wheels_rgb") or {}
    split = color_dna.get("split_toning") or {}
    optics = color_dna.get("optics_texture") or {}
    loud = audio_dna.get("loudness") or {}
    recipe = {
        "style_title": title,
        "compatible_nles": ["DaVinci Resolve 19+", "Adobe Premiere Pro (Lumetri)", "Final Cut Pro", "CapCut Pro", "FFmpeg"],
        "lut_3d_cube": "../dna/grade.cube",
        "color_science": {
            "archetype": color_dna.get("grade_archetype"),
            "kelvin_target": color_dna.get("estimated_kelvin"),
            "saturation_mean": color_dna.get("saturation_mean"),
            "contrast_std": color_dna.get("contrast_std"),
            "black_point_l": color_dna.get("black_point_l"),
            "white_point_l": color_dna.get("white_point_l"),
            "lifted_blacks": color_dna.get("lifted_blacks"),
            "active_frame": color_dna.get("active_frame"),
        },
        "davinci_primary_wheels_rgb": {
            "lift_shadows": wheels.get("lift_shadows", [0.0, 0.0, 0.0]),
            "gamma_midtones": wheels.get("gamma_midtones", [0.0, 0.0, 0.0]),
            "gain_highlights": wheels.get("gain_highlights", [0.0, 0.0, 0.0]),
        },
        "split_toning_lab": split,
        "film_emulation_node": {
            "grain_sigma": optics.get("grain_sigma", 0.0),
            "vignette_strength": optics.get("vignette_strength", 0.0),
            "bloom_glow_index": optics.get("bloom_glow_index", 0.0),
            "halation_red_bias": optics.get("halation_red_bias", 0.0),
        },
        "lighting_reference": lighting_dna,
        "audio_mastering_node": {
            "integrated_lufs": loud.get("integrated_lufs", -14.0),
            "true_peak_dbtp": loud.get("true_peak_dbtp", -1.5),
            "bpm_estimate": audio_dna.get("bpm_estimate", 0.0),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(recipe, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path


def export_remotion_style_ts(
    *,
    style_slug: str,
    codename: str,
    meta: dict[str, Any],
    color_dna: dict[str, Any],
    lighting_dna: dict[str, Any],
    motion_summary: dict[str, Any],
    rhythm_metrics: dict[str, Any],
    typography: dict[str, Any],
    audio_dna: dict[str, Any],
    out_path: Path,
) -> Path:
    """Export a drop-in TypeScript theme & physics module for Remotion and HyperFrames projects."""
    palette = [p.get("hex", "#FFFFFF") for p in (color_dna.get("dominant_palette") or [])[:6]]
    cap = typography.get("caption_style") or {}
    af = color_dna.get("active_frame") or {}
    pacing = str(rhythm_metrics.get("pacing_profile") or "editorial")
    stiffness = 220 if "hyper" in pacing or "punchy" in pacing else 130
    damping = 18 if "hyper" in pacing or "punchy" in pacing else 22

    ts_obj = {
        "styleSlug": style_slug,
        "codename": codename,
        "composition": {
            "width": int(meta.get("width") or 1920),
            "height": int(meta.get("height") or 1080),
            "fps": int(round(float(meta.get("fps") or 24.0))),
            "aspectRatio": meta.get("aspect_ratio", "16:9"),
            "activeAspectRatio": af.get("active_aspect_ratio", meta.get("aspect_ratio", "16:9")),
            "hasLetterboxBars": bool(af.get("has_bars")),
        },
        "color": {
            "archetype": color_dna.get("grade_archetype"),
            "kelvin": color_dna.get("estimated_kelvin", 5600),
            "saturationMean": color_dna.get("saturation_mean", 0.30),
            "contrastStd": color_dna.get("contrast_std", 0.22),
            "blackPointL": color_dna.get("black_point_l", 5.0),
            "palette": palette or ["#0F172A", "#F8FAFC", "#F59E0B"],
            "splitToning": color_dna.get("split_toning") or {},
        },
        "motion": {
            "dominantCameraMove": motion_summary.get("dominant_camera_move", "static"),
            "dominantRigFeel": motion_summary.get("dominant_rig_feel", "gimbal"),
            "handheldJitterHz": motion_summary.get("median_handheld_jitter_hz", 0.0),
            "handheldJitterRms": motion_summary.get("median_handheld_jitter_rms", 0.0),
            "springConfig": {"stiffness": stiffness, "damping": damping, "mass": 0.9},
            "cubicBezier": [0.22, 1.0, 0.36, 1.0] if "punchy" in pacing else [0.42, 0.0, 0.2, 1.0],
        },
        "editing": {
            "pacingProfile": pacing,
            "medianShotSeconds": rhythm_metrics.get("median_shot_length_s", 2.0),
            "hookAvgShotSeconds": rhythm_metrics.get("hook_avg_shot_s", 1.2),
            "cutsPerMinute": rhythm_metrics.get("cuts_per_minute", 25.0),
        },
        "captions": {
            "present": bool(typography.get("captions_present")),
            "primaryColor": cap.get("primary_color_hex", "#FFFFFF"),
            "highlightColor": cap.get("highlight_color_hex", "#FACC15"),
            "positionZone": cap.get("position_zone", "lower_third"),
            "fontArchetype": cap.get("font_archetype", "bold_geometric_sans"),
            "caseStyle": cap.get("case_style", "UPPERCASE"),
        },
        "audio": {
            "targetLufs": (audio_dna.get("loudness") or {}).get("integrated_lufs", -14.0),
            "bpm": audio_dna.get("bpm_estimate", 110.0),
        },
        "lighting": {
            "style": lighting_dna.get("lighting_style"),
            "keySide": (lighting_dna.get("key_light") or {}).get("side"),
            "keyAzimuthDeg": (lighting_dna.get("key_light") or {}).get("azimuth_deg", 0.0),
            "contrastRatio": (lighting_dna.get("fill_light") or {}).get("contrast_ratio", "2:1"),
        },
    }

    ts_src = (
        f"// Auto-generated by gemini-video-dna v{__version__} — Drop directly into Remotion or HyperFrames\n"
        f"export const VIDEO_STYLE_DNA = {json.dumps(ts_obj, indent=2)} as const;\n\n"
        "export type VideoStyleDNA = typeof VIDEO_STYLE_DNA;\n"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(ts_src, encoding="utf-8")
    return out_path


def build_nle_export_pack(
    *,
    vault_dir: Path,
    style_slug: str,
    codename: str,
    meta: dict[str, Any],
    color_dna: dict[str, Any],
    lighting_dna: dict[str, Any],
    motion_summary: dict[str, Any],
    rhythm_metrics: dict[str, Any],
    typography: dict[str, Any],
    audio_dna: dict[str, Any],
    shots: list[dict[str, Any]],
) -> dict[str, str]:
    """Generate all Pro NLE & Remotion/HyperFrames export files inside ``<vault>/nle/``."""
    nle_dir = Path(vault_dir) / "nle"
    nle_dir.mkdir(parents=True, exist_ok=True)
    fps = float(meta.get("fps") or 24.0)

    edl_p = export_cmx3600_edl(title=codename, shots=shots, fps=fps, out_path=nle_dir / "timeline.edl")
    fcpxml_p = export_fcpxml_template(
        title=codename, meta=meta, shots=shots, audio_dna=audio_dna, out_path=nle_dir / "timeline.fcpxml"
    )
    resolve_p = export_davinci_resolve_recipe(
        title=codename, color_dna=color_dna, lighting_dna=lighting_dna, audio_dna=audio_dna, out_path=nle_dir / "davinci_resolve_recipe.json"
    )
    remotion_p = export_remotion_style_ts(
        style_slug=style_slug,
        codename=codename,
        meta=meta,
        color_dna=color_dna,
        lighting_dna=lighting_dna,
        motion_summary=motion_summary,
        rhythm_metrics=rhythm_metrics,
        typography=typography,
        audio_dna=audio_dna,
        out_path=nle_dir / "remotion_style.ts",
    )
    return {
        "edl": str(edl_p),
        "fcpxml": str(fcpxml_p),
        "davinci_resolve": str(resolve_p),
        "remotion_ts": str(remotion_p),
    }


def export_style_pack(
    vault_dir: str | Path,
    out_zip: str | Path | None = None,
    *,
    creator_name: str = "",
    license_label: str = "Commercial Creator License",
) -> dict[str, Any]:
    """Package a verified Style Vault into a portable, sellable ``.stylevault.zip`` Creator Product Bundle."""
    from .doctor import verify_vault

    vault = Path(vault_dir).expanduser().resolve()
    ver = verify_vault(vault)
    if not ver["valid"]:
        raise RuntimeError(f"Cannot export unverified Style Vault ({ver['passed']}/{ver['total']} checks): {ver['checks']}")

    manifest = json.loads((vault / "manifest.json").read_text(encoding="utf-8"))
    slug = manifest.get("style_slug", vault.name)
    zip_path = (
        Path(out_zip).expanduser().resolve()
        if out_zip
        else (vault.parent / f"{slug}.stylevault.zip").resolve()
    )
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    pack_info = {
        "format": "gemini-video-dna/style-pack/v2",
        "engine_version": __version__,
        "exported_utc": datetime.now(timezone.utc).isoformat(),
        "style_slug": slug,
        "codename": manifest.get("codename"),
        "creator_name": creator_name or "Studio Creator",
        "license": license_label,
        "proof_verified": bool(manifest.get("proof_verified", False)),
        "proof_score": manifest.get("proof_score"),
        "personalized": bool(manifest.get("personalized", False)),
        "includes": [
            "33x33x33 .cube 3D LUT (DaVinci Resolve, Premiere, Final Cut, CapCut, FFmpeg)",
            "CMX 3600 EDL + FCPXML v1.10 Timeline Blueprint",
            "Remotion & HyperFrames TypeScript Theme (nle/remotion_style.ts)",
            "Universal AI Agent SKILL.md (Antigravity, Codex, Claude Code, OpenCode, Cursor)",
            "FFmpeg Grading Chain + ASS Subtitles + CSS Tokens + Lighting Rig SVG + HTML Studio Report",
        ],
    }

    file_count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("pack_info.json", json.dumps(pack_info, indent=2, ensure_ascii=False) + "\n")
        for p in sorted(vault.rglob("*")):
            if p.is_file():
                rel = p.relative_to(vault).as_posix()
                zf.write(p, arcname=f"vault/{rel}")
                file_count += 1

    return {
        "pack_path": str(zip_path),
        "bytes": zip_path.stat().st_size,
        "files_packed": file_count,
        "style_slug": slug,
        "proof_verified": pack_info["proof_verified"],
        "proof_score": pack_info["proof_score"],
    }


def import_style_pack(
    pack_zip: str | Path,
    dest_dir: str | Path,
) -> dict[str, Any]:
    """Safely extract (zip-slip guarded) and verify a ``.stylevault.zip`` Creator Product Bundle."""
    from .doctor import verify_vault

    zp = Path(pack_zip).expanduser().resolve()
    if not zp.is_file():
        raise FileNotFoundError(f"Style Pack archive not found: {zp}")
    dest = Path(dest_dir).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)

    pack_info: dict[str, Any] = {}
    with zipfile.ZipFile(zp, "r") as zf:
        for member in zf.infolist():
            name = member.filename
            if name == "pack_info.json":
                pack_info = json.loads(zf.read(member).decode("utf-8"))
                continue
            if not name.startswith("vault/") or member.is_dir():
                continue
            rel = name[len("vault/") :]
            target = (dest / rel).resolve()
            # Prevent zip-slip path traversal
            if not str(target).startswith(str(dest)):
                raise ValueError(f"Unsafe path in Style Pack archive: {name!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(member))

    ver = verify_vault(dest)
    if not ver["valid"]:
        raise RuntimeError(f"Imported Style Pack failed integrity check ({ver['passed']}/{ver['total']}): {ver['checks']}")

    return {
        "vault_dir": str(dest),
        "verified": True,
        "checks_passed": ver["passed"],
        "pack_info": pack_info,
    }
