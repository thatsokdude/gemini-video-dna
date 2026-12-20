"""Quantitative + Gemini 4 Carbon Visual Critic Style Fidelity Comparator."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .audio_dna import analyze_audio_dna
from .color_science import analyze_color_science, detect_active_frame_crop
from .gemini4_client import Gemini4Client, MediaAttachment, is_configured
from .lighting import analyze_lighting_rig
from .models import get_tier_routing
from .motion_physics import analyze_all_shots_motion, summarize_video_motion
from .prompts import STYLE_CRITIC_PROMPT, SYSTEM_INSTRUCTION_FORENSICS
from .shots import detect_shots, extract_shot_keyframes


def _score_diff(delta: float, scale: float) -> float:
    return round(float(100.0 * np.exp(-abs(delta) / max(1e-6, scale))), 1)


def _extract_candidate_dna(video_path: Path, work_dir: Path) -> tuple[dict[str, Any], list[Path]]:
    shots, rhythm = detect_shots(video_path)
    kf_dir = work_dir / "keyframes"
    frames_map = extract_shot_keyframes(video_path, shots, kf_dir)
    all_frames = [img for fl in frames_map.values() for img in fl]
    if not all_frames:
        raise RuntimeError(f"No readable frames extracted from {video_path}")
    active_crop = detect_active_frame_crop(all_frames)
    color_dna = analyze_color_science(all_frames, active_crop=active_crop)
    lighting_dna = analyze_lighting_rig(all_frames, active_crop=active_crop)
    motions = analyze_all_shots_motion(video_path, shots, active_crop=active_crop)
    motion_summary = summarize_video_motion(motions)
    audio_dna = analyze_audio_dna(video_path, rhythm.get("cut_timestamps_s") or [], work_dir / "audio")
    hero_paths = [Path(s.hero_frame_path) for s in shots if s.hero_frame_path and Path(s.hero_frame_path).is_file()]
    return {
        "color": color_dna,
        "lighting": lighting_dna,
        "motion": motion_summary,
        "rhythm": rhythm,
        "audio": audio_dna,
    }, hero_paths


def _load_reference_dna(ref_target: Path, work_dir: Path) -> tuple[dict[str, Any], list[Path]]:
    if ref_target.is_dir() and (ref_target / "manifest.json").is_file():
        color = json.loads((ref_target / "dna" / "color_grade.json").read_text(encoding="utf-8"))
        lc = json.loads((ref_target / "dna" / "lighting_camera.json").read_text(encoding="utf-8"))
        rhythm = json.loads((ref_target / "dna" / "editing_rhythm.json").read_text(encoding="utf-8"))
        audio = json.loads((ref_target / "dna" / "audio_dna.json").read_text(encoding="utf-8"))
        heroes = sorted((ref_target / "refs" / "keyframes").glob("shot_*_hero.jpg"))
        return {
            "color": color,
            "lighting": lc.get("lighting") or {},
            "motion": lc.get("motion") or {},
            "rhythm": rhythm,
            "audio": audio,
        }, heroes
    if ref_target.is_file():
        return _extract_candidate_dna(ref_target, work_dir / "ref")
    raise FileNotFoundError(f"Reference must be a Style Vault directory or video file: {ref_target}")


def compare_style_fidelity(
    reference_vault_or_video: str | Path,
    candidate_video: str | Path,
    *,
    use_vlm: bool = False,
    tier: str = "balanced",
    provider: str = "auto",
    model_override: str | None = None,
    base_url: str | None = None,
) -> dict[str, Any]:
    """Score a candidate video 0-100 against a Style Vault (or reference video) across 5+1 dimensions."""
    from .providers import create_multimodal_client, resolve_provider

    ref_p = Path(reference_vault_or_video).expanduser().resolve()
    cand_p = Path(candidate_video).expanduser().resolve()
    if not cand_p.is_file():
        raise FileNotFoundError(f"Candidate video not found: {cand_p}")

    with tempfile.TemporaryDirectory(prefix="gvdna-cmp-") as tmp:
        tmp_path = Path(tmp)
        ref_dna, ref_heroes = _load_reference_dna(ref_p, tmp_path)
        cand_dna, cand_heroes = _extract_candidate_dna(cand_p, tmp_path / "cand")

        # 1. Color & Optics Match (including 3-zone split-tone shadow/midtone/highlight fidelity)
        rc, cc = ref_dna["color"], cand_dna["color"]
        color_parts = [
            _score_diff(rc.get("estimated_kelvin", 5600) - cc.get("estimated_kelvin", 5600), 1200.0),
            _score_diff(rc.get("saturation_mean", 0.3) - cc.get("saturation_mean", 0.3), 0.20),
            _score_diff(rc.get("contrast_std", 0.22) - cc.get("contrast_std", 0.22), 0.12),
            _score_diff(rc.get("black_point_l", 5.0) - cc.get("black_point_l", 5.0), 12.0),
            _score_diff(
                (rc.get("optics_texture") or {}).get("grain_sigma", 0.0)
                - (cc.get("optics_texture") or {}).get("grain_sigma", 0.0),
                4.0,
            ),
        ]
        # Compare 3-zone LAB split toning when present on both
        for zone_key in ("shadow_lab", "midtone_lab", "highlight_lab"):
            rz, cz = rc.get(zone_key), cc.get(zone_key)
            if isinstance(rz, dict) and isinstance(cz, dict):
                da = float(rz.get("a", 0.0)) - float(cz.get("a", 0.0))
                db = float(rz.get("b", 0.0)) - float(cz.get("b", 0.0))
                color_parts.append(_score_diff(float(np.hypot(da, db)), 20.0))
        color_score = round(float(np.mean(color_parts)), 1)

        # 2. Lighting Rig Match
        rl, cl = ref_dna["lighting"], cand_dna["lighting"]
        rk, ck = rl.get("key_light") or {}, cl.get("key_light") or {}
        rf, cf = rl.get("fill_light") or {}, cl.get("fill_light") or {}
        ro, co = rl.get("optics_depth") or {}, cl.get("optics_depth") or {}
        lighting_parts = [
            _score_diff(rf.get("contrast_stops", 1.0) - cf.get("contrast_stops", 1.0), 1.4),
            _score_diff(rk.get("azimuth_deg", 0.0) - ck.get("azimuth_deg", 0.0), 55.0),
            _score_diff(rk.get("kelvin_est", 5500) - ck.get("kelvin_est", 5500), 1400.0),
            _score_diff(ro.get("bg_blur_ratio", 0.8) - co.get("bg_blur_ratio", 0.8), 0.45),
        ]
        lighting_score = round(float(np.mean(lighting_parts)), 1)

        # 3. Editing Rhythm & Pacing Match
        rr, cr = ref_dna["rhythm"], cand_dna["rhythm"]
        rhythm_parts = [
            _score_diff(rr.get("median_shot_length_s", 2.0) - cr.get("median_shot_length_s", 2.0), 2.5),
            _score_diff(rr.get("cuts_per_minute", 20.0) - cr.get("cuts_per_minute", 20.0), 22.0),
            _score_diff(rr.get("hook_avg_shot_s", 1.5) - cr.get("hook_avg_shot_s", 1.5), 2.0),
        ]
        rhythm_score = round(float(np.mean(rhythm_parts)), 1)

        # 4. Camera & Motion Physics Match
        rm, cm = ref_dna["motion"], cand_dna["motion"]
        motion_parts = [
            _score_diff(rm.get("median_motion_energy", 0.5) - cm.get("median_motion_energy", 0.5), 1.8),
            _score_diff(rm.get("median_handheld_jitter_rms", 0.2) - cm.get("median_handheld_jitter_rms", 0.2), 0.9),
            _score_diff(rm.get("median_parallax_score", 0.4) - cm.get("median_parallax_score", 0.4), 0.45),
        ]
        motion_score = round(float(np.mean(motion_parts)), 1)

        # 5. Audio DNA Match
        ra, ca = ref_dna["audio"], cand_dna["audio"]
        if ra.get("has_audio") and ca.get("has_audio"):
            audio_parts = [
                _score_diff(
                    (ra.get("loudness") or {}).get("integrated_lufs", -14.0)
                    - (ca.get("loudness") or {}).get("integrated_lufs", -14.0),
                    6.0,
                ),
                _score_diff(ra.get("bpm_estimate", 110.0) - ca.get("bpm_estimate", 110.0), 35.0),
                _score_diff(
                    (ra.get("beat_sync") or {}).get("beat_sync_ratio", 0.0)
                    - (ca.get("beat_sync") or {}).get("beat_sync_ratio", 0.0),
                    0.45,
                ),
            ]
            audio_score = round(float(np.mean(audio_parts)), 1)
        elif not ra.get("has_audio") and not ca.get("has_audio"):
            audio_score = 100.0
        else:
            audio_score = 35.0

        # Actionable deltas
        deltas: list[str] = []
        kelvin_diff = cc.get("estimated_kelvin", 5600) - rc.get("estimated_kelvin", 5600)
        if abs(kelvin_diff) > 550:
            deltas.append(
                f"Color temperature shifted by {kelvin_diff:+d}K (candidate ~{cc.get('estimated_kelvin')}K vs ref ~{rc.get('estimated_kelvin')}K) — apply vault dna/grade.cube."
            )
        sat_diff = cc.get("saturation_mean", 0.3) - rc.get("saturation_mean", 0.3)
        if abs(sat_diff) > 0.09:
            deltas.append(
                f"Saturation delta {sat_diff:+.2f} (candidate {cc.get('saturation_mean'):.2f} vs ref {rc.get('saturation_mean'):.2f})."
            )
        if abs(cr.get("median_shot_length_s", 2.0) - rr.get("median_shot_length_s", 2.0)) > 1.2:
            deltas.append(
                f"Pacing drift: candidate median shot {cr.get('median_shot_length_s')}s vs reference {rr.get('median_shot_length_s')}s."
            )
        if ra.get("has_audio") and ca.get("has_audio"):
            lufs_diff = (ca.get("loudness") or {}).get("integrated_lufs", -14.0) - (ra.get("loudness") or {}).get("integrated_lufs", -14.0)
            if abs(lufs_diff) > 2.5:
                deltas.append(
                    f"Loudness offset {lufs_diff:+.1f} LUFS — master to {(ra.get('loudness') or {}).get('integrated_lufs', -14.0):.1f} LUFS."
                )

        quant_overall = round(
            0.28 * color_score + 0.22 * lighting_score + 0.20 * rhythm_score + 0.15 * motion_score + 0.15 * audio_score,
            1,
        )

        # Optional Pass 5: Universal Multimodal Visual Style Critic (Gemini 4 / GPT-6.3 Astra / Claude 5.5)
        vlm_critic: dict[str, Any] | None = None
        final_score = quant_overall
        if use_vlm and ref_heroes and cand_heroes:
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
                attachments = [
                    MediaAttachment(path=p, mime_type="image/jpeg", resolution=routing.strip_resolution)
                    for p in ref_heroes[:3] + cand_heroes[:3]
                ]
                cmp_payload = {
                    "quantitative_overall": quant_overall,
                    "scores": {
                        "color": color_score,
                        "lighting": lighting_score,
                        "rhythm": rhythm_score,
                        "motion": motion_score,
                        "audio": audio_score,
                    },
                    "deltas": deltas,
                }
                vlm_critic = critic_client.generate_json(
                    model=routing.critic_model,
                    prompt=STYLE_CRITIC_PROMPT.format(compare_json=json.dumps(cmp_payload, indent=2)),
                    media=attachments,
                    system_instruction=SYSTEM_INSTRUCTION_FORENSICS,
                    thinking_level=routing.critic_thinking,
                )
                if isinstance(vlm_critic.get("visual_style_match_score"), (int, float)):
                    final_score = round(0.60 * quant_overall + 0.40 * float(vlm_critic["visual_style_match_score"]), 1)

        verdict = (
            "EXACT_STYLE_MATCH"
            if final_score >= 88
            else "STRONG_MATCH"
            if final_score >= 75
            else "PARTIAL_MATCH"
            if final_score >= 58
            else "STYLE_DRIFT"
        )

        return {
            "overall_fidelity_score": final_score,
            "verdict": verdict,
            "quantitative_overall": quant_overall,
            "dimension_scores": {
                "color_and_optics": color_score,
                "lighting_rig": lighting_score,
                "editing_rhythm": rhythm_score,
                "camera_and_motion": motion_score,
                "audio_dna": audio_score,
            },
            "actionable_deltas": deltas,
            "gemini4_visual_critic": vlm_critic,
        }
