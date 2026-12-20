"""End-to-end Gemini 4 Video Reverse-Engineering & New-Topic Direction Pipeline."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from .audio_dna import analyze_audio_dna
from .color_science import analyze_color_science, detect_active_frame_crop
from .gemini4_client import Gemini4Client, MediaAttachment, is_configured
from .lighting import analyze_lighting_rig
from .models import GEMINI_OMNI_MODEL, get_tier_routing
from .motion_physics import analyze_all_shots_motion, summarize_video_motion
from .personalize import StyleOverrides, apply_personalization, prompt_interactive_personalization
from .probe import extract_clip, extract_motion_strip, probe_video
from .prompts import (
    GLOBAL_DIRECTOR_PROMPT,
    NEW_TOPIC_DIRECTOR_PROMPT,
    SHOT_DEEP_DIVE_PROMPT,
    SYNTHESIS_BIBLE_PROMPT,
    SYSTEM_INSTRUCTION_FORENSICS,
)
from .providers import create_multimodal_client, resolve_provider
from .shots import detect_shots, extract_shot_keyframes, render_master_storyboard
from .typography import detect_caption_and_overlay_dna
from .vault import build_style_vault, install_vault_skill, slugify


def _resolve_active_client(
    *,
    provider: str = "auto",
    offline: bool = False,
    base_url: str | None = None,
    local_video_read: bool = False,
) -> tuple[str | None, Any | None]:
    """Resolve and construct the active multimodal client (Gemini 4, GPT-6.3 Astra, Claude 5.5, or OpenAI-compatible)."""
    if offline:
        return None, None
    req = (provider or "auto").strip().lower()
    # Preserve direct Gemini4Client hook when Gemini is chosen or auto-selected
    if req == "gemini" or (req == "auto" and is_configured()):
        if is_configured():
            return "gemini", Gemini4Client()
        return None, None
    resolved = resolve_provider(req)
    if not resolved and req == "openai-compatible" and base_url:
        resolved = "openai-compatible"
    if not resolved:
        return None, None
    return create_multimodal_client(resolved, base_url=base_url, local_video_read=local_video_read)


def _offline_director_fallback(
    *,
    style_slug: str,
    meta: dict[str, Any],
    color_dna: dict[str, Any],
    lighting_dna: dict[str, Any],
    motion_summary: dict[str, Any],
    rhythm: dict[str, Any],
    audio_dna: dict[str, Any],
) -> dict[str, Any]:
    """Deterministic Director DNA synthesized when running in --offline mode (zero API keys)."""
    codename = f"{color_dna['grade_archetype'].replace('_', ' ').title()} · {rhythm['pacing_profile'].replace('_', ' ').title()}"
    key_l = lighting_dna.get("key_light") or {}
    fill_l = lighting_dna.get("fill_light") or {}
    loud = audio_dna.get("loudness") or {}
    bsync = audio_dna.get("beat_sync") or {}

    return {
        "style_codename": codename,
        "style_name": codename,
        "one_line_dna": (
            f"{color_dna['grade_archetype']} grade (~{color_dna['estimated_kelvin']}K) with "
            f"{lighting_dna['lighting_style']} ({fill_l.get('contrast_ratio')} ratio), "
            f"{motion_summary.get('dominant_rig_feel')} camera physics, and {rhythm['pacing_profile']} "
            f"cuts ({rhythm['median_shot_length_s']}s median)."
        ),
        "style_summary": (
            "Extracted via local pixel, optical-flow, lighting, and audio forensics. "
            "Set GEMINI_API_KEY (Gemini 4), OPENAI_API_KEY (GPT-6.3 Astra), ANTHROPIC_API_KEY (Claude 5.5), "
            "or OPENAI_COMPAT_BASE_URL and re-run without --offline to enrich with native multimodal video/audio reasoning."
        ),
        "director_persona": f"Precision technical director maintaining exact {style_slug} color, lighting, motion, and pacing metrics.",
        "production_verdict": {
            "primary_medium": motion_summary.get("deterministic_production_prior", "unknown"),
            "confidence": 0.65,
            "evidence": [
                f"flat_vector_ratio={motion_summary.get('median_flat_vector_ratio')}",
                f"dup_frame_ratio={motion_summary.get('median_dup_frame_ratio')}",
                f"parallax_score={motion_summary.get('median_parallax_score')}",
                *(meta.get("aigc_signals") or ["no_container_aigc_tags"]),
            ],
            "likely_toolchain": ["Set GEMINI_API_KEY, OPENAI_API_KEY (GPT-6.3 Astra), or ANTHROPIC_API_KEY for multimodal visual verification"],
        },
        "signature_pillars": [
            {
                "pillar": "Color",
                "measured_spec": f"{color_dna['grade_archetype']} · ~{color_dna['estimated_kelvin']}K · sat={color_dna['saturation_mean']} · contrast={color_dna['contrast_std']}",
                "creative_rule": "Apply dna/grade.cube via prompts/ffmpeg_grade_chain.sh to every rendered clip.",
            },
            {
                "pillar": "Lighting",
                "measured_spec": f"{lighting_dna['lighting_style']} · key={key_l.get('side')} ({key_l.get('azimuth_deg')}°) · ratio={fill_l.get('contrast_ratio')}",
                "creative_rule": "Match key azimuth, softness, and contrast ratio shown in refs/lighting_rig.svg.",
            },
            {
                "pillar": "Camera",
                "measured_spec": f"move={motion_summary.get('dominant_camera_move')} · rig={motion_summary.get('dominant_rig_feel')} · jitter={motion_summary.get('median_handheld_jitter_hz')}Hz",
                "creative_rule": "Preserve stabilization feel and parallax depth across all new scenes.",
            },
            {
                "pillar": "Editing",
                "measured_spec": f"median={rhythm['median_shot_length_s']}s · hook={rhythm['hook_avg_shot_s']}s · {rhythm['cuts_per_minute']} CPM",
                "creative_rule": "Hold hook cuts tight and match pattern-interrupt cadence throughout the body.",
            },
            {
                "pillar": "Audio",
                "measured_spec": f"{loud.get('integrated_lufs', -14.0)} LUFS · BPM={audio_dna.get('bpm_estimate', 0)} · beat_sync={bsync.get('beat_sync_ratio', 0)*100:.0f}%",
                "creative_rule": "Master audio to the vault's LUFS target and align primary cuts to beat transients.",
            },
        ],
        "master_negative_constraints": [
            "Do not bypass dna/grade.cube color grading or mix mismatched color temperatures unintentionally.",
            "Do not exceed 2x the vault's P90 shot length on routine B-roll shots.",
            "Do not reuse copyrighted footage, likenesses, or audio stems from the source video.",
        ],
    }


def analyze_video(
    video_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    style_name: str | None = None,
    tier: str = "balanced",
    provider: str = "auto",
    model_override: str | None = None,
    base_url: str | None = None,
    local_video_read: bool = False,
    use_agentic_video: bool = True,
    offline: bool = False,
    max_gemini_shots: int = 12,
    install_skill: bool = False,
    global_skill: bool = False,
    overrides: StyleOverrides | None = None,
    interactive: bool = False,
    search_github_repos: bool = False,
) -> dict[str, Any]:
    """Run the complete reverse-engineering pipeline and produce a self-contained Style Vault."""
    vpath = Path(video_path).expanduser().resolve()
    if not vpath.is_file():
        raise FileNotFoundError(f"Input video not found: {vpath}")

    slug = slugify(style_name or vpath.stem)
    vault_dir = Path(output_dir).expanduser().resolve() if output_dir else (Path.cwd() / "styles" / slug).resolve()
    refs_dir = vault_dir / "refs"
    keyframes_dir = refs_dir / "keyframes"
    strips_dir = refs_dir / "motion_strips"
    for d in (vault_dir, refs_dir, keyframes_dir, strips_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Media container & metadata probe
    meta_info = probe_video(vpath)
    meta = meta_info.to_dict()

    # 2. Shot boundary & transition detection + keyframes + master storyboard
    shots, rhythm_metrics = detect_shots(vpath)
    shot_frames_map = extract_shot_keyframes(vpath, shots, keyframes_dir)
    render_master_storyboard(shots, refs_dir / "master_storyboard.jpg")

    # Extract high-FPS transition motion strips for non-trivial cuts (up to 10)
    for s in shots[1:11]:
        strip = extract_motion_strip(vpath, s.start_s, strips_dir / f"cut_{s.index:03d}_strip.jpg")
        if strip:
            s.motion_strip_path = str(strip)

    # Flatten representative frames across all shots for global Color Science & Lighting Rig
    all_frames = [img for flist in shot_frames_map.values() for img in flist]
    if not all_frames:
        raise RuntimeError(f"Could not extract any analyzable frames from {vpath}")

    # 3. Active-frame letterbox detection + Pixel-level Color Science + Optics + 3D Lighting Rig + CV Captions
    active_crop = detect_active_frame_crop(all_frames)
    color_dna = analyze_color_science(all_frames, active_crop=active_crop)
    lighting_dna = analyze_lighting_rig(all_frames, active_crop=active_crop)
    cv_typography = detect_caption_and_overlay_dna(all_frames, active_crop=active_crop)

    # 4. Single-pass Sequential Optical Flow, Camera Trajectory & Handheld Jitter FFT
    shot_motions = analyze_all_shots_motion(vpath, shots, active_crop=active_crop)
    shot_dicts: list[dict[str, Any]] = []
    for s, mot in zip(shots, shot_motions):
        sd = s.to_dict()
        sd["motion"] = mot
        shot_dicts.append(sd)
    motion_summary = summarize_video_motion(shot_motions)

    # 5. Audio DNA (EBU R128 LUFS, BPM, Cut-to-Beat Sync, Spectral Tilt, Waveform Plot)
    audio_dna = analyze_audio_dna(
        vpath,
        rhythm_metrics.get("cut_timestamps_s") or [],
        vault_dir / ".tmp_audio",
        plot_path=refs_dir / "audio_profile.png",
    )
    # Clean temporary folder
    try:
        (vault_dir / ".tmp_audio").rmdir()
    except OSError:
        pass

    # 6. Universal Multimodal Intelligence (Gemini 4 / OpenAI GPT-6.3 Astra / Claude 5.5 / OpenAI-Compatible)
    active_provider, ai_client = _resolve_active_client(
        provider=provider,
        offline=offline,
        base_url=base_url,
        local_video_read=local_video_read,
    )
    use_ai = ai_client is not None and active_provider is not None
    routing = get_tier_routing(tier, provider=active_provider or "gemini", model_override=model_override)

    if use_ai:
        if active_provider == "gemini":
            mode_label = "gemini4_agentic" if use_agentic_video else "gemini4_static"
        elif active_provider == "openai":
            mode_label = "openai_gpt63_astra" if "astra" in routing.global_pass_model.lower() else "openai_multimodal"
        elif active_provider == "anthropic":
            mode_label = "anthropic_claude55"
        else:
            mode_label = "openai_compatible_multimodal"
    else:
        mode_label = "offline_forensics"

    gemini4_info: dict[str, Any] = {
        "provider": active_provider or "offline",
        "mode": mode_label,
        "tier": routing.name if use_ai else "offline",
        "models_used": [],
        "errors": [],
    }

    if use_ai:
        g4 = ai_client
        telemetry_summary = {
            "media": {k: meta[k] for k in ("duration_s", "width", "height", "aspect_ratio", "fps", "aigc_signals")},
            "color_science": {k: color_dna[k] for k in ("grade_archetype", "estimated_kelvin", "saturation_mean", "contrast_std", "black_point_l", "optics_texture")},
            "lighting_rig": lighting_dna,
            "motion_summary": motion_summary,
            "editing_rhythm": {k: rhythm_metrics[k] for k in ("shot_count", "cuts_per_minute", "median_shot_length_s", "hook_avg_shot_s", "pacing_profile", "transition_taxonomy")},
            "audio_dna": {k: audio_dna.get(k) for k in ("has_audio", "loudness", "bpm_estimate", "beat_sync", "spectral_profile")},
        }

        # Pass 1: Global Director & Audio-Visual Pass (Agentic Video Understanding / GPT-6.3 Astra video_read)
        global_pass: dict[str, Any] = {}
        try:
            global_media = [
                MediaAttachment(
                    path=vpath,
                    mime_type="video/mp4",
                    agentic_video=use_agentic_video,
                    video_fps=None if use_agentic_video else 2.0,
                ),
                MediaAttachment(
                    path=refs_dir / "master_storyboard.jpg",
                    mime_type="image/jpeg",
                    resolution=routing.storyboard_resolution,
                ),
            ]
            global_pass = g4.generate_json(
                model=routing.global_pass_model,
                prompt=GLOBAL_DIRECTOR_PROMPT.format(telemetry_json=json.dumps(telemetry_summary, indent=2)),
                media=global_media,
                system_instruction=SYSTEM_INSTRUCTION_FORENSICS,
                thinking_level=routing.global_thinking,
                use_streaming=use_agentic_video,
            )
            gemini4_info["models_used"].append(routing.global_pass_model)
        except Exception as exc:
            gemini4_info["errors"].append(f"global_pass: {exc}")

        # Pass 2: Shot-by-Shot ULTRA_HIGH Hero Frame + Clip Deep Dive
        shot_deep_dives: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix="gvdna-clips-") as tmp_clips:
            for sd in shot_dicts[:max_gemini_shots]:
                idx = sd["index"]
                try:
                    attachments: list[MediaAttachment] = []
                    hero_p = Path(sd["hero_frame_path"])
                    if hero_p.is_file():
                        attachments.append(
                            MediaAttachment(
                                path=hero_p,
                                mime_type="image/jpeg",
                                resolution=routing.hero_frame_resolution,
                            )
                        )
                    sheet_p = Path(sd["contact_sheet_path"])
                    if sheet_p.is_file():
                        attachments.append(
                            MediaAttachment(
                                path=sheet_p,
                                mime_type="image/jpeg",
                                resolution=routing.strip_resolution,
                            )
                        )
                    # Attach actual video clip for shots >= 0.8s so Gemini 4 sees real motion & audio
                    if sd["duration_s"] >= 0.8:
                        clip_p = extract_clip(
                            vpath,
                            sd["start_s"],
                            sd["end_s"],
                            Path(tmp_clips) / f"shot_{idx:03d}.mp4",
                            max_height=480,
                            include_audio=meta_info.has_audio,
                        )
                        attachments.append(
                            MediaAttachment(
                                path=clip_p,
                                mime_type="video/mp4",
                                video_fps=4.0 if sd["duration_s"] <= 6.0 else 2.0,
                            )
                        )
                    if sd.get("motion_strip_path") and Path(sd["motion_strip_path"]).is_file():
                        attachments.append(
                            MediaAttachment(
                                path=Path(sd["motion_strip_path"]),
                                mime_type="image/jpeg",
                                resolution=routing.strip_resolution,
                            )
                        )

                    shot_tel = {
                        "transition_in": sd["transition_in"],
                        "motion": sd["motion"],
                        "mean_luma": sd["mean_luma"],
                    }
                    dive = g4.generate_json(
                        model=routing.shot_pass_model,
                        prompt=SHOT_DEEP_DIVE_PROMPT.format(
                            shot_index=idx,
                            start_s=sd["start_s"],
                            end_s=sd["end_s"],
                            duration_s=sd["duration_s"],
                            shot_telemetry_json=json.dumps(shot_tel, indent=2),
                        ),
                        media=attachments,
                        system_instruction=SYSTEM_INSTRUCTION_FORENSICS,
                        thinking_level=routing.shot_thinking,
                    )
                    sd["gemini4"] = dive
                    shot_deep_dives.append(dive)
                    if routing.shot_pass_model not in gemini4_info["models_used"]:
                        gemini4_info["models_used"].append(routing.shot_pass_model)
                except Exception as exc:
                    gemini4_info["errors"].append(f"shot_{idx:03d}: {exc}")

        # Pass 3: Master Director Style Bible Synthesis & Self-Audit (Gemini 4 Carbon)
        synthesis: dict[str, Any] = {}
        try:
            synthesis = g4.generate_json(
                model=routing.synthesis_model,
                prompt=SYNTHESIS_BIBLE_PROMPT.format(
                    quant_json=json.dumps(telemetry_summary, indent=2),
                    global_json=json.dumps(global_pass, indent=2)[:18000],
                    shots_json=json.dumps(shot_deep_dives, indent=2)[:24000],
                ),
                system_instruction=SYSTEM_INSTRUCTION_FORENSICS,
                thinking_level=routing.synthesis_thinking,
            )
            if routing.synthesis_model not in gemini4_info["models_used"]:
                gemini4_info["models_used"].append(routing.synthesis_model)
        except Exception as exc:
            gemini4_info["errors"].append(f"synthesis_pass: {exc}")

        director_dna = {**global_pass, **synthesis}
        if not director_dna:
            director_dna = _offline_director_fallback(
                style_slug=slug,
                meta=meta,
                color_dna=color_dna,
                lighting_dna=lighting_dna,
                motion_summary=motion_summary,
                rhythm=rhythm_metrics,
                audio_dna=audio_dna,
            )
    else:
        director_dna = _offline_director_fallback(
            style_slug=slug,
            meta=meta,
            color_dna=color_dna,
            lighting_dna=lighting_dna,
            motion_summary=motion_summary,
            rhythm=rhythm_metrics,
            audio_dna=audio_dna,
        )

    if not director_dna.get("typography_and_packaging"):
        director_dna["typography_and_packaging"] = cv_typography
    elif not (director_dna["typography_and_packaging"] or {}).get("captions_present") and cv_typography.get("captions_present"):
        director_dna["typography_and_packaging"] = cv_typography

    # 7. Snapshot untouched exact base DNA, then optionally personalize before building Vault & Skill
    base_snapshot = {
        "color_dna": color_dna,
        "lighting_dna": lighting_dna,
        "motion_summary": motion_summary,
        "rhythm_metrics": rhythm_metrics,
        "director_dna": director_dna,
    }
    chosen_overrides = overrides
    if interactive and chosen_overrides is None:
        chosen_overrides = prompt_interactive_personalization(
            color_dna=color_dna,
            lighting_dna=lighting_dna,
            motion_summary=motion_summary,
            rhythm_metrics=rhythm_metrics,
        )

    final_color, final_lighting, final_motion, final_rhythm, final_director, pers_record = apply_personalization(
        color_dna=color_dna,
        lighting_dna=lighting_dna,
        motion_summary=motion_summary,
        rhythm_metrics=rhythm_metrics,
        director_dna=director_dna,
        overrides=chosen_overrides,
    )

    # 8. Build complete self-contained Style Vault
    manifest = build_style_vault(
        vault_dir=vault_dir,
        style_slug=slug,
        meta=meta,
        color_dna=final_color,
        lighting_dna=final_lighting,
        motion_summary=final_motion,
        rhythm_metrics=final_rhythm,
        audio_dna=audio_dna,
        director_dna=final_director,
        shots=shot_dicts,
        gemini4_info=gemini4_info,
        personalization=pers_record,
        base_dna_snapshot=base_snapshot,
        search_github_repos=search_github_repos,
    )

    installed_skill_path = ""
    if install_skill:
        installed_skill_path = str(install_vault_skill(vault_dir, global_install=global_skill))

    return {
        "vault_dir": str(vault_dir),
        "style_slug": slug,
        "codename": manifest["codename"],
        "shot_count": len(shot_dicts),
        "file_count": manifest["file_count"],
        "gemini4_info": gemini4_info,
        "personalization": pers_record,
        "installed_skill_path": installed_skill_path,
    }


def personalize_vault(
    vault_dir: str | Path,
    *,
    overrides: StyleOverrides | None = None,
    interactive: bool = False,
    reset_to_exact: bool = False,
    reinstall_skill: bool = False,
    global_skill: bool = False,
) -> dict[str, Any]:
    """Apply personal color/trait overrides (or reset to 100% exact base DNA) on an existing Style Vault."""
    vault = Path(vault_dir).expanduser().resolve()
    manifest_p = vault / "manifest.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Not a valid Style Vault (missing manifest.json): {vault}")

    old_manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    slug = old_manifest.get("style_slug", vault.name)
    forensics = json.loads((vault / "dna" / "production_forensics.json").read_text(encoding="utf-8"))
    meta = forensics.get("media_metadata") or {}
    gemini4_info = forensics.get("gemini4_run") or old_manifest.get("gemini4_info") or {"mode": "offline", "tier": "offline"}
    audio_dna = json.loads((vault / "dna" / "audio_dna.json").read_text(encoding="utf-8"))
    shots_data = json.loads((vault / "dna" / "shots.json").read_text(encoding="utf-8"))
    shots = shots_data.get("shots") or []

    snap_p = vault / "dna" / "base_dna_snapshot.json"
    if snap_p.is_file():
        base_snapshot = json.loads(snap_p.read_text(encoding="utf-8"))
    else:
        lc = json.loads((vault / "dna" / "lighting_camera.json").read_text(encoding="utf-8"))
        base_snapshot = {
            "color_dna": json.loads((vault / "dna" / "color_grade.json").read_text(encoding="utf-8")),
            "lighting_dna": lc.get("lighting") or {},
            "motion_summary": lc.get("motion") or {},
            "rhythm_metrics": json.loads((vault / "dna" / "editing_rhythm.json").read_text(encoding="utf-8")),
            "director_dna": json.loads((vault / "dna" / "director_dna.json").read_text(encoding="utf-8")),
        }

    chosen_overrides = None if reset_to_exact else overrides
    if interactive and not reset_to_exact and chosen_overrides is None:
        chosen_overrides = prompt_interactive_personalization(
            color_dna=base_snapshot["color_dna"],
            lighting_dna=base_snapshot["lighting_dna"],
            motion_summary=base_snapshot["motion_summary"],
            rhythm_metrics=base_snapshot["rhythm_metrics"],
        )

    final_color, final_lighting, final_motion, final_rhythm, final_director, pers_record = apply_personalization(
        color_dna=base_snapshot["color_dna"],
        lighting_dna=base_snapshot["lighting_dna"],
        motion_summary=base_snapshot["motion_summary"],
        rhythm_metrics=base_snapshot["rhythm_metrics"],
        director_dna=base_snapshot["director_dna"],
        overrides=chosen_overrides,
    )

    manifest = build_style_vault(
        vault_dir=vault,
        style_slug=slug,
        meta=meta,
        color_dna=final_color,
        lighting_dna=final_lighting,
        motion_summary=final_motion,
        rhythm_metrics=final_rhythm,
        audio_dna=audio_dna,
        director_dna=final_director,
        shots=shots,
        gemini4_info=gemini4_info,
        personalization=pers_record,
        base_dna_snapshot=base_snapshot,
    )

    installed_skill_path = ""
    if reinstall_skill:
        installed_skill_path = str(install_vault_skill(vault, global_install=global_skill))

    return {
        "vault_dir": str(vault),
        "style_slug": slug,
        "codename": manifest["codename"],
        "file_count": manifest["file_count"],
        "personalization": pers_record,
        "installed_skill_path": installed_skill_path,
    }


def direct_new_video(
    vault_dir: str | Path,
    *,
    topic: str,
    duration_s: float = 45.0,
    aspect_ratio: str | None = None,
    notes: str = "",
    output_dir: str | Path | None = None,
    tier: str = "balanced",
    provider: str = "auto",
    model_override: str | None = None,
    base_url: str | None = None,
    offline: bool = False,
) -> dict[str, Any]:
    """Read an entire Style Vault folder and direct a brand-new video on a new topic in that exact style."""
    vault = Path(vault_dir).expanduser().resolve()
    manifest_p = vault / "manifest.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Not a valid Style Vault (missing manifest.json): {vault}")

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    slug = manifest.get("style_slug", vault.name)
    director_dna = json.loads((vault / "dna" / "director_dna.json").read_text(encoding="utf-8"))
    color_dna = json.loads((vault / "dna" / "color_grade.json").read_text(encoding="utf-8"))
    pers_p = vault / "dna" / "personalization.json"
    personalization = json.loads(pers_p.read_text(encoding="utf-8")) if pers_p.is_file() else {"personalized": False}
    tc_p = vault / "dna" / "toolchain_repos.json"
    toolchain_repos = json.loads(tc_p.read_text(encoding="utf-8")) if tc_p.is_file() else {}
    lighting_cam = json.loads((vault / "dna" / "lighting_camera.json").read_text(encoding="utf-8"))
    rhythm = json.loads((vault / "dna" / "editing_rhythm.json").read_text(encoding="utf-8"))
    audio_dna = json.loads((vault / "dna" / "audio_dna.json").read_text(encoding="utf-8"))
    typography = json.loads((vault / "dna" / "typography_hud.json").read_text(encoding="utf-8"))
    forensics = json.loads((vault / "dna" / "production_forensics.json").read_text(encoding="utf-8"))
    meta = forensics.get("media_metadata") or {}

    target_aspect = aspect_ratio or meta.get("aspect_ratio") or "9:16"
    out_dir = Path(output_dir).expanduser().resolve() if output_dir else (Path.cwd() / "out" / f"{slug}_{slugify(topic)[:24]}").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    vault_bundle = {
        "style_slug": slug,
        "codename": manifest.get("codename"),
        "personalization": personalization,
        "toolchain_repos": toolchain_repos,
        "director_dna": director_dna,
        "color_grade": color_dna,
        "lighting_camera": lighting_cam,
        "editing_rhythm": rhythm,
        "typography_hud": typography,
        "audio_dna": audio_dna,
    }

    active_provider, ai_client = _resolve_active_client(provider=provider, offline=offline, base_url=base_url)
    if ai_client is not None and active_provider is not None:
        routing = get_tier_routing(tier, provider=active_provider, model_override=model_override)
        hero_imgs = sorted((vault / "refs" / "keyframes").glob("shot_*_hero.jpg"))[:6]
        attachments = [
            MediaAttachment(path=p, mime_type="image/jpeg", resolution=routing.strip_resolution)
            for p in hero_imgs
        ]
        plan = ai_client.generate_json(
            model=routing.director_model,
            prompt=NEW_TOPIC_DIRECTOR_PROMPT.format(
                style_vault_json=json.dumps(vault_bundle, indent=2)[:32000],
                topic=topic,
                duration_s=duration_s,
                aspect_ratio=target_aspect,
                notes=notes or "None",
                style_slug=slug,
            ),
            media=attachments,
            system_instruction=SYSTEM_INSTRUCTION_FORENSICS,
            thinking_level=routing.director_thinking,
            max_output_tokens=24576,
        )
        plan.setdefault("directed_by_provider", active_provider)
        plan.setdefault("directed_by_model", routing.director_model)
    else:
        # Offline deterministic blueprint generator respecting exact vault rhythm, lighting, and color DNA
        med_shot = max(1.0, float(rhythm.get("median_shot_length_s") or 2.5))
        hook_shot = max(0.8, float(rhythm.get("hook_avg_shot_s") or min(1.8, med_shot)))
        n_shots = max(3, min(24, int(round(duration_s / med_shot))))
        roles = ["hook", "setup", "escalation", "proof", "twist", "climax", "cta"]
        lighting = lighting_cam.get("lighting") or {}
        motion = lighting_cam.get("motion") or {}
        shots_plan = []
        t = 0.0
        for i in range(1, n_shots + 1):
            sdur = hook_shot if i <= 2 else med_shot
            if i == n_shots:
                sdur = max(1.0, round(duration_s - t, 2))
            else:
                sdur = round(min(sdur, max(0.8, duration_s - t)), 2)
            role = roles[0] if i == 1 else (roles[-1] if i == n_shots else roles[min(len(roles) - 2, 1 + (i - 2) % (len(roles) - 2))])
            shots_plan.append(
                {
                    "shot_index": i,
                    "start_s": round(t, 2),
                    "end_s": round(t + sdur, 2),
                    "duration_s": sdur,
                    "narrative_role": role,
                    "production_route": "gemini_omni",
                    "transition_in": "hard_cut" if i > 1 else "start",
                    "framing_and_lens": (lighting.get("optics_depth") or {}).get("dof_character", "cinematic framing"),
                    "camera_move": f"{motion.get('dominant_camera_move', 'static')} ({motion.get('dominant_rig_feel', 'gimbal')})",
                    "lighting_setup": f"{lighting.get('lighting_style')} ({(lighting.get('fill_light') or {}).get('contrast_ratio', '2:1')} ratio, ~{(lighting.get('key_light') or {}).get('kelvin_est', 5200)}K)",
                    "voiceover_line": f"[{role.upper()}] Narrative beat {i} about {topic}",
                    "on_screen_caption": f"{topic.upper()} — BEAT {i}",
                    "sfx_cue": "whoosh_transition" if i > 1 else "hook_impact",
                    "gemini_omni_prompt": (
                        f"Scene {i} ({role}) about {topic}. Style: {color_dna.get('grade_archetype')} color science "
                        f"(~{color_dna.get('estimated_kelvin')}K), {lighting.get('lighting_style')} lighting, "
                        f"camera {motion.get('dominant_camera_move')} with {motion.get('dominant_rig_feel')} stabilization."
                    ),
                }
            )
            t += sdur
            if t >= duration_s - 0.2:
                break

        # Group shots into <= 12s Gemini Omni 1.2 Flash batches
        batches = []
        cur_indices: list[int] = []
        cur_dur = 0.0
        cur_prompts: list[str] = []
        b_num = 1
        for sp in shots_plan:
            if cur_indices and cur_dur + sp["duration_s"] > 12.0:
                batches.append(
                    {
                        "batch_id": f"G{b_num}",
                        "shot_indices": cur_indices,
                        "duration_s": round(cur_dur, 2),
                        "reference_ids": ["STYLE_HERO_1", "STYLE_HERO_2"],
                        "prompt": " ".join(cur_prompts),
                        "conversational_refine_tip": "Match key-light shadow falloff and handheld breathe from vault hero frames.",
                    }
                )
                b_num += 1
                cur_indices, cur_dur, cur_prompts = [], 0.0, []
            cur_indices.append(sp["shot_index"])
            cur_dur += sp["duration_s"]
            cur_prompts.append(f"[Shot {sp['shot_index']} {sp['duration_s']}s] {sp['gemini_omni_prompt']}")
        if cur_indices:
            batches.append(
                {
                    "batch_id": f"G{b_num}",
                    "shot_indices": cur_indices,
                    "duration_s": round(cur_dur, 2),
                    "reference_ids": ["STYLE_HERO_1", "STYLE_HERO_2"],
                    "prompt": " ".join(cur_prompts),
                    "conversational_refine_tip": "Tighten final transition cut onto beat transient.",
                }
            )

        plan = {
            "project_title": f"{topic} ({manifest.get('codename')} Edition)",
            "style_vault_used": slug,
            "vault_path": str(vault),
            "target_video_model": GEMINI_OMNI_MODEL,
            "topic": topic,
            "target_duration_s": duration_s,
            "aspect_ratio": target_aspect,
            "mode": "offline_blueprint",
            "hook_strategy": f"Open with rapid {hook_shot}s visual hook matching {slug} cadence.",
            "shots": shots_plan,
            "gemini_omni_batches": batches,
            "post_production_checklist": [
                f"Grade output with: bash {vault / 'prompts' / 'ffmpeg_grade_chain.sh'} raw.mp4 graded.mp4 {vault / 'dna' / 'captions.ass'}",
                f"Verify fidelity with: video-dna compare {vault} graded.mp4",
            ],
        }

    plan["vault_path"] = str(vault)
    plan_path = out_dir / "production_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "plan_path": str(plan_path),
        "output_dir": str(out_dir),
        "project_title": plan.get("project_title", topic),
        "shot_count": len(plan.get("shots") or []),
        "batch_count": len(plan.get("gemini_omni_batches") or []),
    }
