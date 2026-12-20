"""Comprehensive end-to-end & unit test suite for gemini-video-dna."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from video_dna.cli import main as cli_main
from video_dna.compare import compare_style_fidelity
from video_dna.doctor import run_doctor, verify_vault
from video_dna.gemini4_client import Gemini4Client, parse_json_response
from video_dna.models import (
    GEMINI4_MODELS,
    clamp_thinking_level,
    get_tier_routing,
    validate_gemini4_model,
)
from video_dna.pipeline import analyze_video, direct_new_video


def _synthesize_test_video(
    out_mp4: Path,
    *,
    width: int = 320,
    height: int = 180,
    fps: int = 24,
    palette_mode: str = "warm_cinema",
    shot_durations: tuple[float, ...] = (1.5, 1.5, 1.5),
) -> Path:
    """Create a real multi-shot H.264 MP4 with distinct lighting gradients, camera pan/zoom, cuts, and rhythmic audio."""
    raw_avi = out_mp4.with_suffix(".avi")
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(raw_avi), fourcc, float(fps), (width, height))
    assert writer.isOpened(), "Failed to open VideoWriter"

    total_frames = 0
    for s_idx, dur in enumerate(shot_durations):
        n_frames = max(6, int(round(dur * fps)))
        for fi in range(n_frames):
            t = fi / max(1, n_frames - 1)
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

            if palette_mode == "warm_cinema":
                # Distinct scene colors per shot + directional key light from left
                light_grad = np.clip(1.15 - (xx / width) * 0.75, 0.25, 1.15)
                if s_idx % 3 == 0:
                    b, g, r = 55, 105, 185
                elif s_idx % 3 == 1:
                    b, g, r = 95, 145, 210
                else:
                    b, g, r = 40, 85, 140
                frame[..., 0] = np.clip(b * light_grad, 12, 245)
                frame[..., 1] = np.clip(g * light_grad, 15, 245)
                frame[..., 2] = np.clip(r * light_grad, 20, 248)
                # Moving foreground subject with high sharpness (simulated pan/parallax)
                cx = int(width * (0.25 + 0.45 * t))
                cy = int(height * (0.45 + 0.08 * math.sin(fi * 0.5)))
                cv2.circle(frame, (cx, cy), 26, (60, 170, 240), -1)
                cv2.rectangle(frame, (cx - 12, cy - 12), (cx + 12, cy + 12), (240, 235, 220), 2)
            else:
                # Radically different cool/high-key monochrome-ish look for contrast tests
                frame[..., 0] = 220
                frame[..., 1] = 215
                frame[..., 2] = 195
                cv2.rectangle(frame, (40, 30), (width - 40, height - 30), (140, 140, 160), -1)

            writer.write(frame)
            total_frames += 1
    writer.release()

    total_dur = total_frames / float(fps)
    # Mux with synthetic rhythmic 120 BPM pulsed sine audio via FFmpeg
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-i",
            str(raw_avi),
            "-f",
            "lavfi",
            "-i",
            f"aevalsrc='0.35*sin(2*PI*220*t)*(0.3+0.7*pow(sin(2*PI*1.0*t),8))':d={total_dur:.3f}:s=22050",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(out_mp4),
        ],
        check=True,
    )
    raw_avi.unlink(missing_ok=True)
    return out_mp4


def test_gemini4_model_validation_and_thinking_clamping():
    for m in ("gemini-4-carbon", "gemini-4-neon", "gemini-4-hydrogen"):
        spec = validate_gemini4_model(m)
        assert spec.supports_agentic_video is True
        assert spec.supports_per_part_resolution is True

    # Deprecated argon & legacy non-Gemini-4 models must be strictly rejected
    with pytest.raises(ValueError, match="deprecated"):
        validate_gemini4_model("gemini-4-argon")
    with pytest.raises(ValueError, match="Active Gemini 4 models"):
        validate_gemini4_model("gemini-2.5-flash")
    with pytest.raises(ValueError, match="Active Gemini 4 models"):
        validate_gemini4_model("gemini-3.7-flash")

    # Carbon supports LOW/MEDIUM/HIGH (XHIGH clamps safely to HIGH); Neon/Hydrogen allow XHIGH
    assert clamp_thinking_level("gemini-4-carbon", "XHIGH") == "HIGH"
    assert clamp_thinking_level("gemini-4-neon", "XHIGH") == "XHIGH"
    assert clamp_thinking_level("gemini-4-hydrogen", "low") == "LOW"

    # Tier routing sanity
    assert get_tier_routing("ultra").global_pass_model == "gemini-4-carbon"
    assert get_tier_routing("balanced").synthesis_model == "gemini-4-carbon"
    assert get_tier_routing("free").global_pass_model == "gemini-4-hydrogen"


def test_json_response_parser():
    raw = '<think>internal reasoning</think>\n```json\n{"style_name": "Neon Craft", "score": 95}\n```'
    parsed = parse_json_response(raw)
    assert parsed["style_name"] == "Neon Craft"
    assert parsed["score"] == 95


def test_gemini4_client_uses_zero_deprecated_params_and_native_agentic_config(tmp_path: Path):
    """Verify Gemini4Client builds exact Gemini 4 SDK configs without deprecated temperature/top_p/top_k."""
    dummy_img = tmp_path / "hero.jpg"
    cv2.imwrite(str(dummy_img), np.full((64, 64, 3), 128, dtype=np.uint8))

    fake_resp = MagicMock()
    fake_resp.text = '{"ok": true, "style_name": "Test Style"}'
    fake_cand = MagicMock()
    fake_cand.finish_reason = "STOP"
    fake_cand.content.parts = []
    fake_resp.candidates = [fake_cand]

    with patch("video_dna.gemini4_client.genai.Client") as mock_cls:
        mock_sdk = MagicMock()
        mock_sdk.models.generate_content.return_value = fake_resp
        mock_cls.return_value = mock_sdk

        client = Gemini4Client(api_key="fake-test-key")
        from video_dna.gemini4_client import MediaAttachment

        out = client.generate_json(
            model="gemini-4-carbon",
            prompt="Analyze hero frame",
            media=[MediaAttachment(path=dummy_img, mime_type="image/jpeg", resolution="ULTRA_HIGH")],
            thinking_level="HIGH",
        )
        assert out["ok"] is True
        assert out["_gemini4_meta"]["model"] == "gemini-4-carbon"

        call_kwargs = mock_sdk.models.generate_content.call_args.kwargs
        cfg = call_kwargs["config"]
        assert cfg.temperature is None
        assert cfg.top_p is None
        assert cfg.top_k is None
        assert cfg.thinking_config is not None
        assert str(cfg.thinking_config.thinking_level).endswith("HIGH")
        # Confirm per-part ULTRA_HIGH media resolution was set on image part
        sent_part = call_kwargs["contents"][0].parts[0]
        assert str(sent_part.media_resolution.level).endswith("ULTRA_HIGH")


def test_doctor_environment_healthy():
    doc = run_doctor(live_ping=False)
    assert doc["healthy"] is True
    assert set(doc["supported_gemini4_models"]) == set(GEMINI4_MODELS.keys())


def test_end_to_end_pipeline_vault_lut_ffmpeg_direct_and_compare(tmp_path: Path):
    """Full live integration test: synthesize real video -> analyze -> verify 10/10 -> FFmpeg LUT -> direct -> compare."""
    ref_video = _synthesize_test_video(tmp_path / "warm_ref.mp4", palette_mode="warm_cinema")
    diff_video = _synthesize_test_video(tmp_path / "cool_other.mp4", palette_mode="cool_highkey", shot_durations=(4.5,))
    vault_dir = tmp_path / "styles" / "warm-cinema"

    # 1. Reverse-engineer video into Style Vault
    result = analyze_video(
        ref_video,
        output_dir=vault_dir,
        style_name="warm-cinema",
        offline=True,
        install_skill=False,
    )
    assert result["shot_count"] >= 2
    assert result["file_count"] >= 22

    # 2. Run 10-point Forensic Vault Integrity Checkup
    ver = verify_vault(vault_dir)
    assert ver["valid"] is True, f"Vault verification failed: {ver}"
    assert ver["passed"] == ver["total"] == 10

    # 3. Execute the generated FFmpeg 3D .cube LUT grade script on a real video!
    graded_out = tmp_path / "graded_check.mp4"
    subprocess.run(
        [
            "bash",
            str(vault_dir / "prompts" / "ffmpeg_grade_chain.sh"),
            str(ref_video),
            str(graded_out),
        ],
        check=True,
        capture_output=True,
    )
    assert graded_out.is_file() and graded_out.stat().st_size > 1000

    # 4. Direct a brand-new video on a completely new topic using the Style Vault folder
    prod_dir = tmp_path / "new_prod"
    plan_res = direct_new_video(
        vault_dir,
        topic="How espresso extraction pressure creates crema",
        duration_s=30.0,
        output_dir=prod_dir,
        offline=True,
    )
    plan_path = Path(plan_res["plan_path"])
    assert plan_path.is_file()
    plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
    assert len(plan_data["shots"]) >= 3
    assert len(plan_data["gemini_omni_batches"]) >= 1
    assert all(b["duration_s"] <= 15.0 for b in plan_data["gemini_omni_batches"])

    # 5. CLI dry-run of Gemini Omni generation
    rc = cli_main(["generate", str(plan_path), "--dry-run"])
    assert rc == 0

    # 6. Style Fidelity Comparator: reference vs itself >> reference vs radically different video
    self_cmp = compare_style_fidelity(vault_dir, ref_video, use_vlm=False)
    diff_cmp = compare_style_fidelity(vault_dir, diff_video, use_vlm=False)
    assert self_cmp["overall_fidelity_score"] >= 88.0
    assert self_cmp["overall_fidelity_score"] > diff_cmp["overall_fidelity_score"] + 15.0
    assert len(diff_cmp["actionable_deltas"]) >= 1


def test_cli_verify_and_list_styles(tmp_path: Path):
    ref_video = _synthesize_test_video(tmp_path / "cli_demo.mp4", palette_mode="warm_cinema", shot_durations=(1.2, 1.2))
    vault_dir = tmp_path / "styles" / "cli-demo"
    assert cli_main(["analyze", str(ref_video), "-o", str(vault_dir), "--offline", "--json"]) == 0
    assert cli_main(["verify", str(vault_dir)]) == 0
    assert cli_main(["list-styles", str(tmp_path / "styles")]) == 0
    assert cli_main(["doctor"]) == 0


def test_mocked_full_gemini4_pipeline_and_auto_skill_install(tmp_path: Path):
    """Exercise all 5 Gemini 4 passes (Global Agentic, Shot ULTRA_HIGH, Bible Synthesis, Direct, Visual Critic) + skill install."""
    from video_dna.vault import install_vault_skill

    ref_video = _synthesize_test_video(tmp_path / "g4_ref.mp4", palette_mode="warm_cinema", shot_durations=(1.3, 1.3))
    vault_dir = tmp_path / "styles" / "midnight-amber"

    fake_global = {
        "style_name": "Midnight Amber Cinema",
        "style_summary": "Warm directional cinema look with tight punchy cuts.",
        "production_verdict": {"primary_medium": "live_action", "confidence": 0.96, "evidence": ["natural lens flare"], "likely_toolchain": ["Sony FX3"]},
        "cinematography_and_lighting": {"visual_do_rules": ["Use 45-degree warm key light"], "visual_never_rules": ["No flat overhead fluorescent"]},
        "typography_and_packaging": {
            "captions_present": True,
            "caption_style": {
                "font_archetype": "bold_geometric_sans",
                "case_style": "UPPERCASE",
                "primary_color_hex": "#FFFFFF",
                "highlight_color_hex": "#F59E0B",
                "position_zone": "lower_third",
                "animation_feel": "word_pop_bounce",
            },
            "graphics_and_hud": ["clean lower-third"],
        },
    }
    fake_shot = {
        "shot_index": 1,
        "production_method": "live_action",
        "confidence": 0.94,
        "visual_description": "Directional warm-lit subject gliding right across amber backdrop.",
        "prompts": {
            "literal_remake_prompt": "Warm amber key light left, subtle pan right.",
            "style_template_prompt": "{SUBJECT} performing {ACTION} in {SETTING}, warm 45-deg key light, shallow bokeh.",
            "motion_only_prompt": "Smooth right pan with subtle foreground parallax.",
        },
    }
    fake_synthesis = {
        "style_codename": "Midnight Amber Cinema",
        "one_line_dna": "Warm 45-deg key lighting with punchy rhythmic editorial cuts.",
        "director_persona": "Obsessive cinema DP & colorist.",
        "signature_pillars": [{"pillar": "Color", "measured_spec": "~3400K warm", "creative_rule": "Apply grade.cube"}],
        "master_negative_constraints": ["Never use cold clinical overhead lighting."],
    }
    fake_direct = {
        "project_title": "Espresso Alchemy",
        "style_vault_used": "midnight-amber",
        "topic": "Espresso Alchemy",
        "target_duration_s": 30.0,
        "aspect_ratio": "16:9",
        "shots": [{"shot_index": 1, "start_s": 0.0, "end_s": 2.5, "duration_s": 2.5, "gemini_omni_prompt": "Macro espresso shot"}],
        "gemini_omni_batches": [{"batch_id": "G1", "shot_indices": [1], "duration_s": 2.5, "prompt": "Macro espresso shot"}],
    }
    fake_critic = {
        "visual_style_match_score": 93,
        "verdict": "exact_match",
        "dimension_scores": {"color_and_grade": 94},
        "what_matched_well": ["Exact amber warmth and directional key falloff"],
        "style_gaps_to_fix": [],
    }

    with (
        patch("video_dna.pipeline.is_configured", return_value=True),
        patch("video_dna.compare.is_configured", return_value=True),
        patch("video_dna.pipeline.Gemini4Client") as mock_pipe_g4,
        patch("video_dna.compare.Gemini4Client") as mock_cmp_g4,
    ):
        g4_inst = MagicMock()
        # Call order in analyze_video: Pass 1 Global, Pass 2 Shots (1..N), Pass 3 Synthesis
        def _side_effect(**kwargs):
            prompt_txt = kwargs.get("prompt", "")
            if "DIRECTOR & EDITOR STYLE DNA" in prompt_txt:
                return dict(fake_global)
            if "Perform pixel-level cinematography" in prompt_txt:
                return dict(fake_shot)
            if "MASTER STYLE BIBLE" in prompt_txt:
                return dict(fake_synthesis)
            return dict(fake_direct)

        g4_inst.generate_json.side_effect = _side_effect
        mock_pipe_g4.return_value = g4_inst

        cmp_inst = MagicMock()
        cmp_inst.generate_json.return_value = dict(fake_critic)
        mock_cmp_g4.return_value = cmp_inst

        res = analyze_video(ref_video, output_dir=vault_dir, style_name="midnight-amber", tier="ultra", offline=False)
        assert res["gemini4_info"]["mode"] == "gemini4_agentic"
        assert "gemini-4-carbon" in res["gemini4_info"]["models_used"]
        assert "gemini-4-neon" in res["gemini4_info"]["models_used"]
        assert res["gemini4_info"]["errors"] == []

        ver = verify_vault(vault_dir)
        assert ver["valid"] is True and ver["passed"] == 10

        # Auto-generated Style Vault Skill installation into isolated skills dir
        installed = install_vault_skill(vault_dir, target_root=tmp_path / "skills_out")
        assert installed.is_file()
        assert "name: style-midnight-amber" in installed.read_text(encoding="utf-8")

        # Gemini 4 New-Topic Direction
        plan = direct_new_video(vault_dir, topic="Espresso Alchemy", duration_s=30.0, output_dir=tmp_path / "prod_g4", tier="ultra", offline=False)
        assert Path(plan["plan_path"]).is_file()

        # Gemini 4 Carbon Visual Critic Comparison
        cmp_res = compare_style_fidelity(vault_dir, ref_video, use_vlm=True, tier="ultra")
        assert cmp_res["gemini4_visual_critic"]["visual_style_match_score"] == 93
        assert cmp_res["overall_fidelity_score"] >= 90.0


def test_personalization_exact_vs_custom_and_reset_roundtrip(tmp_path: Path):
    """Verify: answering No keeps 100% exact style; answering Yes bakes color/traits into LUT, ASS, CSS, STYLE.md & SKILL.md; reset restores exact."""
    from video_dna.personalize import StyleOverrides, prompt_interactive_personalization
    from video_dna.pipeline import personalize_vault

    # 1. Interactive prompt: user answers 'n' -> returns None (100% exact)
    no_ov = prompt_interactive_personalization(
        color_dna={"grade_archetype": "warm", "estimated_kelvin": 4200, "saturation_mean": 0.35, "contrast_std": 0.22},
        lighting_dna={"lighting_style": "rembrandt", "fill_light": {"contrast_ratio": "2.4:1"}},
        motion_summary={"dominant_camera_move": "pan_right", "dominant_rig_feel": "gimbal"},
        rhythm_metrics={"pacing_profile": "punchy_editorial", "median_shot_length_s": 1.8},
        input_fn=lambda _prompt: "n",
    )
    assert no_ov is None

    # 2. Interactive prompt: user answers 'yes' with custom color & characteristic traits
    answers = iter([
        "yes",
        "MyBrand",
        "Sharp minimalist tech filmmaker",
        "#00F5D4",
        "400",
        "1.15",
        "0.9",
        "subtle cyan rim light on camera right",
        "matte-black glasses, warm desk lamp in left corner",
        "Always punch in 8% on thesis sentence",
        "Never use flat corporate stock music",
    ])
    yes_ov = prompt_interactive_personalization(
        color_dna={"grade_archetype": "warm", "estimated_kelvin": 4200, "saturation_mean": 0.35, "contrast_std": 0.22},
        lighting_dna={"lighting_style": "rembrandt", "fill_light": {"contrast_ratio": "2.4:1"}},
        motion_summary={"dominant_camera_move": "pan_right", "dominant_rig_feel": "gimbal"},
        rhythm_metrics={"pacing_profile": "punchy_editorial", "median_shot_length_s": 1.8},
        input_fn=lambda _prompt: next(answers),
    )
    assert yes_ov is not None
    assert yes_ov.brand_name == "MyBrand"
    assert yes_ov.accent_color_hex == "#00F5D4"
    assert yes_ov.kelvin_shift == 400
    assert len(yes_ov.characteristic_traits) == 2

    # Invalid hex rejected cleanly
    with pytest.raises(ValueError, match="Invalid hex"):
        StyleOverrides(accent_color_hex="not-a-hex")

    # 3. End-to-end exact vs personalized vault build & LUT/CSS/ASS/SKILL verification
    ref_video = _synthesize_test_video(tmp_path / "pers_ref.mp4", palette_mode="warm_cinema", shot_durations=(1.3, 1.3))
    exact_vault = tmp_path / "styles" / "exact-style"
    custom_vault = tmp_path / "styles" / "custom-style"

    # Exact mode (--exact)
    assert cli_main(["analyze", str(ref_video), "-o", str(exact_vault), "--offline", "--exact"]) == 0
    assert verify_vault(exact_vault)["valid"] is True
    exact_pers = json.loads((exact_vault / "dna" / "personalization.json").read_text(encoding="utf-8"))
    exact_color = json.loads((exact_vault / "dna" / "color_grade.json").read_text(encoding="utf-8"))
    exact_lut_bytes = (exact_vault / "dna" / "grade.cube").read_bytes()
    assert exact_pers["personalized"] is False
    assert "Exact Reference Fidelity" in (exact_vault / "SKILL.md").read_text(encoding="utf-8")

    # Personalized mode via YAML overrides + inline CLI flags
    ov_yaml = tmp_path / "my_overrides.yaml"
    ov_yaml.write_text(
        "brand_name: NovaLab\nkelvin_shift: 500\nsaturation_scale: 1.2\ncharacteristic_traits:\n  - signature matte-black glasses\n",
        encoding="utf-8",
    )
    assert cli_main([
        "analyze",
        str(ref_video),
        "-o",
        str(custom_vault),
        "--offline",
        "--overrides",
        str(ov_yaml),
        "--accent-color",
        "#00F5D4",
        "--trait",
        "warm amber desk lamp left corner",
        "--do-rule",
        "Open with a 0.3s crisp sound riser",
    ]) == 0

    ver_custom = verify_vault(custom_vault)
    assert ver_custom["valid"] is True and ver_custom["passed"] == 10

    custom_pers = json.loads((custom_vault / "dna" / "personalization.json").read_text(encoding="utf-8"))
    custom_color = json.loads((custom_vault / "dna" / "color_grade.json").read_text(encoding="utf-8"))
    custom_lut_bytes = (custom_vault / "dna" / "grade.cube").read_bytes()
    assert custom_pers["personalized"] is True
    assert custom_color["estimated_kelvin"] == exact_color["estimated_kelvin"] + 500
    assert custom_lut_bytes != exact_lut_bytes  # 3D .cube LUT reflects personalized color shift!
    assert "#00F5D4" in (custom_vault / "dna" / "style_tokens.css").read_text(encoding="utf-8")
    assert "&H00D4F500" in (custom_vault / "dna" / "captions.ass").read_text(encoding="utf-8")
    skill_txt = (custom_vault / "SKILL.md").read_text(encoding="utf-8")
    assert "signature matte-black glasses" in skill_txt
    assert "warm amber desk lamp left corner" in skill_txt
    assert "Open with a 0.3s crisp sound riser" in skill_txt

    # 4. Reset personalized vault back to 100% exact reference fidelity using dna/base_dna_snapshot.json
    reset_res = personalize_vault(custom_vault, reset_to_exact=True)
    assert reset_res["personalization"]["personalized"] is False
    assert verify_vault(custom_vault)["valid"] is True
    reset_color = json.loads((custom_vault / "dna" / "color_grade.json").read_text(encoding="utf-8"))
    assert reset_color["estimated_kelvin"] == exact_color["estimated_kelvin"]


def test_letterbox_crop_cv_captions_fade_black_and_audioless_ffmpeg_chain(tmp_path: Path):
    """Regression test for all 7 benchmark-driven reverse-engineering upgrades:
    1. Active-frame 2.39:1 letterbox detection (prevents 0.0 black-point poisoning)
    2. Zero-dependency CV caption presence & yellow hex color detection
    3. Accurate fade_black transition classification on active picture
    4. Vectorized perceptual LAB + PCHIP 33x33x33 .cube 3D LUT (zero NaNs)
    5. Bulletproof ffmpeg_grade_chain.sh on audio-less AND silent-audio clips
    """
    w, h, fps = 320, 180, 24
    bar_h = 24
    raw_avi = tmp_path / "cinema_lb.avi"
    wr = cv2.VideoWriter(str(raw_avi), cv2.VideoWriter_fourcc(*"MJPG"), float(fps), (w, h))
    for fi in range(4 * fps):
        t = fi / fps
        frame = np.full((h, w, 3), (65, 115, 190), dtype=np.uint8)
        if t >= 2.0:
            frame = np.full((h, w, 3), (170, 120, 75), dtype=np.uint8)
        # Fade through black around t=2.0s
        if 1.80 <= t < 2.0:
            frame = (frame.astype(np.float32) * ((2.0 - t) / 0.20)).astype(np.uint8)
        elif 2.0 <= t < 2.20:
            frame = (frame.astype(np.float32) * ((t - 2.0) / 0.20)).astype(np.uint8)
        # Bold yellow outlined lower-third caption inside active area
        cv2.putText(frame, "HELLO WORLD", (58, h - bar_h - 10), cv2.FONT_HERSHEY_DUPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, "HELLO WORLD", (58, h - bar_h - 10), cv2.FONT_HERSHEY_DUPLEX, 0.75, (30, 230, 255), 2, cv2.LINE_AA)
        # Add 2.39:1 black letterbox bars
        frame[:bar_h, :] = 0
        frame[h - bar_h :, :] = 0
        wr.write(frame)
    wr.release()

    # Audio-less MP4 (common for AI video generators)
    no_audio_mp4 = tmp_path / "cinema_no_audio.mp4"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(raw_avi), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", str(no_audio_mp4)],
        check=True,
    )
    # Silent 22kHz MP4 (previously caused FFmpeg loudnorm exit 234!)
    silent_mp4 = tmp_path / "cinema_silent.mp4"
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(raw_avi),
            "-f", "lavfi", "-i", "anullsrc=r=22050:cl=mono:d=4.0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(silent_mp4),
        ],
        check=True,
    )
    raw_avi.unlink(missing_ok=True)

    vault = tmp_path / "styles" / "cinema-lb"
    analyze_video(no_audio_mp4, output_dir=vault, style_name="cinema-lb", offline=True)
    assert verify_vault(vault)["valid"] is True

    color = json.loads((vault / "dna" / "color_grade.json").read_text(encoding="utf-8"))
    typo = json.loads((vault / "dna" / "typography_hud.json").read_text(encoding="utf-8"))
    shots = json.loads((vault / "dna" / "shots.json").read_text(encoding="utf-8"))["shots"]

    # 1. Letterbox bars detected and cropped -> lifted black floor preserved (not poisoned to 0.0!)
    assert color["active_frame"]["has_bars"] is True
    assert color["active_frame"]["bar_type"] == "letterbox"
    assert color["black_point_l"] > 20.0

    # 2. Captions detected automatically in offline mode in lower_third!
    assert typo["captions_present"] is True
    assert typo["caption_style"]["position_zone"] == "lower_third"

    # 3. Fade-through-black boundary detected accurately
    assert len(shots) == 2
    assert shots[1]["transition_in"] == "fade_black"

    # 4. Bulletproof ffmpeg_grade_chain.sh succeeds cleanly on BOTH audio-less AND silent 22kHz inputs
    script = str(vault / "prompts" / "ffmpeg_grade_chain.sh")
    out_no_audio = tmp_path / "graded_no_audio.mp4"
    out_silent = tmp_path / "graded_silent.mp4"
    subprocess.run(["bash", script, str(no_audio_mp4), str(out_no_audio)], check=True, capture_output=True)
    subprocess.run(["bash", script, str(silent_mp4), str(out_silent)], check=True, capture_output=True)
    assert out_no_audio.is_file() and out_no_audio.stat().st_size > 1000
    assert out_silent.is_file() and out_silent.stat().st_size > 1000


def test_repo_matcher_real_footage_and_2d_3d_recommendations(tmp_path: Path):
    """Verify real-footage GitHub sourcing policy, 2D/3D/blur/camera repo matching, and CLI manifest integrity."""
    from video_dna.repo_matcher import recommend_toolchain_repos

    # 1. Live-action / real-footage video -> recommends unlimited-video-asset, yt-dlp, gallery-dl
    live_res = recommend_toolchain_repos(
        color_dna={"grade_archetype": "cinematic_warm"},
        lighting_dna={"optics_depth": {"bg_blur_ratio": 0.48, "bokeh_est": "shallow"}},
        motion_summary={"dominant_camera_move": "pan_right", "median_flat_vector_ratio": 0.04},
        director_dna={"production_verdict": {"primary_medium": "live_action", "evidence": ["real documentary photo", "street footage"]}},
        typography={"captions_present": True},
        search_github=False,
    )
    live_repos = {r["repo"] for r in live_res["recommended_repos"]}
    assert "thatsokdude/unlimited-video-asset" in live_repos
    assert "yt-dlp/yt-dlp" in live_repos
    assert "mikf/gallery-dl" in live_repos
    assert "NEVER rebuild real-life photos" in live_res["routing_policy"]["real_life_footage_and_photos"]["rule"]

    # 2. 3D + smooth camera + Gaussian blur + hand-drawn 2D motion graphics -> matches 3D/shader/Remotion/HyperFrames stack
    anim_res = recommend_toolchain_repos(
        color_dna={"grade_archetype": "neon_cyber"},
        lighting_dna={"optics_depth": {"bg_blur_ratio": 0.35, "bokeh_est": "shallow"}},
        motion_summary={"dominant_camera_move": "dolly_zoom_in", "median_flat_vector_ratio": 0.65},
        director_dna={
            "production_verdict": {
                "primary_medium": "3d_cgi_and_motion_graphics",
                "evidence": ["3d camera orbit", "gaussian blur glow bloom", "watercolor sketch ink"],
            }
        },
        typography={"captions_present": True},
        search_github=False,
    )
    anim_repos = {r["repo"] for r in anim_res["recommended_repos"]}
    assert "remotion-dev/remotion" in anim_repos
    assert "heygen-com/hyperframes" in anim_repos
    assert "mrdoob/three.js" in anim_repos
    assert "yomotsu/camera-controls" in anim_repos
    assert "pmndrs/postprocessing" in anim_repos
    assert "acamposuribe/p5.brush" in anim_repos
    assert len(anim_res["auto_github_search_queries"]) >= 2

    # 3. Vault creation includes dna/toolchain_repos.json AND CLI recommend-repos keeps manifest.json SHA-256 valid
    ref_video = _synthesize_test_video(tmp_path / "rm_ref.mp4", palette_mode="warm_cinema", shot_durations=(1.3, 1.3))
    vault = tmp_path / "styles" / "rm-vault"
    analyze_video(ref_video, output_dir=vault, style_name="rm-vault", offline=True)
    assert (vault / "dna" / "toolchain_repos.json").is_file()
    assert verify_vault(vault)["valid"] is True

    fake_hits = [
        {"repo": "pmndrs/react-three-fiber", "url": "https://github.com/pmndrs/react-three-fiber", "stars": 28000, "language": "TypeScript", "description": "React renderer for Three.js"}
    ]
    with patch("video_dna.repo_matcher.search_github_repos", return_value=fake_hits):
        rc = cli_main(["recommend-repos", str(vault), "--query", "three.js smooth camera orbit", "--json"])
        assert rc == 0

    tc_json = json.loads((vault / "dna" / "toolchain_repos.json").read_text(encoding="utf-8"))
    assert "three.js smooth camera orbit" in tc_json["live_github_discoveries"]
    # Manifest SHA-256 stays 10/10 PASS after live refresh!
    ver = verify_vault(vault)
    assert ver["valid"] is True and ver["passed"] == 10


def test_pre_skill_10s_frame_by_frame_proof_gate(tmp_path: Path):
    """Verify 10s different-topic proof video passes frame-by-frame audit & unlocks Skill, while drifted video FAILS & locks Skill."""
    from video_dna.proof_gate import build_automated_proof_video, run_frame_by_frame_proof_audit

    ref_video = _synthesize_test_video(tmp_path / "proof_ref.mp4", palette_mode="warm_cinema", shot_durations=(1.5, 1.5, 1.5))
    drifted_video = _synthesize_test_video(tmp_path / "proof_drifted.mp4", palette_mode="cool_highkey", shot_durations=(4.0,))
    vault = tmp_path / "styles" / "proof-cinema"

    analyze_video(ref_video, output_dir=vault, style_name="proof-cinema", offline=True)
    assert verify_vault(vault)["valid"] is True

    # 1. Build real 10s different-topic proof video using vault LUT + cadence + lighting + motion
    proof_mp4 = build_automated_proof_video(vault, topic="Artisan Espresso Roasting", duration_s=10.0)
    assert proof_mp4.is_file() and proof_mp4.stat().st_size > 5000

    # 2. Frame-by-frame proof gate PASSES and unlocks/installs the Skill
    skills_ok_dir = tmp_path / "skills_unlocked"
    audit_pass = run_frame_by_frame_proof_audit(
        vault,
        proof_mp4,
        topic="Artisan Espresso Roasting",
        min_score=70.0,
        use_vlm=False,
        install_skill_on_pass=True,
        skill_target_root=skills_ok_dir,
    )
    assert audit_pass["frames_audited"] >= 6
    assert Path(audit_pass["comparison_sheet"]).is_file()
    assert (vault / "proof" / "proof_audit.json").is_file()
    assert audit_pass["passed"] is True, f"Expected proof pass, got: {audit_pass}"
    assert audit_pass["skill_installed"] is True
    assert Path(audit_pass["installed_skill_path"]).is_file()
    assert json.loads((vault / "manifest.json").read_text(encoding="utf-8"))["proof_verified"] is True
    assert verify_vault(vault)["valid"] is True

    # 3. Radically drifted video FAILS frame-by-frame gate and keeps Skill LOCKED
    skills_blocked_dir = tmp_path / "skills_blocked"
    audit_fail = run_frame_by_frame_proof_audit(
        vault,
        drifted_video,
        topic="Wrong Style Video",
        min_score=80.0,
        use_vlm=False,
        install_skill_on_pass=True,
        skill_target_root=skills_blocked_dir,
    )
    assert audit_fail["passed"] is False
    assert audit_fail["skill_installed"] is False
    assert not skills_blocked_dir.exists()
    assert len(audit_fail["discrepancies"]) >= 1

    # 4. CLI proof-check returns exit 1 on failure and exit 0 on pass
    assert cli_main(["proof-check", str(vault), "--proof-video", str(drifted_video), "--min-score", "80"]) == 1
    assert cli_main(["proof-check", str(vault), "--proof-video", str(proof_mp4), "--min-score", "70"]) == 0


def test_openai_gpt63_astra_native_video_read_and_client_slicing(tmp_path: Path):
    """Verify GPT-6.3 Astra native Responses API video_read (server Files API + client local slicing) & input_audio."""
    from video_dna.gemini4_client import MediaAttachment
    from video_dna.models import clamp_openai_effort, get_tier_routing
    from video_dna.providers import OpenAIAstraClient

    routing = get_tier_routing("ultra", provider="openai")
    assert routing.global_pass_model == "gpt-6.3-astra"
    assert routing.provider == "openai"
    assert clamp_openai_effort("gpt-6.3-astra", "XHIGH") == "xhigh"
    assert clamp_openai_effort("gpt-6.3-astra", "MAX") == "max"
    assert clamp_openai_effort("gpt-4o", "XHIGH") == "high"

    vid = _synthesize_test_video(tmp_path / "astra_ref.mp4", palette_mode="warm_cinema", shot_durations=(1.2, 1.2))
    aud = tmp_path / "clip.wav"
    aud.write_bytes(b"RIFF" + b"\x00" * 64)

    # 1. Server-side video_read via Files API + guaranteed file deletion
    captured_payloads: list[dict] = []
    deleted_urls: list[str] = []

    def fake_upload(url, **kwargs):
        assert url.endswith("/files")
        assert kwargs["fields"] == {"purpose": "user_data"}
        return {"id": "file-astra-123"}

    def fake_json(url, *, method="POST", headers=None, payload=None, **kwargs):
        if method == "DELETE":
            deleted_urls.append(url)
            return {"deleted": True}
        captured_payloads.append(payload)
        return {
            "id": "resp_srv_1",
            "output": [{"type": "video_read_call", "call_id": "c1"}],
            "output_text": json.dumps({"style_name": "Astra Cinema", "ok": True}),
        }

    with (
        patch("video_dna.providers._http_multipart_upload", side_effect=fake_upload),
        patch("video_dna.providers._http_json_request", side_effect=fake_json),
    ):
        cli = OpenAIAstraClient(api_key="sk-test-astra")
        out = cli.generate_json(
            model="gpt-6.3-astra",
            prompt="Analyze style",
            media=[
                MediaAttachment(path=vid, mime_type="video/mp4", agentic_video=True),
                MediaAttachment(path=aud, mime_type="audio/wav"),
            ],
            system_instruction="Be forensic.",
            thinking_level="XHIGH",
        )
        assert out["style_name"] == "Astra Cinema"
        assert out["_provider_meta"]["native_video_mode"] == "server"
        assert out["_provider_meta"]["reasoning_effort"] == "xhigh"
        assert out["_provider_meta"]["video_read_steps"] == 1
        assert any("file-astra-123" in u for u in deleted_urls)
        req = captured_payloads[0]
        assert req["tools"] == [{"type": "video_read", "execution": "server"}]
        assert req["reasoning"] == {"effort": "xhigh"}
        content_types = [c["type"] for c in req["input"][0]["content"]]
        assert "input_video_reference" in content_types
        assert "input_audio" in content_types

    # 2. Client-side local video_read slicing (raw video never uploaded!)
    client_turns: list[dict] = []
    turn_idx = {"n": 0}

    def fake_client_turn(url, *, method="POST", headers=None, payload=None, **kwargs):
        client_turns.append(payload)
        turn_idx["n"] += 1
        if turn_idx["n"] == 1:
            vid_id = payload["input"][0]["content"][0]["video_id"]
            return {
                "id": "resp_cli_1",
                "output": [
                    {"type": "video_metadata_call", "call_id": "call_m1", "video_id": vid_id},
                    {
                        "type": "video_read_call",
                        "call_id": "call_v1",
                        "video_id": vid_id,
                        "start_seconds": 0.0,
                        "end_seconds": 1.0,
                        "modalities": ["frames", "audio"],
                        "frames": {"fps": 2, "size": {"width": 160, "height": 90}},
                    },
                ],
            }
        return {"id": "resp_cli_2", "output_text": json.dumps({"style_name": "Local Astra", "verified": True})}

    with patch("video_dna.providers._http_json_request", side_effect=fake_client_turn):
        cli_local = OpenAIAstraClient(api_key="sk-test-astra", local_video_read=True)
        out2 = cli_local.generate_json(
            model="gpt-6.3-astra",
            prompt="Inspect locally",
            media=[MediaAttachment(path=vid, mime_type="video/mp4", agentic_video=True)],
            thinking_level="HIGH",
        )
        assert out2["style_name"] == "Local Astra"
        assert out2["_provider_meta"]["native_video_mode"] == "client"
        assert out2["_provider_meta"]["video_read_steps"] == 2
        # Verify second turn actually sent base64 JPEG frames and WAV audio sliced locally!
        tool_out_items = client_turns[1]["input"]
        types_sent = {it["type"] for it in tool_out_items}
        assert types_sent == {"video_metadata_call_output", "video_read_call_output"}
        vr_out = [it for it in tool_out_items if it["type"] == "video_read_call_output"][0]["output"]
        assert len(vr_out["frames"]) >= 1 and vr_out["frames"][0]["image_url"].startswith("data:image/jpeg;base64,")
        assert vr_out["audio"]["audio_url"].startswith("data:audio/wav;base64,")


def test_anthropic_claude55_openai_compat_and_pipeline_provider_routing(tmp_path: Path):
    """Verify Anthropic Claude 5.5, OpenAI-Compatible endpoints, and analyze_video(provider='openai') E2E."""
    from video_dna.gemini4_client import MediaAttachment
    from video_dna.providers import AnthropicClaudeClient, OpenAICompatClient, ProviderError

    vid = _synthesize_test_video(tmp_path / "mp_ref.mp4", palette_mode="warm_cinema", shot_durations=(1.2, 1.2))

    # 1. Anthropic Claude 5.5 auto-adapts video into base64 frames
    ant_payloads: list[dict] = []

    def fake_ant(url, *, headers=None, payload=None, **kwargs):
        ant_payloads.append(payload)
        assert headers["x-api-key"] == "sk-ant-test"
        return {"content": [{"type": "text", "text": json.dumps({"style_name": "Claude Cinema"})}]}

    with patch("video_dna.providers._http_json_request", side_effect=fake_ant):
        acl = AnthropicClaudeClient(api_key="sk-ant-test")
        res = acl.generate_json(
            model="claude-opus-5-5",
            prompt="Analyze video",
            media=[MediaAttachment(path=vid, mime_type="video/mp4")],
        )
        assert res["style_name"] == "Claude Cinema"
        assert res["_provider_meta"]["video_adapted_frames"] >= 2
        assert any(b.get("type") == "image" for b in ant_payloads[0]["messages"][0]["content"])

    # 2. OpenAI-Compatible falls back cleanly when local endpoint rejects response_format
    calls = {"n": 0}

    def fake_compat(url, *, payload=None, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            assert "response_format" in payload
            raise ProviderError("response_format unsupported")
        assert "response_format" not in payload
        return {"choices": [{"message": {"content": json.dumps({"style_name": "Qwen3 VL Look"})}}]}

    with patch("video_dna.providers._http_json_request", side_effect=fake_compat):
        ocl = OpenAICompatClient(api_key="k", base_url="http://localhost:11434/v1")
        res2 = ocl.generate_json(model="qwen3-vl", prompt="Analyze", media=[MediaAttachment(path=vid, mime_type="video/mp4")])
        assert res2["style_name"] == "Qwen3 VL Look"
        assert calls["n"] == 2

    # 3. End-to-end analyze_video(..., provider='openai') routes through GPT-6.3 Astra cleanly
    fake_astra_client = MagicMock()
    fake_astra_client.generate_json.return_value = {
        "style_name": "Astra Studio Look",
        "style_codename": "Astra Studio Look",
        "style_summary": "Warm cinema look reverse-engineered by GPT-6.3 Astra.",
        "one_line_dna": "Warm cinema grade with balanced pacing.",
    }
    vault = tmp_path / "styles" / "astra-vault"
    with (
        patch("video_dna.pipeline.resolve_provider", return_value="openai"),
        patch("video_dna.pipeline.create_multimodal_client", return_value=("openai", fake_astra_client)),
    ):
        an = analyze_video(vid, output_dir=vault, style_name="astra-vault", provider="openai", tier="balanced")
        assert an["gemini4_info"]["provider"] == "openai"
        assert an["gemini4_info"]["mode"] == "openai_gpt63_astra"
        assert "gpt-6.3-astra" in an["gemini4_info"]["models_used"]
        assert verify_vault(vault)["valid"] is True


def test_multi_agent_skill_installer_pro_nle_exports_and_pack_roundtrip(tmp_path: Path):
    """Verify multi-agent skill install (Antigravity/Codex/Claude/OpenCode/Cursor), NLE pack & .stylevault.zip safety."""
    import xml.etree.ElementTree as ET
    import zipfile

    from video_dna.nle_export import export_style_pack, import_style_pack
    from video_dna.vault import install_core_skill, install_vault_skill

    # 1. Core skill installs to ALL agents inside isolated tmp workspace
    installed_core = install_core_skill(agent="all", cwd=tmp_path)
    assert len(installed_core) >= 4
    assert (tmp_path / ".agents" / "skills" / "gemini-video-dna" / "SKILL.md").is_file()
    assert (tmp_path / ".claude" / "skills" / "gemini-video-dna" / "SKILL.md").is_file()
    assert (tmp_path / ".opencode" / "skills" / "gemini-video-dna" / "SKILL.md").is_file()
    assert (tmp_path / ".cursor" / "rules" / "gemini-video-dna.mdc").is_file()

    # 2. Build vault & validate Pro NLE export pack (EDL, FCPXML v1.10, DaVinci Resolve recipe, Remotion TS)
    vid = _synthesize_test_video(tmp_path / "nle_ref.mp4", palette_mode="warm_cinema", shot_durations=(1.4, 1.4))
    vault = tmp_path / "styles" / "pro-nle"
    analyze_video(vid, output_dir=vault, style_name="pro-nle", offline=True)
    assert verify_vault(vault)["valid"] is True

    edl_txt = (vault / "nle" / "timeline.edl").read_text(encoding="utf-8")
    assert "FCM: NON-DROP FRAME" in edl_txt and "01:00:00:00" in edl_txt
    fcpxml_root = ET.fromstring((vault / "nle" / "timeline.fcpxml").read_text(encoding="utf-8"))
    assert fcpxml_root.tag == "fcpxml" and fcpxml_root.attrib.get("version") == "1.10"
    resolve_json = json.loads((vault / "nle" / "davinci_resolve_recipe.json").read_text(encoding="utf-8"))
    assert "davinci_primary_wheels_rgb" in resolve_json
    remotion_ts = (vault / "nle" / "remotion_style.ts").read_text(encoding="utf-8")
    assert "export const VIDEO_STYLE_DNA =" in remotion_ts

    # 3. Vault skill installs cleanly to all agents
    install_vault_skill(vault, agent="all", cwd=tmp_path)
    assert (tmp_path / ".claude" / "skills" / "style-pro-nle" / "SKILL.md").is_file()
    assert (tmp_path / ".cursor" / "rules" / "style-pro-nle.mdc").is_file()

    # 4. Sellable .stylevault.zip export + verified import roundtrip via CLI
    pack_zip = tmp_path / "pro-nle.stylevault.zip"
    assert cli_main(["export-pack", str(vault), "-o", str(pack_zip), "--creator", "TestStudio"]) == 0
    assert pack_zip.is_file() and pack_zip.stat().st_size > 2000

    restored_dir = tmp_path / "restored_vault"
    assert cli_main(["import-pack", str(pack_zip), "-o", str(restored_dir)]) == 0
    assert verify_vault(restored_dir)["valid"] is True

    # 5. Zip-slip path traversal protection rejects malicious archive
    evil_zip = tmp_path / "evil.stylevault.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("vault/../../escaped.txt", "pwned")
    with pytest.raises(ValueError, match="Unsafe path"):
        import_style_pack(evil_zip, tmp_path / "evil_out")


def test_benchmark_suite_smoke():
    """Verify the quantitative reverse-engineering benchmark suite passes end-to-end."""
    from video_dna.benchmark import run_benchmark_suite

    res = run_benchmark_suite(archetypes=["teal_orange_cinema_239", "silent_ai_portrait_916"])
    assert res["all_passed"] is True, f"Benchmark failed: {res}"
    assert res["overall_benchmark_score"] >= 88.0
    assert res["mean_lut_error_reduction_pct"] >= 45.0




