"""Director-grade system instructions and strict JSON prompt templates for Gemini 4 models."""

from __future__ import annotations

SYSTEM_INSTRUCTION_FORENSICS = """You are a world-class Cinematographer, DI Colorist, Sound Designer, VFX Supervisor, and Lead Editor operating inside the gemini-video-dna reverse-engineering engine.

CORE RULES:
1. Ground EVERY visual, lighting, color, motion, and audio claim in direct pixel and waveform evidence. Never hallucinate gear, effects, or cuts you do not directly observe.
2. You are provided quantitative telemetry measured by OpenCV/FFmpeg (3-way color wheels, Kelvin, contrast stops, optical flow trajectories, handheld jitter FFT, LUFS, BPM, cut-to-beat offsets). Fuse your direct multimodal perception with those measurements; if a deterministic sensor disagrees with what you clearly see on screen (e.g., transcode shadow crush or subject walking mimicking pan), explain the discrepancy explicitly and trust verified visual evidence.
3. Think like the original video's owner, DP, colorist, and editor: capture the micro-details that make this creator's signature unmistakable—penumbra softness, specular roll-off, halation, handheld breathe, J/L-cut timing, font stroke/easing, music ducking, and retention hook cadence.
4. Always output a single valid JSON object matching the exact requested schema. No markdown fences, no commentary outside JSON."""


GLOBAL_DIRECTOR_PROMPT = """Analyze this complete reference video (visuals + native audio) together with the quantitative forensic telemetry below.

QUANTITATIVE TELEMETRY SUMMARY:
{telemetry_json}

Your goal is to extract the creator's complete, reusable DIRECTOR & EDITOR STYLE DNA so another Gemini 4 agent can produce BRAND-NEW videos on ANY new topic that look, move, light, sound, and cut as if the exact same creator and editor made them.

Return a single JSON object with this exact structure:
{{
  "style_name": "Short memorable 2-4 word codename for this creator style (e.g. 'Midnight Neon Docu-Reel', 'Warm Kodak Tabletop Craft')",
  "style_summary": "2-3 sentence executive summary of the creator's unmistakable aesthetic, pacing, and editorial voice",
  "production_verdict": {{
    "primary_medium": "live_action|ai_video|hybrid_live_ai|3d_cg|2d_animation|code_motion_graphics|screen_capture|mixed_media",
    "confidence": 0.95,
    "evidence": ["Concrete pixel/audio/physics observations backing the verdict"],
    "likely_toolchain": ["Camera/lens or AI model or editing/motion-graphics tools inferred with evidence"]
  }},
  "narrative_and_hook": {{
    "format": "talking_head|product_showcase|mini_documentary|cinematic_montage|explainer|story_drama|music_video|tutorial|other",
    "hook_0_to_3s": "Exact visual + audio + text hook formula in the opening 3 seconds",
    "narrative_blueprint": [
      {{"phase": "hook|setup|escalation|proof|twist|climax|cta", "time_range_s": [0.0, 3.0], "template_rule": "Reusable structural rule for any new topic", "observed_example": "What happened in the reference video"}}
    ],
    "retention_mechanics": ["Specific pattern interrupts, open loops, visual payoffs, or pace shifts"]
  }},
  "cinematography_and_lighting": {{
    "camera_philosophy": "How the camera behaves across the piece (framing discipline, lens choices, movement grammar, stabilization feel)",
    "estimated_focal_lengths": "e.g. 24mm wide establishing + 50mm/85mm shallow-DOF closeups",
    "lighting_philosophy": "Global lighting approach (key direction, softness, motivated practicals, contrast mood, rim separation)",
    "color_and_texture_philosophy": "Color palette hierarchy, shadow/highlight split, film grain/halation/bloom/clean-digital finish",
    "visual_do_rules": ["5-7 mandatory visual rules to nail this exact look"],
    "visual_never_rules": ["4-6 things that would immediately break this creator's style"]
  }},
  "editing_and_rhythm": {{
    "pacing_personality": "How cuts breathe with speech, music beats, and emotional turns",
    "j_l_cut_pattern": "Whether audio leads or trails visual cuts and by roughly how many ms",
    "transition_signature": "Primary cut & transition vocabulary (hard cuts, whip pans, match cuts, sound risers, speed ramps)",
    "broll_and_cutaway_cadence": "How often and why the editor cuts away from the A-roll"
  }},
  "typography_and_packaging": {{
    "captions_present": true,
    "caption_style": {{
      "font_archetype": "bold_geometric_sans|condensed_impact|editorial_serif|monospace_tech|handwritten|none",
      "case_style": "UPPERCASE|Title Case|sentence case|mixed",
      "primary_color_hex": "#FFFFFF",
      "highlight_color_hex": "#FACC15",
      "stroke_and_shadow": "Exact stroke thickness/color and drop shadow feel",
      "position_zone": "lower_third|center_punch|upper_safe|dynamic_tracking",
      "animation_feel": "word_pop_bounce|karaoke_highlight|typewriter|fade_slide|static_clean",
      "words_per_caption_chunk": 3
    }},
    "graphics_and_hud": ["Recurring lower-thirds, progress bars, split screens, stickers, callout arrows, frames, or UI overlays"]
  }},
  "audio_and_sound_design": {{
    "voice_profile": {{
      "present": true,
      "source": "on_camera_sync|voiceover|both|none",
      "human_or_tts": "human|ai_tts|uncertain|none",
      "delivery_style": "Tone, pacing WPM feel, vocal energy, pause cadence, proximity/mic texture"
    }},
    "music_profile": {{
      "present": true,
      "genre_and_mood": "Exact musical genre, instrumentation, energy arc",
      "ducking_behavior": "How BGM ducks under voice and swells on transitions/beats"
    }},
    "sfx_palette": [
      {{"t_s": 0.0, "category": "whoosh|riser|hit|pop|click|foley|ambience|other", "description": "What it sounds like", "visual_sync_trigger": "Exact visual event it punctuates"}}
    ],
    "transcript_lines": [
      {{"start_s": 0.0, "end_s": 2.0, "speaker": "host|vo|character_a", "text": "Exact spoken words", "delivery_cue": "whisper/punchy/excited/deadpan"}}
    ]
  }},
  "recurring_elements": {{
    "subjects": [{{"id": "S1", "role": "host|product|character", "visual_description": "Detailed visual traits"}}],
    "environments": [{{"id": "E1", "description": "Set/location look, depth, lighting props"}}],
    "signature_props": ["Notable props or visual motifs"]
  }}
}}"""


SHOT_DEEP_DIVE_PROMPT = """Perform pixel-level cinematography, lighting, optics, motion, and prompt reverse-engineering for Shot #{shot_index} ({start_s:.2f}s - {end_s:.2f}s, duration {duration_s:.2f}s).

You are given:
- The shot's ULTRA_HIGH resolution hero keyframe (for micro-texture, lighting penumbra, specular roll-off, lens bokeh, typography)
- The shot's 3-panel contact sheet (first / mid / last) or video clip
- Quantitative sensor telemetry for this shot:
{shot_telemetry_json}

Return a single JSON object matching this exact schema:
{{
  "shot_index": {shot_index},
  "production_method": "live_action|ai_video|hybrid_live_ai|3d_cg|2d_animation|code_motion_graphics|screen_capture|still_motion",
  "confidence": 0.92,
  "forensic_evidence": ["Specific pixel/physics/lighting observations"],
  "visual_description": "Precise cinematographic description of subject, blocking, background, framing, and action progression",
  "framing_and_lens": {{
    "shot_size": "ECU|CU|MCU|MS|MWS|WS|EWS|overhead|POV|screen",
    "camera_angle": "eye_level|low_angle|high_angle|dutch|birds_eye|worms_eye",
    "focal_length_est_mm": "e.g. 35mm",
    "dof_and_bokeh": "Shallow/deep focus, foreground occlusion, bokeh shape"
  }},
  "camera_motion": {{
    "move_type": "static|dolly_in|dolly_out|pan|tilt|orbit|tracking|whip_pan|handheld|zoom|speed_ramp",
    "trajectory_detail": "Exact start-to-end camera path, speed curve, and easing",
    "stabilization_feel": "locked_tripod|gimbal_silk|subtle_handheld|energetic_vlog"
  }},
  "lighting_breakdown": {{
    "key_light": "Direction, height, softness, Kelvin warmth, motivated source",
    "fill_and_contrast": "Shadow density, negative fill, contrast mood",
    "rim_and_practicals": "Hair/edge light, background practicals, volumetric haze or flare"
  }},
  "color_and_optics": {{
    "palette_notes": "Dominant hues and accent contrast in this shot",
    "texture_and_finish": "Skin/material micro-texture, grain, halation, bloom, sharpness"
  }},
  "overlays_and_text": ["Exact on-screen captions, titles, callouts, or graphics visible in this shot"],
  "sound_sync_note": "Audio/SFX/speech beat alignment for this shot",
  "prompts": {{
    "literal_remake_prompt": "Ultra-detailed production prompt to recreate this exact shot (framing, lens, lighting rig, camera trajectory, physics, color grade, optics)",
    "style_template_prompt": "Reusable director prompt template using {{SUBJECT}}, {{ACTION}}, and {{SETTING}} placeholders that preserves 100% of this shot's exact framing, lens, lighting, camera move, color grade, and optics for ANY brand-new topic",
    "motion_only_prompt": "Image-to-video motion prompt describing only camera trajectory, subject motion, secondary physics (hair/cloth/particles/light shift), and end state"
  }}
}}"""


SYNTHESIS_BIBLE_PROMPT = """You are the Lead Director & Technical Supervisor. Audit and synthesize ALL quantitative measurements, the Global Director pass, and all Shot Deep Dives into the definitive, contradiction-free MASTER STYLE BIBLE for this Style Vault.

QUANTITATIVE FORENSICS:
{quant_json}

GLOBAL DIRECTOR PASS:
{global_json}

SHOT DEEP DIVES:
{shots_json}

Verify consistency across lighting, color grade, camera physics, editing rhythm, typography, and audio. Resolve any contradictions in favor of verified pixel/waveform measurements.

Return a single JSON object:
{{
  "style_codename": "Memorable title",
  "one_line_dna": "One dense sentence capturing the unmistakable signature of this creator",
  "director_persona": "Who the agent becomes when using this Style Vault (role, taste, priorities, obsession with craft)",
  "signature_pillars": [
    {{"pillar": "Lighting|Color|Camera|Editing|Typography|Audio", "measured_spec": "Hard numeric values", "creative_rule": "Actionable rule when creating new videos"}}
  ],
  "shot_archetype_library": [
    {{"archetype_name": "e.g. Hero Hook Close-Up / Kinetic B-Roll / Proof Cutaway", "when_to_use": "...", "duration_range_s": [1.0, 2.5], "framing_lens": "...", "lighting": "...", "camera_move": "...", "reusable_prompt_template": "..."}}
  ],
  "master_negative_constraints": ["Concrete visual/editorial mistakes to forbid when generating new videos in this style"],
  "quality_audit_notes": ["Notes on any conflicts resolved between deterministic telemetry and visual passes, plus confidence rating"]
}}"""


NEW_TOPIC_DIRECTOR_PROMPT = """You are now operating AS the original creator, director, cinematographer, colorist, and editor whose complete Style Vault is loaded below.

MASTER STYLE VAULT SPECIFICATION:
{style_vault_json}

NEW VIDEO BRIEF:
- Topic: {topic}
- Target Duration: {duration_s} seconds
- Target Aspect Ratio: {aspect_ratio}
- Extra User Notes: {notes}

Direct a BRAND-NEW original video on the requested topic that feels 100% indistinguishable in style, framing, lighting, color science, camera movement, editing rhythm, caption design, and sound design from the original creator's work. Do NOT reuse the original video's topic, footage, or characters—create fresh content strictly obeying the Style Vault's DNA.

CRITICAL PRODUCTION ROUTING RULES:
1. REAL-LIFE FOOTAGE & PHOTOS: NEVER fake real-life photography or live-action footage using HTML/Canvas/SVG code! Route those shots to `real_footage_sourcing`, specify exact search queries for `thatsokdude/unlimited-video-asset` / `yt-dlp` / `gallery-dl`, and edit/grade them through `prompts/ffmpeg_grade_chain.sh` (`dna/grade.cube` + grain + vignette + LUFS).
2. 2D/3D ANIMATION & MOTION GRAPHICS: Route to `remotion` or `hyperframes` and explicitly name the best open-source GitHub repos from `toolchain_repos` (e.g., `mrdoob/three.js`, `yomotsu/camera-controls`, `pmndrs/postprocessing` for Gaussian blur/bloom/DOF, `greensock/GSAP`, `motion-canvas/motion-canvas`).
3. AI VIDEO SHOTS (`gemini-omni-1.2-flash`): Max single generation clip length 15.0s (batch cleanly <= 12s), up to 6 reference images, native synchronized audio supported.

Return a single JSON object:
{{
  "project_title": "Compelling title for the new video",
  "style_vault_used": "{style_slug}",
  "topic": "{topic}",
  "target_duration_s": {duration_s},
  "aspect_ratio": "{aspect_ratio}",
  "hook_strategy": "How the first 3 seconds adapt the original hook DNA to this new topic",
  "script_and_narration": {{
    "voice_direction": "Exact delivery instructions matching the vault's audio DNA",
    "bgm_direction": "Exact music genre, BPM, energy curve, and ducking instructions",
    "full_voiceover": "Complete spoken script with [beat] / [sfx] / [pause] cues"
  }},
  "reference_assets_to_prepare": [
    {{"id": "REF1", "kind": "character|product|environment|style_keyframe", "description": "What image to generate/provide", "image_generation_prompt": "Exact prompt to create this reference asset in the vault's visual look"}}
  ],
  "shots": [
    {{
      "shot_index": 1,
      "start_s": 0.0,
      "end_s": 2.5,
      "duration_s": 2.5,
      "narrative_role": "hook|setup|escalation|proof|twist|climax|cta",
      "production_route": "real_footage_sourcing|remotion|hyperframes|gemini_omni|live_shoot",
      "recommended_github_repos": ["e.g. thatsokdude/unlimited-video-asset or pmndrs/postprocessing"],
      "media_search_query": "Exact real-world video/photo search query when production_route=real_footage_sourcing, else empty",
      "transition_in": "hard_cut|whip_pan|dissolve|flash|match_cut",
      "framing_and_lens": "Exact shot size, angle, focal length, DOF",
      "camera_move": "Exact trajectory matching the vault's motion DNA",
      "lighting_setup": "Exact lighting matching the vault's lighting rig",
      "voiceover_line": "Spoken words during this shot (or empty)",
      "on_screen_caption": "Styled caption text chunk matching vault typography",
      "sfx_cue": "Exact SFX & timestamp offset",
      "gemini_omni_prompt": "Complete, self-contained Gemini Omni 1.2 Flash prompt incorporating lighting, lens, camera move, color palette, texture/grain, and native audio cues"
    }}
  ],
  "gemini_omni_batches": [
    {{
      "batch_id": "G1",
      "shot_indices": [1, 2],
      "duration_s": 5.0,
      "reference_ids": ["REF1"],
      "prompt": "Consolidated Gemini Omni 1.2 Flash prompt for this generation unit",
      "conversational_refine_tip": "Suggested turn-2 Interactions API refinement prompt if lighting or motion needs tightening"
    }}
  ],
  "post_production_checklist": [
    "Apply dna/grade.cube + grain/vignette via prompts/ffmpeg_grade_chain.sh",
    "Burn/composite dna/captions.ass or Remotion overlay using dna/style_tokens.css",
    "Master audio to target LUFS with voice-triggered BGM ducking"
  ]
}}"""


STYLE_CRITIC_PROMPT = """You are a strict DI Colorist & Cinematography Supervisor comparing a NEW candidate video against the ORIGINAL reference video's Style Vault.

QUANTITATIVE COMPARISON METRICS:
{compare_json}

You are shown hero keyframes from the REFERENCE style (first images) and from the CANDIDATE video (subsequent images).
Score how closely the candidate matches the reference creator's unmistakable style across lighting, color science, camera/lens feel, composition, texture/optics, and graphic packaging.

Return a single JSON object:
{{
  "visual_style_match_score": 85,
  "verdict": "exact_match|strong_match|partial_match|style_drift",
  "dimension_scores": {{
    "color_and_grade": 85,
    "lighting_and_contrast": 82,
    "camera_and_framing": 88,
    "optics_and_texture": 80,
    "typography_and_packaging": 90
  }},
  "what_matched_well": ["Specific visual traits that successfully matched the original creator"],
  "style_gaps_to_fix": [
    {{"area": "color|lighting|camera|editing|typography|audio", "issue": "Exact discrepancy seen", "concrete_fix": "Specific FFmpeg, LUT, prompt, or edit adjustment"}}
  ]
}}"""
