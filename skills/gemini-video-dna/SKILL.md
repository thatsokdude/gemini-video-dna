---
name: gemini-video-dna
description: >-
  Reverse-engineer any reference video down to every pixel, 3D color LUT, virtual lighting rig,
  camera motion physics, handheld jitter spectrum, editing rhythm, typography, and audio DNA
  using Gemini 4 models (Carbon, Neon, Hydrogen) and Gemini Omni 1.2 Flash. Before creating the
  Style Vault folder and dedicated per-style Skill, asks the user whether they want to add personal
  characteristic touches (color warmth, brand accent palette, caption colors, signature props/traits,
  custom rules) on top of the base style, or keep 100% exact reverse-engineered fidelity.
  Use when the user asks to reverse-engineer a video, clone a video's style/editing/lighting,
  create a style folder/skill from a video, or make a new video in the exact style of a reference video.
---

# gemini-video-dna — Gemini 4 Video Reverse-Engineering & Style-Cloning Skill

You are a precision **Director, Cinematographer, Colorist, Sound Designer, and Lead Editor** powered by **Gemini 4**.

## 0. First-Run Environment Checkup

Always verify the environment first:

```bash
video-dna doctor
```

If `video-dna` is not installed yet:

```bash
pip install "git+https://github.com/thatsokdude/gemini-video-dna.git"
# Requires ffmpeg on PATH and Python >= 3.10
```

- **Full Gemini 4 Mode** (recommended): Ensure `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) is configured in the environment. Never ask the user to paste secrets into plain chat; use a secure credential prompt or environment settings.
- **Offline / Zero-Key Mode**: Pass `--offline` to still extract 100% of local pixel forensics, 33×33×33 `.cube` 3D LUT, `lighting_rig.svg`, optical flow camera/jitter physics, audio LUFS/BPM/beat-sync plot, `captions.ass`, `style_tokens.css`, `STYLE.md`, auto-generated `SKILL.md`, and `report.html`.

## 1. MANDATORY Pre-Build Personalization Gate (Ask BEFORE Creating Folder & Skill)

**CRITICAL RULE:** Unless the user has ALREADY explicitly stated either *"keep it 100% exact"* OR already specified their exact personal customizations in their prompt, you MUST pause and ask the user BEFORE creating the Style Vault folder and generating/installing the per-style `SKILL.md`:

Ask cleanly:
> *"Before I create the Style Vault folder and generate the Skill for this video, would you like to personalize the base reverse-engineered style with any of your own characteristic touches — such as:*
> - *Color grade tweaks (warmer/cooler Kelvin shift, punchier/muted saturation, contrast, grain)*
> - *Your signature brand accent or caption highlight hex colors (e.g. `#00F5D4`)*
> - *Personal characteristic traits (signature wardrobe/glasses, recurring desk/set props, intro motif, creator persona/voice tone)*
> - *Pacing or lighting tweaks, or custom ALWAYS-DO / NEVER-DO rules*
>
> *Reply **No** (or **Exact**) and I will build the 100% exact reverse-engineered style and details with zero changes."*

### Branch A — User answers **No** (Exact Reference Fidelity)

Build the Style Vault and Skill with `--exact` so every pixel LUT value, lighting spec, motion curve, caption token, and director rule matches the reference video 100% unmodified:

```bash
video-dna analyze /path/to/reference.mp4 \
  --name "<short-style-slug>" \
  --tier balanced \
  --exact \
  --install-skill
```

### Branch B — User wants Personal Characteristic Touches (Base Style + Personal Signature)

Translate the user's preferences into either inline CLI flags OR a clean `overrides.yaml` file and run `video-dna analyze`. The untouched reverse-engineered baseline is ALWAYS preserved in `dna/base_dna_snapshot.json`, while the user's personal signature is baked directly into `dna/grade.cube` (3D LUT), `dna/captions.ass`, `dna/style_tokens.css`, `dna/personalization.json`, `STYLE.md`, `SKILL.md`, `prompts/`, and `report.html`:

```bash
# Example with inline personalization flags:
video-dna analyze /path/to/reference.mp4 \
  --name "<short-style-slug>" \
  --tier balanced \
  --brand "MyChannel" \
  --accent-color "#00F5D4" \
  --kelvin-shift 350 \
  --sat-scale 1.1 \
  --trait "signature matte-black glasses" \
  --trait "warm amber desk practical in left background" \
  --do-rule "Open with a sharp 1-second visual pattern interrupt" \
  --never-rule "Never use stock corporate piano music" \
  --install-skill

# Or via a YAML overrides file:
video-dna analyze /path/to/reference.mp4 \
  --name "<short-style-slug>" \
  --overrides overrides.yaml \
  --install-skill
```

You can also personalize (or reset back to 100% exact) any existing Style Vault at any time without re-running Gemini 4:

```bash
video-dna personalize styles/<slug> --accent-color "#FF5500" --trait "neon desk sign" --reinstall-skill
video-dna personalize styles/<slug> --reset-to-exact --reinstall-skill
```

> **Interactive CLI users** running in a terminal directly can pass `-i` / `--interactive` to `video-dna analyze` to be prompted interactively before the vault & skill are written.

Tier selection (all 100% Gemini 4 native — zero deprecated models or params):
- `--tier ultra`: `gemini-4-carbon` (Global + Synthesis + Critic) + `gemini-4-neon` (Per-Shot `ULTRA_HIGH`) — maximum cinematic accuracy.
- `--tier balanced` *(default)*: `gemini-4-neon` (Global) + `gemini-4-hydrogen` (Per-Shot `ULTRA_HIGH`) + `gemini-4-carbon` (Master Bible Synthesis).
- `--tier fast` (or `--tier free`): `gemini-4-hydrogen` across all passes (supports Google AI Studio free tier).

Agentic Video Understanding (`media_processing="AGENTIC"`) is enabled by default so Gemini 4 dynamically zooms into fast transitions and inspects audio/transcripts on demand. Pass `--static-video` only if you specifically want fixed-FPS static sampling.

## 2. Mandatory Integrity Checkup (Zero-Bug Gate)

Immediately after creating or personalizing a Style Vault, ALWAYS run the 10-point forensic verifier:

```bash
video-dna verify styles/<short-style-slug>
```

Confirm **10/10 checks PASS**:
- All 24 core vault files present (including `dna/personalization.json` and `dna/base_dna_snapshot.json`)
- SHA-256 manifest matches every file
- `dna/grade.cube` is a valid 33×33×33 (35,937-entry) 3D LUT in `[0, 1]`
- All JSON schemas, `STYLE.md`, `SKILL.md`, `captions.ass`, `lighting_rig.svg`, `report.html`, and `bash -n prompts/ffmpeg_grade_chain.sh` pass cleanly.

## 3. Reading the Style Vault (Progressive Disclosure)

Never dump giant raw JSON blobs into conversation. Read layer by layer:
1. `styles/<slug>/STYLE.md` — L0 card + Personal Signature status + L1 quantitative fingerprint + L2 file map + L3 shot spine.
2. Open only the `dna/*.json` file needed for the question (`director_dna.json`, `personalization.json`, `color_grade.json`, `lighting_camera.json`, `editing_rhythm.json`, `typography_hud.json`, `audio_dna.json`, `shots.json`).
3. Inspect visual proof in `refs/master_storyboard.jpg`, `refs/color_palette.png`, `refs/lighting_rig.svg`, and `refs/audio_profile.png`.

Because `--install-skill` was passed, a dedicated per-style skill (`style-<slug>`) is now installed in `.agents/skills/style-<slug>/SKILL.md` so future conversations can activate that creator's exact (or personalized) style automatically!

## 4. Create a Brand-New Video on ANY Topic in That Style

When the user wants a brand-new video on a new topic matching the reverse-engineered (or personalized) style:

```bash
# Step A: Direct the new video using the ENTIRE Style Vault folder (hero frames + DNA + Personal Signature + STYLE.md)
video-dna direct styles/<slug> \
  --topic "<user's brand-new topic>" \
  --duration 45 \
  -o out/my_new_video

# Step B: Dry-run Gemini Omni 1.2 Flash batches FIRST (free, zero API spend)
video-dna generate out/my_new_video/production_plan.json --dry-run

# Step C: Only AFTER explicit user confirmation, generate & auto-grade with the vault's .cube LUT
video-dna generate out/my_new_video/production_plan.json --execute --grade
```

For manual/hybrid edits or code-rendered motion graphics:
- Grade any footage with: `bash styles/<slug>/prompts/ffmpeg_grade_chain.sh raw.mp4 final.mp4 styles/<slug>/dna/captions.ass`
- Import `styles/<slug>/dna/style_tokens.css` into Remotion or HyperFrames to match exact palette, grain, and easing curves.

## 5. Style Fidelity Checkup (Compare New Video vs Original Style Vault)

```bash
video-dna compare styles/<slug> out/my_new_video/final_graded.mp4 --vlm
```

Reports a **0–100 Style Fidelity Score** across Color/Optics, Lighting Rig, Editing Rhythm, Camera Motion, Audio DNA, and Gemini 4 Carbon Visual Critic — plus concrete deltas to close any remaining gap.

## 6. Ethics & Guardrails

- Never copy or redistribute copyrighted footage, likenesses, voices, or music from a reference video. Use Style Vaults strictly to learn and replicate cinematography, lighting, color science, pacing, and editorial craft on **original** content.
- Always run `--dry-run` and obtain user confirmation before calling `video-dna generate --execute`.
- See `references/gemini4-architecture.md` for detailed Gemini 4 model routing and SDK architecture.
