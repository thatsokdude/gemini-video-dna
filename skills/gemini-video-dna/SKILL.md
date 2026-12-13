---
name: gemini-video-dna
description: >-
  Reverse-engineer any reference video down to every pixel, 3D color LUT, virtual lighting rig,
  camera motion physics, handheld jitter spectrum, editing rhythm, typography, and audio DNA
  using Gemini 4 models (Carbon, Neon, Hydrogen) and Gemini Omni 1.2 Flash. Automatically builds
  a self-contained Style Vault folder and a dedicated per-style Antigravity Skill so you can
  direct, generate, grade, and verify brand-new videos on any topic in that exact creator's style.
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

## 1. Reverse-Engineer a Video into a Self-Contained Style Vault + Skill

```bash
video-dna analyze /path/to/reference.mp4 \
  --name "<short-style-slug>" \
  --tier balanced \
  --install-skill
```

Tier selection (all 100% Gemini 4 native — zero deprecated models or params):
- `--tier ultra`: `gemini-4-carbon` (Global + Synthesis + Critic) + `gemini-4-neon` (Per-Shot `ULTRA_HIGH`) — maximum cinematic accuracy.
- `--tier balanced` *(default)*: `gemini-4-neon` (Global) + `gemini-4-hydrogen` (Per-Shot `ULTRA_HIGH`) + `gemini-4-carbon` (Master Bible Synthesis).
- `--tier fast` (or `--tier free`): `gemini-4-hydrogen` across all passes (supports Google AI Studio free tier).

Agentic Video Understanding (`media_processing="AGENTIC"`) is enabled by default so Gemini 4 dynamically zooms into fast transitions and inspects audio/transcripts on demand. Pass `--static-video` only if you specifically want fixed-FPS static sampling.

## 2. Mandatory Integrity Checkup (Zero-Bug Gate)

Immediately after creating a Style Vault, ALWAYS run the 10-point forensic verifier:

```bash
video-dna verify styles/<short-style-slug>
```

Confirm **10/10 checks PASS**:
- All 22 core vault files present
- SHA-256 manifest matches every file
- `dna/grade.cube` is a valid 33×33×33 (35,937-entry) 3D LUT in `[0, 1]`
- All JSON schemas, `STYLE.md`, `SKILL.md`, `captions.ass`, `lighting_rig.svg`, `report.html`, and `bash -n prompts/ffmpeg_grade_chain.sh` pass cleanly.

## 3. Reading the Style Vault (Progressive Disclosure)

Never dump giant raw JSON blobs into conversation. Read layer by layer:
1. `styles/<slug>/STYLE.md` — L0 card + L1 quantitative fingerprint + L2 file map + L3 shot spine.
2. Open only the `dna/*.json` file needed for the question (`director_dna.json`, `color_grade.json`, `lighting_camera.json`, `editing_rhythm.json`, `typography_hud.json`, `audio_dna.json`, `shots.json`).
3. Inspect visual proof in `refs/master_storyboard.jpg`, `refs/color_palette.png`, `refs/lighting_rig.svg`, and `refs/audio_profile.png`.

Because `--install-skill` was passed, a dedicated per-style skill (`style-<slug>`) is now installed in `.agents/skills/style-<slug>/SKILL.md` so future conversations can activate that creator's exact style automatically!

## 4. Create a Brand-New Video on ANY Topic in That Exact Style

When the user wants a brand-new video on a new topic matching the reverse-engineered style:

```bash
# Step A: Direct the new video using the ENTIRE Style Vault folder (hero frames + DNA + STYLE.md)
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
