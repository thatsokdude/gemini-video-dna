---
name: gemini-video-dna
description: >-
  Reverse-engineer any reference video down to every pixel, 3D color LUT, virtual lighting rig,
  camera motion physics, handheld jitter spectrum, editing rhythm, typography, and audio DNA
  using Gemini 4 models (Carbon, Neon, Hydrogen) and Gemini Omni 1.2 Flash. Before creating the
  Style Vault folder, asks whether the user wants personal characteristic touches or 100% exact
  fidelity; routes real-life footage/photos to open-source GitHub sourcing repos (unlimited-video-asset,
  yt-dlp, gallery-dl) instead of faking them in code; searches & chooses the best GitHub repos for
  2D/3D animation, smooth camera motion, Gaussian blur/bloom, and rendering in Remotion or HyperFrames;
  and enforces a mandatory 10-second different-topic frame-by-frame Proof-of-Fidelity Gate BEFORE
  locking and installing the per-style Skill. Use when the user asks to reverse-engineer a video,
  clone a video's style/editing/lighting, create a style folder/skill from a video, or make a new
  video in the exact style of a reference video.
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

- **Full Gemini 4 Mode** (recommended): Ensure `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) is configured in the environment. Never ask the user to paste secrets into plain chat.
- **Offline / Zero-Key Mode**: Pass `--offline` to still extract 100% of local pixel forensics, 33×33×33 `.cube` 3D LUT, `lighting_rig.svg`, optical flow, audio LUFS/BPM/beat-sync plot, CV caption detection, `dna/toolchain_repos.json`, `STYLE.md`, `SKILL.md`, and `report.html`.

## 1. MANDATORY Pre-Build Personalization Gate (Ask BEFORE Creating Folder & Skill)

**CRITICAL RULE:** Unless the user has ALREADY explicitly stated either *"keep it 100% exact"* OR already specified their exact personal customizations in their prompt, pause and ask the user BEFORE creating the Style Vault folder:

> *"Before I create the Style Vault folder and build the Skill for this video, would you like to personalize the base reverse-engineered style with any of your own characteristic touches — such as color warmth/saturation shifts, brand accent or caption hex colors, personal signature wardrobe/props/motifs, pacing/lighting tweaks, or custom Do/Never rules? Reply **No** (or **Exact**) and I will lock in the 100% exact reverse-engineered style and details."*

### Branch A — User answers **No** (Exact Reference Fidelity)
Build the Style Vault WITHOUT installing the skill yet (wait for Step 4's 10-second Frame-by-Frame Proof Gate!):

```bash
video-dna analyze /path/to/reference.mp4 \
  --name "<short-style-slug>" \
  --tier balanced \
  --exact \
  --search-github
```

### Branch B — User wants Personal Characteristic Touches (Base Style + Personal Signature)
Pass `--overrides overrides.yaml` or inline flags (`--brand`, `--accent-color`, `--kelvin-shift`, `--sat-scale`, `--trait`, `--do-rule`, `--never-rule`). Untouched exact base DNA stays preserved in `dna/base_dna_snapshot.json`:

```bash
video-dna analyze /path/to/reference.mp4 \
  --name "<short-style-slug>" \
  --tier balanced \
  --search-github \
  --brand "MyChannel" \
  --accent-color "#00F5D4" \
  --kelvin-shift 350 \
  --trait "signature matte-black glasses"
```

## 2. Vault Integrity Checkup (10-Point Verification)

```bash
video-dna verify styles/<short-style-slug>
```

Confirm **10/10 checks PASS** (all 25 core vault files, SHA-256 checksums, valid 33×33×33 `.cube` LUT, JSON schemas, `STYLE.md`, `SKILL.md`, `captions.ass`, `lighting_rig.svg`, `report.html`, `bash -n`).

## 3. Open-Source GitHub Toolchain Selection & Real-Media Sourcing Policy

Inspect `styles/<slug>/dna/toolchain_repos.json` or search GitHub live for specialized effects:

```bash
video-dna recommend-repos styles/<slug> --search-github
# Or search GitHub for a specific visual/camera/shader need:
video-dna recommend-repos styles/<slug> --query "three.js smooth camera orbit spline"
video-dna recommend-repos styles/<slug> --query "webgl gaussian blur bloom bokeh postprocessing"
```

### Mandatory Production Routing Rules (NEVER Violate!)
1. **Real-Life Photos & Live-Action Footage — NEVER Fake With Code:**
   - Do **NOT** draw or approximate real-life people, locations, products, or photography using HTML/Canvas/SVG code.
   - Use open-source GitHub media-sourcing repos (**`thatsokdude/unlimited-video-asset`**, **`yt-dlp/yt-dlp`**, **`mikf/gallery-dl`**) to search and download matching real-world videos and photos for the target topic.
   - Then edit, cut to the vault's exact pacing/transitions, and grade those real clips through `styles/<slug>/prompts/ffmpeg_grade_chain.sh` (`dna/grade.cube` + grain + vignette + LUFS mastering + `dna/captions.ass`) so the real footage matches the reference video's exact style!
2. **2D & 3D Animations, Motion Graphics, Smooth Cameras & Gaussian Blur/Bloom:**
   - Choose the best open-source GitHub repos from `dna/toolchain_repos.json` (plus live `--search-github` discoveries):
     - **Renderers:** `remotion-dev/remotion` (React + Three.js + CSS/WebGL) or `heygen-com/hyperframes` (HTML/CSS/GSAP/p5.brush).
     - **3D Models & Silky Camera Movement:** `mrdoob/three.js`, `pmndrs/react-three-fiber`, `yomotsu/camera-controls`, `pmndrs/drei` (`CameraShake` for handheld jitter FFT match!), `theatre-js/theatre`, `ManimCommunity/manim`.
     - **Gaussian Blur, Bokeh, Bloom & Rich Optics:** `pmndrs/postprocessing` (Kawase/Gaussian blur, DOF bokeh, bloom, halation, grain, vignette), `greensock/GSAP`, `motion-canvas/motion-canvas`, `motiondivision/motion`, `acamposuribe/p5.brush`.
   - Always import `styles/<slug>/dna/style_tokens.css` so colors, grain, and easing curves match the vault.

## 4. MANDATORY Pre-Skill 10-Second Frame-by-Frame Proof-of-Fidelity Gate

**CRITICAL RULE:** BEFORE installing and finalizing the per-style `SKILL.md`, prove frame-by-frame that the reverse-engineered style & editing actually works on a **10-second test video for a DIFFERENT topic**:

1. Build a **10-second proof video** on a different topic using every detail from the Style Vault (sourced real footage via `unlimited-video-asset`/`yt-dlp` OR Remotion/HyperFrames 2D/3D scenes + exact shot cuts/transitions + `prompts/ffmpeg_grade_chain.sh` + `dna/captions.ass`), **OR** run `--simulate-proof` for an automated vault-artifact proof render.
2. Run the **Frame-by-Frame Proof Gate**:

```bash
# Audit your real 10s different-topic proof video frame-by-frame and ONLY install Skill if it PASSES:
video-dna proof-check styles/<slug> \
  --proof-video out/proof_10s.mp4 \
  --topic "<different test topic>" \
  --min-score 78 \
  --vlm \
  --install-skill-on-pass

# Or run the built-in automated 10s vault-artifact proof test:
video-dna proof-check styles/<slug> \
  --simulate-proof \
  --topic "Artisan Coffee Roasting" \
  --duration 10 \
  --min-score 75 \
  --install-skill-on-pass
```

3. **Inspect `styles/<slug>/proof/proof_comparison_sheet.jpg` frame-by-frame** (Left = Reference frames, Middle = 10s Proof frames, Right = Per-frame LAB/Sat/Contrast/Black deltas) and check `styles/<slug>/proof/proof_audit.json`.
   - If the Proof Gate **FAILS** (score below threshold or drifted frames), fix the exact listed discrepancies (LUT/color, letterbox framing, pacing, captions, camera motion, or audio LUFS) and re-run `video-dna proof-check` until it **PASSES** and unlocks/installs `.agents/skills/style-<slug>/SKILL.md`!

## 5. Direct & Produce Full New-Topic Videos in That Verified Style

```bash
video-dna direct styles/<slug> --topic "<user's brand-new topic>" --duration 45 -o out/my_new_video
video-dna generate out/my_new_video/production_plan.json --dry-run
# Only AFTER explicit user approval:
video-dna generate out/my_new_video/production_plan.json --execute --grade
video-dna compare styles/<slug> out/my_new_video/final_graded.mp4 --vlm
```

## 6. Ethics & Guardrails

- Never copy or redistribute copyrighted footage, likenesses, voices, or music from a reference video. Source licensed, CC0, or public-domain media for original topics and credit appropriately.
- Always run `--dry-run` and obtain user confirmation before calling `video-dna generate --execute`.
- See `references/gemini4-architecture.md` for Gemini 4 model routing and SDK architecture.
