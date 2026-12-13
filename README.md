<div align="center">

# `gemini-video-dna`

**Gemini 4-Native Video Reverse-Engineering & Director Style-Cloning Engine**

Reverse-engineer any video down to every pixel, 3D color LUT, virtual lighting rig, camera trajectory, handheld jitter spectrum, cut-to-beat rhythm, typography token, and audio mix — then auto-generate a **self-contained Style Vault + Antigravity Skill** to direct, generate, grade, and verify **brand-new videos on any topic** as if the original creator and editor made them.

[![License: MIT](https://img.shields.io/badge/License-MIT-38bdf8.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-%E2%89%A53.10-blue.svg)](pyproject.toml)
[![Gemini 4 Native](https://img.shields.io/badge/Gemini%204-Carbon%20%7C%20Neon%20%7C%20Hydrogen-8b5cf6.svg)](skills/gemini-video-dna/references/gemini4-architecture.md)
[![Gemini Omni](https://img.shields.io/badge/Video%20Gen-Gemini%20Omni%201.2%20Flash-10b981.svg)](skills/gemini-video-dna/references/gemini4-architecture.md)
[![Antigravity Skill](https://img.shields.io/badge/Agent-Antigravity%20%7C%20Claude%20Code%20%7C%20Codex-f59e0b.svg)](skills/gemini-video-dna/SKILL.md)

</div>

---

## Why `gemini-video-dna`?

Most video analyzers stop at a text summary or a literal shot-for-shot swap of the exact same video. **`gemini-video-dna`** goes further by combining **deterministic pixel/signal forensics** with **100% Gemini 4-native multimodal intelligence**:

| Capability | What `gemini-video-dna` Extracts & Produces |
|---|---|
| **100% Gemini 4 Native** | Built directly on `google-genai >= 3.4` for **`gemini-4-carbon`**, **`gemini-4-neon`**, and **`gemini-4-hydrogen`**. Uses **Agentic Video Understanding** (`MediaProcessing.AGENTIC`), per-part **`ULTRA_HIGH` `media_resolution`** on hero keyframes, native **`ThinkingConfig(thinking_level=...)`**, zero deprecated params, and **`gemini-omni-1.2-flash`** video generation & conversational editing. |
| **Pixel-Level Color & Optics Science** | Extracts 3-way lift/gamma/gain RGB wheels, CIE LAB tonal distribution, 8-color perceptual palette, 11-point tone curve, film grain sigma, bloom/halation glow, chromatic aberration, radial vignette — and exports a real **33×33×33 `.cube` 3D LUT** + one-click **FFmpeg grade script**. |
| **3D Virtual Lighting & Lens Rig** | Measures key azimuth/elevation, key-to-fill contrast ratio in EV stops, shadow penumbra softness, subject vs. background Kelvin temperature split, rim lights, practicals, and shallow DOF bokeh ratio — and renders a crisp top-down **`lighting_rig.svg`** studio blueprint. |
| **Camera Physics & Handheld Jitter FFT** | Dense optical-flow pan/tilt/dolly/roll/parallax decomposition + **FFT micro-jitter spectrum** (Hz & RMS) distinguishing locked tripods, silk gimbals, subtle handheld breathe, and energetic vlog shake, plus speed-ramp detection. |
| **Editing Rhythm & Audio DNA** | Shot-length distributions (hook vs. body vs. outro), transition taxonomy, EBU R128 integrated LUFS / LRA / True Peak, BPM & beat grid, **millisecond cut-to-beat sync histogram**, spectral tilt, SFX transients, and **`audio_profile.png`** timeline plot. |
| **Self-Contained Style Vault + Auto-Generated Skill** | Saves **everything** an AI agent needs into `styles/<slug>/` AND auto-generates a ready-to-install **per-style Antigravity Skill** (`SKILL.md` → `.agents/skills/style-<slug>/SKILL.md`) so future sessions automatically direct new videos in that exact creator's style. |
| **Real-Footage Sourcing & Dynamic GitHub Repo Matcher** | **Never fakes real-life photos/videos with code:** routes live-action & photo shots to open-source media-sourcing repos (`thatsokdude/unlimited-video-asset`, `yt-dlp/yt-dlp`, `mikf/gallery-dl`) and grades them through the Vault LUT. For 2D/3D animations, smooth 3D camera moves, and Gaussian blur/bloom, dynamically matches & live-searches GitHub (`video-dna recommend-repos --search-github`) for **Remotion**, **HyperFrames**, `three.js`, `camera-controls`, `postprocessing`, `GSAP`, `motion-canvas`, etc. |
| **Pre-Build Personalization Gate** | Before building the Style Vault & Skill, asks if you want to layer your own **personal characteristic signature** (warmer/cooler color shift baked into the `.cube` LUT, brand accent & caption colors, signature wardrobe/props/motifs, pacing/lighting tweaks, custom Do/Never rules) onto the base style — or answer **No** (`--exact`) to preserve 100% exact reference fidelity. Untouched base DNA is always kept in `dna/base_dna_snapshot.json` so you can remix or `--reset-to-exact` anytime. |
| **Pre-Skill 10s Frame-by-Frame Proof Gate** | Before locking/installing the Style Skill, tests a **10-second different-topic proof video** frame-by-frame (`video-dna proof-check`), renders a side-by-side **`proof/proof_comparison_sheet.jpg`** strip across 7 fidelity dimensions (+ optional `gemini-4-carbon` critic), and unlocks `SKILL.md` installation **only when it passes**. |
| **10-Point Verifier & Style Fidelity Scorer** | Built-in `video-dna doctor`, `video-dna verify <vault>` (SHA-256 manifest, `.cube` LUT validation, `bash -n`, frontmatter/JSON checks), and **`video-dna compare`** scoring newly created videos **0–100** against the original Style Vault. |

---

## Quick Start

### 1. Install in Antigravity (Recommended)

```bash
# Add skill directly to Antigravity
npx skills add thatsokdude/gemini-video-dna -g -a antigravity -y

# Install CLI package (requires Python 3.10+ and ffmpeg)
pip install "git+https://github.com/thatsokdude/gemini-video-dna.git"
```

Or simply tell Antigravity / Claude Code / Codex:
```text
Install https://github.com/thatsokdude/gemini-video-dna, reverse-engineer /path/to/reference.mp4 into a Style Vault + Skill, run the 10s frame-by-frame proof check, and then direct a new 45s video about [my topic] in that exact style.
```

### 2. Local Clone & One-Command Setup

```bash
git clone https://github.com/thatsokdude/gemini-video-dna.git
cd gemini-video-dna
bash scripts/install.sh
```

Set your Gemini API key for full Gemini 4 + Gemini Omni mode (or pass `--offline` for zero-key local forensics):

```bash
export GEMINI_API_KEY="your-api-key"
video-dna doctor --live
```

---

## Core Workflow

### Step 1 — Reverse-Engineer Any Video into a Style Vault (Exact or Personalized)

```bash
# Interactive mode: previews base DNA & asks if you want to personalize before building the Vault
video-dna analyze reference.mp4 --name cinema-noir --tier balanced --interactive --search-github

# Exact mode (user answered "No" to changes — 100% exact reverse-engineered fidelity):
video-dna analyze reference.mp4 --name cinema-noir --tier balanced --exact --search-github

# Personalized mode (base reverse-engineered style + your personal characteristic signature):
video-dna analyze reference.mp4 --name my-cinema-noir --tier balanced --search-github \
  --brand "MyStudio" \
  --accent-color "#00F5D4" \
  --kelvin-shift 350 \
  --trait "signature matte-black glasses" \
  --trait "warm practical desk lamp in background left" \
  --do-rule "Always punch in 8% on key thesis sentence"
```

You can also personalize or reset any existing Style Vault later without re-running Gemini 4:

```bash
video-dna personalize styles/cinema-noir --accent-color "#FF5500" --trait "neon desk sign" --reinstall-skill
video-dna personalize styles/cinema-noir --reset-to-exact --reinstall-skill
```

Tier presets:
- `--tier ultra` — `gemini-4-carbon` (Global + Bible Synthesis) + `gemini-4-neon` (Per-Shot `ULTRA_HIGH`)
- `--tier balanced` *(default)* — `gemini-4-neon` (Global) + `gemini-4-hydrogen` (Per-Shot `ULTRA_HIGH`) + `gemini-4-carbon` (Bible Synthesis)
- `--tier fast` / `--tier free` — `gemini-4-hydrogen` across all passes (works on Google AI Studio Free Tier)
- `--offline` — 100% local pixel, 3D LUT, lighting rig, optical-flow, CV caption, and audio forensics with zero API calls

### Step 2 — Choose Best Open-Source GitHub Repos & Verify Vault Integrity

```bash
video-dna verify styles/cinema-noir
video-dna recommend-repos styles/cinema-noir --search-github
video-dna recommend-repos styles/cinema-noir --query "three.js smooth camera movement postprocessing gaussian blur"
```

### Step 3 — Mandatory 10-Second Frame-by-Frame Proof Gate (Before Installing Skill)

```bash
# Audit your 10s different-topic proof video frame-by-frame & unlock/install Skill ONLY on PASS:
video-dna proof-check styles/cinema-noir \
  --proof-video out/proof_10s.mp4 \
  --topic "Artisan Espresso Extraction" \
  --min-score 78 \
  --vlm \
  --install-skill-on-pass

# Or run the built-in automated 10s vault-artifact proof test:
video-dna proof-check styles/cinema-noir --simulate-proof --topic "Artisan Coffee Roasting" --install-skill-on-pass
```

### Step 4 — Direct & Produce a Brand-New Video on ANY Topic in That Verified Style

```bash
# Direct a brand-new video using everything in the Style Vault folder
video-dna direct styles/cinema-noir \
  --topic "Why mechanical watches still outlast smartwatches" \
  --duration 45 \
  -o out/watches_reel

# Preview Gemini Omni 1.2 Flash generation batches safely (zero spend)
video-dna generate out/watches_reel/production_plan.json --dry-run

# Generate + automatically apply the vault's 3D .cube LUT, grain, vignette & LUFS mastering
video-dna generate out/watches_reel/production_plan.json --execute --grade

# Final 0-100 style fidelity audit
video-dna compare styles/cinema-noir out/watches_reel/final_graded.mp4 --vlm
```

---

## Inside a Generated Style Vault (`styles/<slug>/`)

Every reverse-engineered video produces a portable, SHA-256 verified Style Vault folder containing everything a Gemini 4 model, Antigravity agent, Remotion/HyperFrames project, or FFmpeg pipeline needs:

```text
styles/<slug>/
├── STYLE.md                        # Layered L0/L1/L2/L3 Director's Manifest (progressive disclosure)
├── SKILL.md                        # Auto-generated Antigravity Skill for THIS exact style
├── report.html                     # Interactive dark-mode visual dossier
├── manifest.json                   # Schema metadata + SHA-256 checksums for every file
├── dna/
│   ├── director_dna.json           # Master Style Bible, hook mechanics, narrative arc, Do/Never rules
│   ├── personalization.json        # Personal characteristic overrides & deltas (or exact fidelity record)
│   ├── base_dna_snapshot.json      # Untouched exact reverse-engineered baseline (for remix/reset)
│   ├── toolchain_repos.json        # Matched + live-discovered GitHub repos (sourcing, 2D/3D, blur, Remotion/HyperFrames)
│   ├── color_grade.json            # 3-way wheels, LAB palette, tone curve, grain/halation/vignette
│   ├── grade.cube                  # Standards-compliant 33x33x33 3D LUT (FFmpeg / Resolve / Premiere)
│   ├── lighting_camera.json        # 3D lighting rig + optical flow + handheld jitter FFT
│   ├── editing_rhythm.json         # Shot duration stats, transitions, beat-sync offsets
│   ├── typography_hud.json         # Caption font, stroke, animation, safe zones & HUD specs
│   ├── captions.ass                # Styled ASS subtitle template ready for FFmpeg burn-in
│   ├── style_tokens.css            # CSS custom properties for Remotion / HyperFrames overlays
│   ├── audio_dna.json              # EBU R128 LUFS, BPM, beat sync, spectral balance, SFX map
│   ├── shots.json                  # Shot-by-shot cinematography & reusable style-template prompts
│   └── production_forensics.json   # Container/AIGC metadata & production-method verdict
├── refs/
│   ├── master_storyboard.jpg       # Annotated contact sheet across all shots
│   ├── color_palette.png           # Dominant swatches + Luma tone curve plot
│   ├── lighting_rig.svg            # Top-down 2D studio lighting & camera diagram
│   ├── audio_profile.png           # Waveform + RMS + beat grid + cut markers
│   ├── keyframes/                  # ULTRA_HIGH hero frames, first/mid/last & 3-up contact sheets
│   └── motion_strips/              # 12 FPS transition strips around cuts
├── proof/                          # Generated by `video-dna proof-check`
│   ├── proof_comparison_sheet.jpg  # Side-by-side Reference vs 10s Proof frame-by-frame strip
│   └── proof_audit.json            # Per-frame LAB deltas, 7-dimension scores & PASS/FAIL gate
└── prompts/
    ├── new_topic_director.md       # Ready-to-run Gemini 4 director prompt pack
    ├── gemini_omni_prompts.json    # Gemini Omni 1.2 Flash recipes + reference-image slots
    └── ffmpeg_grade_chain.sh       # Executable 3D LUT + grain + vignette + LUFS mastering script
```

---

## CLI Reference

| Command | Description |
|---|---|
| `video-dna analyze <video>` | Reverse-engineer a video into a Style Vault (`--interactive`, `--exact`, `--overrides`, `--search-github`) |
| `video-dna recommend-repos [vault]` | Recommend & live-search best GitHub repos for real-footage sourcing and 2D/3D/shader rendering |
| `video-dna proof-check <vault>` | Run 10s different-topic frame-by-frame Proof-of-Fidelity Gate (`--proof-video` or `--simulate-proof`, `--install-skill-on-pass`) |
| `video-dna personalize <vault>` | Layer personal color/characteristic tweaks onto an existing Style Vault (or `--reset-to-exact`) |
| `video-dna direct <vault> --topic "..."` | Direct a brand-new video on a new topic using the entire Style Vault |
| `video-dna generate <plan.json>` | Dry-run (`--dry-run`) or execute (`--execute --grade`) Gemini Omni 1.2 Flash batches |
| `video-dna compare <ref> <candidate>` | Score style fidelity 0–100 across Color, Lighting, Pacing, Motion, Audio (+ `--vlm`) |
| `video-dna verify <vault>` | Run 10-point forensic integrity & SHA-256 checkup on a Style Vault |
| `video-dna doctor [--live]` | Verify Python, FFmpeg, `google-genai` Gemini 4 SDK, and API credentials |
| `video-dna install-skill [--vault <dir>]` | Install core skill or a Style Vault's generated skill into Antigravity |
| `video-dna list-styles [dir]` | List all Style Vaults in a folder |

---

## Responsible Use

`gemini-video-dna` is built for learning cinematography, lighting, color grading, pacing, and editorial craft — and applying those techniques to **original** topics and assets you own. Never reuse another creator's footage, likeness, voice, or copyrighted music without permission.

## License

MIT License — see [LICENSE](LICENSE).
