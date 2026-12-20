---
name: gemini-video-dna
description: Universal Multimodal Video Reverse-Engineering & Director Style-Cloning Studio (OpenAI GPT-6.3 Astra native video_read + input_audio, Google Gemini 4 Carbon/Neon/Hydrogen + Gemini Omni 1.2 Flash, Anthropic Claude 5.5, and any OpenAI-compatible multimodal model). Works across Antigravity, Codex CLI, Claude Code, OpenCode, and Cursor. Reverse-engineers any reference video down to 3-zone split-tone 33x33x33 .cube 3D LUT, Hollywood Output Blanking, 3D lighting rig, camera physics, dual-polarity CV captions, audio DNA, and Pro NLE exports (CMX 3600 EDL, FCPXML v1.10, DaVinci Resolve recipe, Remotion/HyperFrames TS theme, sellable .stylevault.zip packs). Enforces Pre-Build Personalization Gate, real-footage GitHub sourcing (unlimited-video-asset, yt-dlp, gallery-dl), dynamic 2D/3D/camera/blur GitHub repo discovery, and mandatory 10-second frame-by-frame Proof-of-Fidelity Gate BEFORE installing any per-style Skill.
---

# Universal Video DNA Studio (`gemini-video-dna` v2.0)

Reverse-engineer **any** reference video down to its exact pixel, lighting, optical, motion, editing, typography, and audio DNA — using **OpenAI GPT-6.3 Astra**, **Google Gemini 4**, **Anthropic Claude 5.5**, **any OpenAI-compatible multimodal endpoint**, or **offline local forensics** — and produce a verified Style Vault, Pro NLE Export Pack, sellable `.stylevault.zip` creator bundle, and reusable AI Agent Skill for **Antigravity, OpenAI Codex, Claude Code, OpenCode, and Cursor**.

## Supported Multimodal AI Providers (`--provider`)

| Provider | Flag | Models & Native Multimodal Capabilities | Env Var |
|---|---|---|---|
| **Auto-Detect** | `--provider auto` | Picks highest-capability configured key (`gemini` → `openai` → `anthropic` → `openai-compatible`) | Any |
| **OpenAI GPT-6.3 Astra** | `--provider openai` | `gpt-6.3-astra` — native Responses API `video_read` (`server` via Files API OR `--local-video-read` privacy-preserving client slicing) + native `input_audio` + effort (`low/medium/high/xhigh/max`); fallback `gpt-4.1` / `gpt-4o` | `OPENAI_API_KEY` |
| **Google Gemini 4** | `--provider gemini` | `gemini-4-carbon`, `gemini-4-neon`, `gemini-4-hydrogen` (`MediaProcessing.AGENTIC`, `ULTRA_HIGH`, `ThinkingLevel`) + `gemini-omni-1.2-flash` video generation | `GEMINI_API_KEY` |
| **Anthropic Claude 5.5** | `--provider anthropic` | `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5` (automatic video-to-keyframe-burst adaptation) | `ANTHROPIC_API_KEY` |
| **OpenAI-Compatible** | `--provider openai-compatible` | OpenRouter, Qwen3-VL, Grok Vision, Ollama, vLLM, Azure, Bedrock (`--base-url` + `--model`) | `OPENAI_COMPAT_BASE_URL` / `OPENROUTER_API_KEY` |
| **Offline Local Engine** | `--offline` | Full pixel/LUT/lighting/motion/audio/CV-caption forensics & NLE exports with zero API keys | None |

---

## Mandatory 6-Stage Agent Workflow

### Stage 0 — Environment Check
```bash
video-dna doctor
```

### Stage 1 — Mandatory Pre-Build Personalization Gate (ASK FIRST!)
**BEFORE** running `video-dna analyze` or creating the Style Vault, ask the user:
> *"Before I build your Style Vault and Skill, would you like to add any personal characteristic touches on top of the reference video's style (brand accent color, warmer/cooler Kelvin tint, saturation/contrast/pacing tweak, signature props/motifs, or custom creative rules)? Or answer **No** for **100% exact reference fidelity**."*

- If **No**: pass `--exact`.
- If **Yes**: pass `--accent-color`, `--kelvin-shift`, `--sat-scale`, `--contrast-scale`, `--pace-scale`, `--trait`, `--do-rule`, `--never-rule`, or `--overrides <yaml>`. Every vault keeps `dna/base_dna_snapshot.json` so `video-dna personalize <vault> --reset-to-exact` restores 100% exact fidelity anytime.

### Stage 2 — Reverse-Engineer into a Complete Style Vault + Pro NLE Pack
```bash
# Auto-detect GPT-6.3 Astra / Gemini 4 / Claude 5.5 + live GitHub repo matching
video-dna analyze reference.mp4 --name my-style --provider auto --exact --search-github

# Explicitly use OpenAI GPT-6.3 Astra (native video_read + input_audio)
video-dna analyze reference.mp4 --name my-style --provider openai --tier ultra --exact --search-github

# Keep raw video local with GPT-6.3 Astra client-side video_read slicing
video-dna analyze reference.mp4 --name my-style --provider openai --local-video-read --exact
```

### Stage 3 — Real-Life Media Sourcing & Dynamic 2D/3D GitHub Repo Selection
1. **REAL-LIFE PHOTOS & LIVE-ACTION FOOTAGE (NEVER FAKE IN CODE):**
   - If the reference video contains real-life photography or live-action footage, **NEVER rebuild it in HTML/SVG/Canvas code**.
   - Search and download matching real-world footage/photos using open-source GitHub repos (`thatsokdude/unlimited-video-asset`, `yt-dlp/yt-dlp`, `mikf/gallery-dl`), then grade and master them through `prompts/ffmpeg_grade_chain.sh` (`dna/grade.cube` + grain + vignette + Output Blanking + LUFS).
2. **2D/3D ANIMATIONS, SMOOTH CAMERA & GAUSSIAN BLUR:**
   - Read `dna/toolchain_repos.json` or run:
     ```bash
     video-dna recommend-repos ./styles/my-style --search-github
     video-dna recommend-repos --query "three.js smooth camera orbit" --limit 5
     video-dna recommend-repos --query "webgl gaussian blur bloom shader" --limit 5
     ```
   - Build programmatic 2D/3D scenes in **Remotion** (`remotion-dev/remotion`) or **HyperFrames** (`heygen-com/hyperframes`), importing `nle/remotion_style.ts` and `dna/style_tokens.css` directly.

### Stage 4 — Mandatory 10-Second Frame-by-Frame Proof Gate BEFORE Installing Skill
**DO NOT install the generated per-style `SKILL.md` until a ~10s different-topic proof video passes frame-by-frame verification:**
```bash
# Audit your 10s different-topic video & unlock Skill across all AI agents ONLY on PASS
video-dna proof-check ./styles/my-style \
  --proof-video ./proof_10s_new_topic.mp4 \
  --topic "Artisan Espresso Roasting" \
  --min-score 75 --vlm --provider auto \
  --install-skill-on-pass --agent all

# Or run an automated 10s vault-graded proof check immediately
video-dna proof-check ./styles/my-style --simulate-proof --topic "Artisan Espresso Roasting" --install-skill-on-pass --agent all
```
Inspect `proof/proof_comparison_sheet.jpg` and `proof/proof_audit.json`. If it FAILS, fix the listed discrepancies and re-run.

### Stage 5 — Pro NLE Exports, Sellable Creator Packs & Multi-Agent Install
Every verified Style Vault includes:
- `dna/grade.cube` — 33×33×33 3-zone split-tone CIE LAB 3D LUT
- `nle/timeline.edl` — CMX 3600 EDL (Premiere Pro, DaVinci Resolve, Final Cut, Avid)
- `nle/timeline.fcpxml` — FCPXML v1.10 with shot & beat markers
- `nle/davinci_resolve_recipe.json` — Colorist Lift/Gamma/Gain, Kelvin, Grain, Vignette & LUFS sheet
- `nle/remotion_style.ts` — Drop-in TypeScript style & spring physics module
- `report.html` — Interactive AAA Studio Dashboard

Package & install for buyers or teammates:
```bash
# Export a checksum-verified sellable .stylevault.zip Creator Bundle
video-dna export-pack ./styles/my-style --creator "Your Studio" --license "Commercial Creator License"

# Import, verify 10/10 integrity, and install Skill into Antigravity + Codex + Claude Code + OpenCode + Cursor
video-dna import-pack my-style.stylevault.zip -o ./styles/my-style --install-skill --agent all

# Install core skill across all AI coding agents
video-dna install-skill --agent all
```

### Stage 6 — Quantitative Benchmark Verification
```bash
video-dna benchmark
```
