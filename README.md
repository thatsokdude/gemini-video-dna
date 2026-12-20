# Video DNA Studio (`gemini-video-dna` v2.0)

> **Universal Multimodal Video Reverse-Engineering & Director Style-Cloning Studio**
> Works with **OpenAI GPT-6.3 Astra** (native `video_read` + `input_audio`), **Google Gemini 4** (`Carbon`, `Neon`, `Hydrogen` + `Gemini Omni 1.2 Flash`), **Anthropic Claude 5.5** (`Opus`, `Sonnet`, `Haiku`), **any OpenAI-compatible multimodal endpoint** (OpenRouter, Qwen3-VL, Grok, Ollama, vLLM), and **100% Offline Local Forensics**.
>
> Ready out-of-the-box for **Google Antigravity**, **OpenAI Codex CLI**, **Claude Code**, **OpenCode**, and **Cursor** (`AGENTS.md`, `CLAUDE.md`, `SKILL.md`, `.cursor/rules/*.mdc`).

[![Tests](https://img.shields.io/badge/tests-passing-10b981.svg)](#verified-6-archetype-benchmark)
[![Benchmark](https://img.shields.io/badge/6--archetype%20benchmark-94.2%2F100%20(51%2F51)-38bdf8.svg)](#verified-6-archetype-benchmark)
[![Version](https://img.shields.io/badge/version-2.0.0-a78bfa.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-f59e0b.svg)](LICENSE)

---

## Why Video Creators, Agencies & AI Builders Choose Video DNA Studio

Drop in **any** reference video and `video-dna` reverse-engineers every pixel, light source, camera trajectory, cut rhythm, caption style, and audio stem into a **self-contained, SHA-256 verified Style Vault** + **Pro NLE Creator Pack** + **Reusable AI Agent Skill** — so you (or your AI agent) can shoot, source, animate, grade, and master brand-new videos on **any topic** in that exact visual & editorial style.

### What Ships Inside Every Style Vault (29+ Verified Artifacts)

| Deliverable | Files Inside Style Vault | Ready For |
|---|---|---|
| **3-Zone Split-Tone 3D LUT** | `dna/grade.cube` (33×33×33 CIE LAB + PCHIP quantile-anchored shadows/midtones/highlights) | DaVinci Resolve, Premiere Pro, Final Cut Pro, CapCut, FFmpeg |
| **Pro NLE Timeline & Colorist Pack** | `nle/timeline.edl` (CMX 3600), `nle/timeline.fcpxml` (v1.10 w/ beat markers), `nle/davinci_resolve_recipe.json` | DaVinci Resolve 19+, Adobe Premiere Pro, Final Cut Pro, Avid |
| **Remotion & HyperFrames Theme** | `nle/remotion_style.ts`, `dna/style_tokens.css`, `dna/captions.ass` | Remotion, HyperFrames, GSAP, Three.js / React Three Fiber |
| **3D Virtual Lighting & Optics** | `refs/lighting_rig.svg`, `refs/color_palette.png`, `dna/lighting_camera.json` (key azimuth, fill ratio, grain, vignette, active letterbox crop) | Filmmakers, 3D Lighting Artists, AI Video Directors |
| **One-Click Mastering Chain** | `prompts/ffmpeg_grade_chain.sh` (3D LUT + grain + vignette + **Hollywood post-grade Output Blanking** + EBU R128 LUFS audio) | Automated batch grading (handles silent & audio-less clips cleanly) |
| **Real-Media & 2D/3D Repo Matcher** | `dna/toolchain_repos.json` (`unlimited-video-asset`, `yt-dlp`, `gallery-dl` for real footage; Three.js, `camera-controls`, `postprocessing`, GSAP, Manim, `p5.brush` for 2D/3D) | Autonomous AI Video Agents |
| **10s Frame-by-Frame Proof Gate** | `proof/proof_comparison_sheet.jpg`, `proof/proof_audit.json` | Unlocks & installs `SKILL.md` **only** after proving new-topic style fidelity |
| **Sellable Creator Bundle** | `video-dna export-pack` → `*.stylevault.zip` (checksum-verified, commercial license metadata) | Gumroad, LemonSqueezy, Agency Client Handoffs |
| **Interactive Studio Report** | `report.html` (dark-mode dashboard with NLE links, storyboard, swatches & 1-click Copy buttons) | Client Reviews & Portfolio Delivery |

---

## Verified 6-Archetype Benchmark (`video-dna benchmark`)

Every release is verified against a **6-archetype ground-truth quantitative benchmark** testing active-frame letterbox cropping, true 3-zone split-tone LUT CIE LAB ΔE error reduction on neutral footage, shot-cut accuracy, dual-polarity CV captions (landscape & 9:16 portrait), audio/silent handling, Pro NLE exports, 10s different-topic Proof Gate passing, and wrong-style rejection margin:

| Archetype | Overall | GT Checks | 10s Proof Score | Wrong-Style Score | Discrimination Margin | LUT ΔE (Pre → Post) | LUT Error Reduction |
|---|---:|---:|---:|---:|---:|---:|---:|
| `teal_orange_cinema_239` (2.39:1 letterbox + split tone) | **92.8** | **9/9** | 85.3 | 68.5 | **+16.8 pts** | `17.6 → 7.6` | **+56.9%** |
| `neon_cyberpunk_fast_cuts` (fast cuts + jitter + captions) | **93.8** | **8/8** | 87.2 | 60.3 | **+26.9 pts** | `30.4 → 12.4` | **+59.1%** |
| `clean_minimalist_motion_2d` (high-key 2D + center text) | **93.9** | **9/9** | 82.6 | 65.7 | **+16.9 pts** | `23.2 → 3.6` | **+84.6%** |
| `vintage_film_lifted_fade` (lifted blacks + grain + vignette) | **94.1** | **9/9** | 83.1 | 73.7 | **+9.4 pts** | `25.6 → 5.2` | **+79.8%** |
| `silent_ai_portrait_916` (9:16 vertical + audio-less + upper text) | **94.8** | **8/8** | 85.2 | 61.5 | **+23.7 pts** | `22.0 → 4.4` | **+80.2%** |
| `moody_lowkey_docu` (low-key chiaroscuro lighting) | **95.7** | **8/8** | 87.6 | 58.4 | **+29.2 pts** | `25.9 → 2.7` | **+89.6%** |
| **Suite Average** | **94.2 / 100** | **51 / 51 (100%)** | **85.2 / 100** | **64.7** | **+20.5 pts** | **Mean −75.0% ΔE** | **+75.0%** |

Run it yourself anytime:
```bash
video-dna benchmark
```

---

## Universal Multimodal AI Provider Matrix

Use **any** multimodal AI model that can see video/images and hear audio — or run 100% locally with `--offline`:

```bash
# Auto-detect best configured provider (Gemini 4 -> GPT-6.3 Astra -> Claude 5.5 -> OpenAI-Compatible)
video-dna analyze ref.mp4 --name my-style --provider auto --exact --search-github

# OpenAI GPT-6.3 Astra (native Responses API video_read + input_audio, effort low/medium/high/xhigh/max)
export OPENAI_API_KEY="sk-..."
video-dna analyze ref.mp4 --name my-style --provider openai --tier ultra --exact

# OpenAI GPT-6.3 Astra with LOCAL privacy-preserving video_read (raw MP4 never leaves your machine!)
video-dna analyze ref.mp4 --name my-style --provider openai --local-video-read --exact

# Google Gemini 4 (Agentic Video Understanding + ULTRA_HIGH hero frames + Gemini Omni 1.2 Flash)
export GEMINI_API_KEY="..."
video-dna analyze ref.mp4 --name my-style --provider gemini --tier ultra --exact

# Anthropic Claude 5.5 (claude-opus-5-5 / claude-sonnet-5-5 / claude-haiku-5-5)
export ANTHROPIC_API_KEY="sk-ant-..."
video-dna analyze ref.mp4 --name my-style --provider anthropic --tier balanced --exact

# Any OpenAI-Compatible Multimodal Endpoint (OpenRouter, Qwen3-VL, Grok, Ollama, vLLM, Azure, Bedrock)
export OPENAI_COMPAT_BASE_URL="https://openrouter.ai/api/v1"
export OPENAI_COMPAT_API_KEY="sk-or-..."
video-dna analyze ref.mp4 --name my-style --provider openai-compatible --model "qwen/qwen3-vl-max" --exact
```

---

## Quick Start & One-Command Multi-Agent Install

### 1. Install
```bash
git clone https://github.com/thatsokdude/gemini-video-dna.git
cd gemini-video-dna
pip install -e .
video-dna doctor
```

### 2. Install the Skill into Your AI Coding Agent (Antigravity, Codex, Claude Code, OpenCode, Cursor)
```bash
# Install into ALL major AI coding agents at once!
video-dna install-skill --agent all

# Or target a specific agent (add --global for user-wide home install):
video-dna install-skill --agent codex
video-dna install-skill --agent claude
video-dna install-skill --agent opencode
video-dna install-skill --agent antigravity
video-dna install-skill --agent cursor
```

### 3. Reverse-Engineer, Personalize (Optional), Proof-Check & Export a Sellable Pack
```bash
# 1. Analyze with interactive Personalization Gate (or pass --exact for 100% fidelity)
video-dna analyze reference.mp4 --name midnight-cinema --interactive --search-github

# 2. Discover the best open-source GitHub repos for real footage, 3D smooth camera, or Gaussian blur
video-dna recommend-repos ./styles/midnight-cinema --search-github
video-dna recommend-repos --query "three.js smooth camera movement" --limit 5

# 3. Mandatory 10s different-topic frame-by-frame Proof Gate (unlocks & installs Skill ONLY on PASS)
video-dna proof-check ./styles/midnight-cinema \
  --simulate-proof \
  --topic "Artisan Espresso Roasting" \
  --install-skill-on-pass --agent all

# 4. Package into a portable, sellable .stylevault.zip Creator Product Bundle
video-dna export-pack ./styles/midnight-cinema --creator "Your Studio" --license "Commercial License"

# 5. Direct a brand-new video on any topic using the verified Style Vault
video-dna direct ./styles/midnight-cinema --topic "Why mechanical watches beat smartwatches" --duration 45
```

---

## Full CLI Reference

| Command | Description |
|---|---|
| `video-dna analyze <video>` | Reverse-engineer a video into a 29-file Style Vault + 3D LUT + Pro NLE Pack + HTML Report |
| `video-dna recommend-repos [vault]` | Match & live-search GitHub repos for real-footage sourcing (`unlimited-video-asset`, `yt-dlp`, `gallery-dl`) & 2D/3D/camera/blur stacks |
| `video-dna proof-check <vault>` | Mandatory 10s different-topic frame-by-frame Proof Gate (unlocks & installs `SKILL.md` only on PASS) |
| `video-dna personalize <vault>` | Layer personal brand colors/Kelvin/traits onto a Style Vault, or `--reset-to-exact` |
| `video-dna direct <vault> --topic "..."` | Direct a new-topic shotlist + production routing plan in the vault's exact style |
| `video-dna generate <plan.json>` | Dry-run or execute Gemini Omni 1.2 Flash video batches + auto-apply `ffmpeg_grade_chain.sh` |
| `video-dna compare <ref> <candidate>` | Quantitative + multimodal visual critic style fidelity score (0–100) |
| `video-dna export-pack <vault>` | Package a verified Style Vault into a portable, sellable `.stylevault.zip` Creator Bundle |
| `video-dna import-pack <pack.zip>` | Safely unpack (zip-slip guarded), verify 10/10 integrity, and install Skill into any/all AI agents |
| `video-dna benchmark` | Run the 6-archetype ground-truth quantitative reverse-engineering benchmark suite |
| `video-dna verify <vault>` | Run 10-point SHA-256, 3D LUT, frontmatter, FFmpeg syntax, ASS, SVG & NLE integrity checkup |
| `video-dna doctor [--live]` | Check Python, FFmpeg, Gemini 4, GPT-6.3 Astra, Claude 5.5, OpenAI-compat & installed agent skills |
| `video-dna install-skill --agent <target>` | Install core or per-style Skill into `antigravity`, `codex`, `claude`, `opencode`, `cursor`, or `all` |
| `video-dna list-styles` | List all local Style Vaults |

---

## Architecture & Development

```bash
pytest -v
video-dna doctor
video-dna benchmark
```

MIT Licensed — free for personal and commercial creator use.
