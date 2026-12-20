# AGENTS.md — Universal Agent Instructions (`gemini-video-dna` v2.0)

This repository is compatible with **OpenAI Codex CLI**, **Claude Code**, **OpenCode**, **Google Antigravity**, **Cursor**, **Windsurf**, and any AI agent supporting the `AGENTS.md` / `SKILL.md` standard.

## What This Project Does
`gemini-video-dna` reverse-engineers any reference video down to pixel-level color science (3-zone split-tone 33×33×33 `.cube` 3D LUT), 3D lighting rig, camera trajectory & handheld jitter FFT, active-frame letterbox/crop, editing rhythm, CV typography/captions, audio DNA (LUFS/BPM/beat-sync), and Pro NLE exports (CMX 3600 EDL, FCPXML v1.10, DaVinci Resolve recipe, Remotion/HyperFrames TypeScript theme).

## Supported Multimodal AI Providers
Always pick the user's configured provider (`--provider auto` auto-detects in priority order):
- `--provider openai` — **OpenAI GPT-6.3 Astra** (`gpt-6.3-astra`) using native OpenAI Responses API `video_read` (both `server` via Files API and `--local-video-read` for privacy-preserving client slicing) + native `input_audio` (`OPENAI_API_KEY`).
- `--provider gemini` — **Google Gemini 4** (`gemini-4-carbon`, `gemini-4-neon`, `gemini-4-hydrogen`, `gemini-omni-1.2-flash`) using native Agentic Video Understanding (`GEMINI_API_KEY`).
- `--provider anthropic` — **Anthropic Claude 5.5** (`claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`) with automatic video-to-keyframe-burst adaptation (`ANTHROPIC_API_KEY`).
- `--provider openai-compatible` — Any OpenAI-compatible multimodal endpoint (`OPENAI_COMPAT_BASE_URL` or `OPENROUTER_API_KEY`, plus `--model <id>`).
- `--offline` — Full deterministic local CV/DSP forensics with zero API keys.

## Mandatory Agent Workflow (Follow Strictly)
1. **Personalization Gate FIRST:** Before building a Style Vault, ask the user if they want any personal tweaks (accent color, Kelvin warmth shift, saturation, signature props/traits, brand rules) OR **100% exact reference fidelity** (`--exact`).
2. **Real-Life Footage Policy:** NEVER fake real-life photos or live-action footage using HTML/SVG/Canvas code. Source matching real videos/photos using `thatsokdude/unlimited-video-asset`, `yt-dlp/yt-dlp`, or `mikf/gallery-dl` and grade them through `prompts/ffmpeg_grade_chain.sh` (`dna/grade.cube`).
3. **2D/3D Animation Repo Matching:** Use `video-dna recommend-repos <vault> --search-github` to pick the optimal open-source GitHub stack for Remotion/HyperFrames, Three.js smooth camera (`camera-controls`, `drei`, `theatre`), Gaussian/Kawase blur (`pmndrs/postprocessing`), GSAP, Motion Canvas, Manim, or `p5.brush`.
4. **Mandatory 10-Second Frame-by-Frame Proof Gate BEFORE Installing Skill:** Run `video-dna proof-check <vault> --proof-video <10s_new_topic.mp4> --install-skill-on-pass --agent <agent>` (or `--simulate-proof`) and inspect `proof/proof_comparison_sheet.jpg`. Never install a reverse-engineered style's `SKILL.md` unless the Proof Gate PASSES.
5. **Pro Creator Packaging:** Use `video-dna export-pack <vault>` to create a checksum-verified `.stylevault.zip` bundle and `video-dna install-skill --agent all` to install skills across Antigravity, Codex, Claude Code, OpenCode, and Cursor.

## Key Verification Commands
```bash
pytest -v
video-dna doctor
video-dna benchmark
```
