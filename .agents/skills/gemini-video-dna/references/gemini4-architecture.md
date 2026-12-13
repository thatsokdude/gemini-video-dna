# Gemini 4 Architecture Reference

`gemini-video-dna` is purpose-built for Google's **Gemini 4** model family and **Gemini Omni 1.2 Flash** using the official `google-genai >= 3.4.0` Python SDK.

## Model Routing Table

| Model ID | Role in `gemini-video-dna` | Supported `thinking_level` | Context / Sync Output |
|---|---|---|---|
| `gemini-4-carbon` | Master Style Bible Synthesis, Global Director Pass (`ultra`), Visual Style Critic | `LOW`, `MEDIUM`, `HIGH` | 1M / 64K |
| `gemini-4-neon` | High-Steerability Shot Cinematography, Camera/Lighting Deep Dive, New-Topic Direction | `LOW`, `MEDIUM`, `HIGH`, `XHIGH` | 1M / 64K |
| `gemini-4-hydrogen` | Fast & Free-Tier Video/Audio Analysis, High-Throughput Shot Triage | `LOW`, `MEDIUM`, `HIGH`, `XHIGH` | 1M / 64K |
| `gemini-omni-1.2-flash` | Native Video Generation & Conversational Editing (up to 15s, native audio, up to 6 ref images) | Interactions API | Up to 15s clip |

> **Strict Hygiene:** Deprecated models (`gemini-4-argon`, Gemini 2.x/3.x) and deprecated sampling parameters (`temperature`, `top_p`, `top_k`) are never sent.

## Multimodal Precision Levers

1. **Agentic Video Understanding (`media_processing=types.MediaProcessing.AGENTIC`)**:
   Instead of flattening a long video into static 1 FPS frames, Gemini 4 dynamically navigates the timeline, inspecting speech transcripts first and zooming into 5–10 FPS windows around fast transitions, whip pans, or graphic animations.
2. **Per-Part Granular Media Resolution (`types.PartMediaResolution`)**:
   - `MEDIA_RESOLUTION_ULTRA_HIGH` on hero keyframes for micro-texture (film grain, halation, specular roll-off, font outlines, bokeh shape).
   - `MEDIA_RESOLUTION_HIGH` on transition motion strips and 3-panel shot contact sheets.
   - `MEDIA_RESOLUTION_MEDIUM` on full-video storyboards.
3. **Deterministic + Perceptual Sensor Fusion**:
   Every Gemini 4 prompt receives exact OpenCV/FFmpeg telemetry (3-way color wheels, Kelvin, lighting stops, optical-flow camera vectors, handheld jitter FFT Hz/RMS, EBU R128 LUFS, BPM, cut-to-beat offsets) so Gemini 4 grounds creative language in verifiable math and flags transcode anomalies explicitly.
