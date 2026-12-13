"""100% Gemini 4-native API client built on official google-genai >= 3.4.0.

Key Gemini 4 capabilities leveraged natively:
- Multi-tier Gemini 4 routing (gemini-4-carbon, gemini-4-neon, gemini-4-hydrogen)
- Agentic Video Understanding (`media_processing=types.MediaProcessing.AGENTIC`)
- Per-part granular `media_resolution` (`ULTRA_HIGH` for hero texture/lighting/font
  frames, `HIGH` for motion strips, `MEDIUM` for overview storyboards)
- Native `ThinkingConfig(thinking_level=types.ThinkingLevel.<LEVEL>)`
- Zero deprecated parameters (never passes temperature, top_p, or top_k)
- Automatic Files API upload for large videos with guaranteed cleanup
- Native `gemini-omni-1.2-flash` Interactions API support for video generation & editing
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from .models import (
    GEMINI_OMNI_MODEL,
    MediaResolutionStr,
    ThinkingLevelStr,
    clamp_thinking_level,
    validate_gemini4_model,
)

INLINE_VIDEO_LIMIT_BYTES = 18 * 1024 * 1024  # Upload via Files API above 18 MB


class Gemini4Error(RuntimeError):
    """Raised on Gemini 4 API configuration or invocation failures."""


def get_api_key() -> str:
    return (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()


def is_configured() -> bool:
    return bool(get_api_key())


def _to_part_resolution(level: MediaResolutionStr | None) -> types.PartMediaResolution | None:
    if not level:
        return None
    mapping = {
        "LOW": types.PartMediaResolutionLevel.MEDIA_RESOLUTION_LOW,
        "MEDIUM": types.PartMediaResolutionLevel.MEDIA_RESOLUTION_MEDIUM,
        "HIGH": types.PartMediaResolutionLevel.MEDIA_RESOLUTION_HIGH,
        "ULTRA_HIGH": types.PartMediaResolutionLevel.MEDIA_RESOLUTION_ULTRA_HIGH,
    }
    enum_val = mapping.get(level.upper())
    if enum_val is None:
        return None
    return types.PartMediaResolution(level=enum_val)


def _to_thinking_level(level: ThinkingLevelStr) -> types.ThinkingLevel:
    mapping = {
        "LOW": types.ThinkingLevel.LOW,
        "MEDIUM": types.ThinkingLevel.MEDIUM,
        "HIGH": types.ThinkingLevel.HIGH,
        "XHIGH": types.ThinkingLevel.XHIGH,
    }
    return mapping[level]


def parse_json_response(text: str) -> dict[str, Any]:
    """Robustly extract the top-level JSON object from a Gemini 4 response."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text or "", flags=re.I).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned).strip()
    if not cleaned:
        raise ValueError("Empty response text from Gemini 4 model")
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    pos = cleaned.find("{")
    last_obj: dict[str, Any] | None = None
    while pos != -1:
        try:
            candidate, end = decoder.raw_decode(cleaned, pos)
            if isinstance(candidate, dict):
                last_obj = candidate
            pos = cleaned.find("{", end)
        except ValueError:
            pos = cleaned.find("{", pos + 1)
    if last_obj is None:
        raise ValueError(f"Could not parse JSON object from Gemini 4 response: {cleaned[:240]!r}")
    return last_obj


@dataclass
class MediaAttachment:
    path: Path
    mime_type: str
    resolution: MediaResolutionStr | None = None
    agentic_video: bool = False
    video_fps: float | None = None
    start_offset: str | None = None
    end_offset: str | None = None


class Gemini4Client:
    """Native Gemini 4 & Gemini Omni client using google-genai >= 3.4.0."""

    def __init__(self, api_key: str | None = None):
        key = (api_key or get_api_key()).strip()
        if not key:
            raise Gemini4Error(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. "
                "Export GEMINI_API_KEY to enable Gemini 4 analysis, or pass --offline for local forensics."
            )
        self.api_key = key
        self.client = genai.Client(api_key=key)

    def _upload_file_and_wait(self, path: Path, mime_type: str, timeout_s: float = 600.0) -> Any:
        uploaded = self.client.files.upload(file=str(path), config={"mime_type": mime_type})
        t0 = time.monotonic()
        while getattr(uploaded, "state", None) and str(uploaded.state).upper().endswith("PROCESSING"):
            if time.monotonic() - t0 > timeout_s:
                self._safe_delete(uploaded)
                raise Gemini4Error(f"Timed out waiting for Gemini Files API processing: {path.name}")
            time.sleep(2.0)
            uploaded = self.client.files.get(name=uploaded.name)
        state_str = str(getattr(uploaded, "state", "ACTIVE")).upper()
        if "FAILED" in state_str:
            self._safe_delete(uploaded)
            raise Gemini4Error(f"Gemini Files API failed to process {path.name}: {state_str}")
        return uploaded

    def _safe_delete(self, uploaded_file: Any) -> None:
        name = getattr(uploaded_file, "name", None)
        if not name:
            return
        try:
            self.client.files.delete(name=name)
        except Exception:
            pass

    def _build_part(
        self,
        item: MediaAttachment,
        uploaded_registry: list[Any],
    ) -> types.Part:
        p = Path(item.path)
        is_video = item.mime_type.startswith("video/")
        size = p.stat().st_size

        video_meta: types.VideoMetadata | None = None
        if is_video and not item.agentic_video and (item.video_fps or item.start_offset or item.end_offset):
            video_meta = types.VideoMetadata(
                fps=item.video_fps,
                start_offset=item.start_offset,
                end_offset=item.end_offset,
            )

        media_proc = types.MediaProcessing.AGENTIC if (is_video and item.agentic_video) else None
        part_res = _to_part_resolution(item.resolution)

        if is_video and (item.agentic_video or size > INLINE_VIDEO_LIMIT_BYTES):
            up = self._upload_file_and_wait(p, item.mime_type)
            uploaded_registry.append(up)
            return types.Part(
                file_data=types.FileData(file_uri=up.uri, mime_type=up.mime_type or item.mime_type),
                media_resolution=part_res,
                media_processing=media_proc,
                video_metadata=video_meta,
            )

        return types.Part(
            inline_data=types.Blob(data=p.read_bytes(), mime_type=item.mime_type),
            media_resolution=part_res,
            media_processing=media_proc,
            video_metadata=video_meta,
        )

    def generate_json(
        self,
        *,
        model: str,
        prompt: str,
        media: list[MediaAttachment] | None = None,
        system_instruction: str | None = None,
        thinking_level: ThinkingLevelStr = "HIGH",
        max_output_tokens: int = 16384,
        use_streaming: bool = False,
    ) -> dict[str, Any]:
        """Run a Gemini 4 multimodal JSON generation request with strict Gemini 4 config."""
        validate_gemini4_model(model)
        safe_thinking = clamp_thinking_level(model, thinking_level)

        uploaded_files: list[Any] = []
        try:
            parts: list[types.Part] = []
            for item in media or []:
                parts.append(self._build_part(item, uploaded_files))
            parts.append(types.Part(text=prompt))

            budget = max(4096, max_output_tokens)
            max_ceiling = 65_536

            for _attempt in range(2):
                # Strictly Gemini 4 compliant: ThinkingConfig + response_mime_type, NO deprecated temperature/top_p/top_k
                config = types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    thinking_config=types.ThinkingConfig(
                        thinking_level=_to_thinking_level(safe_thinking),
                        include_thoughts=False,
                    ),
                    response_mime_type="application/json",
                    max_output_tokens=budget,
                )
                content = types.Content(role="user", parts=parts)

                agentic_trace: list[dict[str, Any]] = []
                if use_streaming:
                    chunks: list[str] = []
                    finish_reason = ""
                    for chunk in self.client.models.generate_content_stream(
                        model=model, contents=[content], config=config
                    ):
                        if getattr(chunk, "text", None):
                            chunks.append(chunk.text)
                        cands = getattr(chunk, "candidates", None) or []
                        if cands:
                            if getattr(cands[0], "finish_reason", None):
                                finish_reason = str(cands[0].finish_reason)
                            self._collect_agentic_trace(cands[0], agentic_trace)
                    text = "".join(chunks)
                else:
                    resp = self.client.models.generate_content(
                        model=model, contents=[content], config=config
                    )
                    text = getattr(resp, "text", "") or ""
                    cands = getattr(resp, "candidates", None) or []
                    finish_reason = str(getattr(cands[0], "finish_reason", "")) if cands else ""
                    if cands:
                        self._collect_agentic_trace(cands[0], agentic_trace)

                try:
                    parsed = parse_json_response(text)
                    parsed["_gemini4_meta"] = {
                        "model": model,
                        "thinking_level": safe_thinking,
                        "agentic_nav_steps": len(agentic_trace),
                    }
                    return parsed
                except ValueError:
                    if "MAX_TOKENS" in finish_reason.upper() and budget < max_ceiling:
                        budget = min(max_ceiling, budget * 2)
                        continue
                    raise
            raise Gemini4Error(f"Gemini 4 model {model} failed to produce complete JSON within max_output_tokens={budget}")
        finally:
            for up in uploaded_files:
                self._safe_delete(up)

    @staticmethod
    def _collect_agentic_trace(candidate: Any, trace: list[dict[str, Any]]) -> None:
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or []
        for pt in parts:
            tc = getattr(pt, "tool_call", None)
            if tc is not None:
                trace.append({"tool_call": str(tc)[:200]})

    def generate_omni_video(
        self,
        *,
        prompt: str,
        reference_images: list[Path] | None = None,
        previous_interaction_id: str | None = None,
        out_path: str | Path,
    ) -> dict[str, Any]:
        """Generate or conversationally edit a video using Gemini Omni 1.2 Flash Interactions API."""
        import base64

        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        input_items: list[dict[str, Any]] = []
        for img_path in (reference_images or [])[:6]:
            p = Path(img_path)
            if p.is_file():
                mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
                input_items.append(
                    {
                        "type": "image",
                        "mime_type": mime,
                        "data": base64.b64encode(p.read_bytes()).decode("ascii"),
                    }
                )
        input_items.append({"type": "text", "text": prompt})

        kwargs: dict[str, Any] = {
            "model": GEMINI_OMNI_MODEL,
            "input": input_items if reference_images else prompt,
        }
        if previous_interaction_id:
            kwargs["previous_interaction_id"] = previous_interaction_id

        interaction = self.client.interactions.create(**kwargs)
        interaction_id = getattr(interaction, "id", "")

        # Extract generated video bytes from interaction outputs
        saved_video = False
        outputs = getattr(interaction, "outputs", None) or []
        for item in outputs:
            mime = str(getattr(item, "mime_type", "") or getattr(item, "type", "")).lower()
            data = getattr(item, "data", None)
            if data and ("video" in mime or "mp4" in mime):
                raw = base64.b64decode(data) if isinstance(data, str) else bytes(data)
                out.write_bytes(raw)
                saved_video = True
                break

        return {
            "model": GEMINI_OMNI_MODEL,
            "interaction_id": interaction_id,
            "output_path": str(out) if saved_video else "",
            "saved": saved_video,
        }

    def ping_model(self, model: str = "gemini-4-hydrogen") -> dict[str, Any]:
        """Lightweight liveness check confirming Gemini 4 API access."""
        validate_gemini4_model(model)
        t0 = time.monotonic()
        resp = self.client.models.generate_content(
            model=model,
            contents="Reply with OK.",
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
                max_output_tokens=64,
            ),
        )
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
        return {
            "ok": True,
            "model": model,
            "latency_ms": elapsed_ms,
            "reply": (getattr(resp, "text", "") or "").strip()[:40],
        }
