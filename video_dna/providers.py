"""Universal Multimodal AI Provider Engine.

Supports every frontier multimodal model that can see video/images and hear audio:
- Google Gemini 4 (``gemini-4-carbon``, ``gemini-4-neon``, ``gemini-4-hydrogen``) via native ``google-genai``
- OpenAI GPT-6.3 Astra (``gpt-6.3-astra``) via official OpenAI Responses API:
  * Native ``video_read`` tool (both ``execution="server"`` via Files API and ``execution="client"`` local slicing)
  * Native ``input_audio`` (inline base64 data URL or Files API)
  * Native ``input_image`` with high-detail inspection
  * Reasoning effort levels (``low`` | ``medium`` | ``high`` | ``xhigh`` | ``max``)
- Anthropic Claude 5.5 (``claude-opus-5-5``, ``claude-sonnet-5-5``, ``claude-haiku-5-5``) via Messages API
  with automatic video-to-keyframe-burst adaptation
- Any OpenAI-Compatible multimodal endpoint (OpenRouter, Qwen3-VL, Grok Vision, Ollama, vLLM, Bedrock)

Zero extra third-party SDKs required for OpenAI / Anthropic / OpenAI-Compatible: uses Python stdlib HTTP
with clean multipart uploads, retries, and guaranteed remote file cleanup.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .gemini4_client import Gemini4Client, MediaAttachment, is_configured as gemini_is_configured, parse_json_response
from .models import (
    ANTHROPIC_MODELS,
    GEMINI4_MODELS,
    OPENAI_MODELS,
    ThinkingLevelStr,
    clamp_openai_effort,
)


class ProviderError(RuntimeError):
    """Raised when a multimodal AI provider fails or is misconfigured."""


def _encode_b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _encode_file_data_url(path: Path, mime_type: str) -> str:
    return f"data:{mime_type};base64,{_encode_b64(path.read_bytes())}"


def _extract_video_frames_jpeg(video_path: Path, *, max_frames: int = 8, max_dim: int = 1024) -> list[tuple[float, bytes]]:
    """Extract evenly spaced JPEG frames from a video for vision-only multimodal models (Claude / GPT-4.1 / OpenAI-compat)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out: list[tuple[float, bytes]] = []
    try:
        if total <= 0:
            raw: list[tuple[float, np.ndarray]] = []
            idx = 0
            while len(raw) < 300:
                ok, fr = cap.read()
                if not ok:
                    break
                raw.append((idx / fps, fr))
                idx += 1
            if not raw:
                return []
            picks = np.linspace(0, len(raw) - 1, min(max_frames, len(raw))).astype(int)
            selected = [raw[i] for i in picks]
        else:
            targets = set(np.linspace(0, max(0, total - 1), min(max_frames, max(1, total))).astype(int).tolist())
            max_t = max(targets)
            selected = []
            fi = 0
            while fi <= max_t:
                if not cap.grab():
                    break
                if fi in targets:
                    ok, fr = cap.retrieve()
                    if ok:
                        selected.append((round(fi / fps, 2), fr))
                fi += 1

        for ts, fr in selected:
            h, w = fr.shape[:2]
            scale = min(1.0, float(max_dim) / max(1, max(w, h)))
            if scale < 1.0:
                fr = cv2.resize(fr, (max(2, int(w * scale)), max(2, int(h * scale))), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", fr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok:
                out.append((ts, bytes(buf)))
    finally:
        cap.release()
    return out


def _extract_video_audio_slice_wav(video_path: Path, start_s: float, end_s: float) -> bytes | None:
    """Slice a local WAV audio segment for GPT-6.3 Astra client-side video_read execution."""
    dur = max(0.25, end_s - start_s)
    with tempfile.TemporaryDirectory(prefix="gvdna-audslice-") as tmp:
        wav_p = Path(tmp) / "slice.wav"
        res = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-v",
                "error",
                "-ss",
                f"{max(0.0, start_s):.3f}",
                "-t",
                f"{dur:.3f}",
                "-i",
                str(video_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "wav",
                str(wav_p),
            ],
            capture_output=True,
        )
        if res.returncode == 0 and wav_p.is_file() and wav_p.stat().st_size > 44:
            return wav_p.read_bytes()
    return None


def _http_json_request(
    url: str,
    *,
    method: str = "POST",
    headers: dict[str, str],
    payload: dict[str, Any] | None = None,
    timeout_s: float = 300.0,
    retries: int = 2,
) -> dict[str, Any]:
    """Perform a resilient JSON HTTP request with exponential backoff on 429/5xx."""
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Content-Type": "application/json", **headers}
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=body, headers=req_headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            last_err = ProviderError(f"HTTP {exc.code} from {url}: {err_body}")
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(1.5 * (2**attempt))
                continue
            raise last_err from exc
        except Exception as exc:
            last_err = ProviderError(f"Request to {url} failed: {exc}")
            if attempt < retries:
                time.sleep(1.5 * (2**attempt))
                continue
            raise last_err from exc
    raise last_err or ProviderError(f"Request failed: {url}")


def _http_multipart_upload(
    url: str,
    *,
    headers: dict[str, str],
    fields: dict[str, str],
    file_field: str,
    file_path: Path,
    mime_type: str,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Upload a binary file using RFC 2046 multipart/form-data via Python stdlib."""
    boundary = f"----gvdna-{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for k, v in fields.items():
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
        )
    chunks.append(
        (
            f"--{boundary}\r\n"
            f"Content-Disposition: form-data; name=\"{file_field}\"; filename=\"{file_path.name}\"\r\n"
            f"Content-Type: {mime_type}\r\n\r\n"
        ).encode("utf-8")
    )
    chunks.append(file_path.read_bytes())
    chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(chunks)

    req_headers = {
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        "Content-Length": str(len(body)),
        **headers,
    }
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:500]
        raise ProviderError(f"File upload HTTP {exc.code} to {url}: {err_body}") from exc


def _extract_responses_api_text(resp: dict[str, Any]) -> str:
    """Extract output text from an OpenAI Responses API JSON payload."""
    if isinstance(resp.get("output_text"), str) and resp["output_text"].strip():
        return resp["output_text"]
    parts: list[str] = []
    for item in resp.get("output") or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "message":
            for c in item.get("content") or []:
                if isinstance(c, dict) and c.get("type") in ("output_text", "text") and c.get("text"):
                    parts.append(str(c["text"]))
        elif isinstance(item.get("text"), str):
            parts.append(item["text"])
    return "\n".join(parts).strip()


class OpenAIAstraClient:
    """Native OpenAI GPT-6.3 Astra (and GPT-4o / GPT-4.1) Multimodal Responses API Client.

    Supports:
    - Official GPT-6.3 Astra ``video_read`` tool (``execution="server"`` via Files API OR
      ``execution="client"`` local privacy-preserving frame+audio slicing)
    - Native ``input_audio`` (speech, music, SFX, timing)
    - High-detail ``input_image`` keyframes & storyboards
    - Five reasoning effort levels (``low`` | ``medium`` | ``high`` | ``xhigh`` | ``max``)
    """

    provider_name = "openai"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        local_video_read: bool = False,
    ):
        key = (api_key or os.getenv("OPENAI_API_KEY") or "").strip()
        if not key:
            raise ProviderError("OPENAI_API_KEY is not set. Export OPENAI_API_KEY to use GPT-6.3 Astra.")
        self.api_key = key
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.local_video_read = local_video_read

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    def _upload_file(self, path: Path, mime_type: str) -> str:
        res = _http_multipart_upload(
            f"{self.base_url}/files",
            headers=self._auth_headers(),
            fields={"purpose": "user_data"},
            file_field="file",
            file_path=path,
            mime_type=mime_type,
        )
        fid = str(res.get("id") or "")
        if not fid:
            raise ProviderError(f"OpenAI Files API did not return a file id for {path.name}: {res}")
        return fid

    def _safe_delete_file(self, file_id: str) -> None:
        if not file_id:
            return
        try:
            _http_json_request(
                f"{self.base_url}/files/{file_id}",
                method="DELETE",
                headers=self._auth_headers(),
                payload=None,
                timeout_s=30.0,
                retries=0,
            )
        except Exception:
            pass

    def _fulfill_client_video_calls(
        self,
        resp: dict[str, Any],
        video_map: dict[str, Path],
    ) -> list[dict[str, Any]]:
        """Fulfill GPT-6.3 Astra client-side video_metadata_call & video_read_call locally."""
        outputs: list[dict[str, Any]] = []
        for item in resp.get("output") or []:
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            call_id = str(item.get("call_id") or "")
            vid_id = str(item.get("video_id") or "")
            vpath = video_map.get(vid_id)
            if not call_id or vpath is None:
                continue

            if itype == "video_metadata_call":
                cap = cv2.VideoCapture(str(vpath))
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
                n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
                cap.release()
                dur = round(n_frames / fps, 3) if fps > 0 and n_frames > 0 else 10.0
                has_aud = _extract_video_audio_slice_wav(vpath, 0.0, min(1.0, dur)) is not None
                outputs.append(
                    {
                        "type": "video_metadata_call_output",
                        "execution": "client",
                        "call_id": call_id,
                        "output": {
                            "duration_seconds": dur,
                            "width": w,
                            "height": h,
                            "source_fps": round(fps, 3),
                            "has_audio": has_aud,
                        },
                    }
                )
            elif itype == "video_read_call":
                start_s = float(item.get("start_seconds") or 0.0)
                end_s = float(item.get("end_seconds") or (start_s + 2.0))
                modalities = item.get("modalities") or ["frames"]
                frame_cfg = item.get("frames") or {}
                req_fps = float(frame_cfg.get("fps") or 2.0)
                size_cfg = frame_cfg.get("size") or {}
                tw = int(size_cfg.get("width") or 768)
                th = int(size_cfg.get("height") or 432)

                out_obj: dict[str, Any] = {}
                if "frames" in modalities:
                    cap = cv2.VideoCapture(str(vpath))
                    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
                    frames_out: list[dict[str, Any]] = []
                    t = start_s
                    step = 1.0 / max(0.25, min(req_fps, 8.0))
                    while t < end_s and len(frames_out) < 24:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * src_fps)))
                        ok, fr = cap.read()
                        if not ok:
                            break
                        fr_r = cv2.resize(fr, (max(32, tw), max(32, th)), interpolation=cv2.INTER_AREA)
                        ok_e, buf = cv2.imencode(".jpg", fr_r, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                        if ok_e:
                            frames_out.append(
                                {
                                    "timestamp_seconds": round(t, 3),
                                    "image_url": f"data:image/jpeg;base64,{_encode_b64(bytes(buf))}",
                                }
                            )
                        t += step
                    cap.release()
                    out_obj["frames"] = frames_out

                if "audio" in modalities:
                    wav_bytes = _extract_video_audio_slice_wav(vpath, start_s, end_s)
                    if wav_bytes:
                        out_obj["audio"] = {
                            "start_seconds": round(start_s, 3),
                            "audio_url": f"data:audio/wav;base64,{_encode_b64(wav_bytes)}",
                        }

                outputs.append(
                    {
                        "type": "video_read_call_output",
                        "call_id": call_id,
                        "execution": "client",
                        "status": "completed",
                        "output": out_obj,
                    }
                )
        return outputs

    def generate_json(
        self,
        *,
        model: str = "gpt-6.3-astra",
        prompt: str,
        media: list[MediaAttachment] | None = None,
        system_instruction: str | None = None,
        thinking_level: ThinkingLevelStr = "HIGH",
        max_output_tokens: int = 16384,
        use_streaming: bool = False,
    ) -> dict[str, Any]:
        """Run a multimodal JSON generation request using OpenAI Responses API (GPT-6.3 Astra native)."""
        del use_streaming  # Responses API handles video_read tool execution server-side cleanly
        is_astra = "astra" in model.lower() or model.lower().startswith("gpt-6")
        uploaded_ids: list[str] = []
        client_video_map: dict[str, Path] = {}
        tools: list[dict[str, Any]] = []
        content_items: list[dict[str, Any]] = []

        try:
            for idx, item in enumerate(media or []):
                p = Path(item.path)
                if not p.is_file():
                    continue
                if item.mime_type.startswith("video/"):
                    if is_astra:
                        if self.local_video_read:
                            vid_id = f"vid_{idx}_{p.stem[:20]}"
                            client_video_map[vid_id] = p
                            if not any(t.get("type") == "video_read" for t in tools):
                                tools.append({"type": "video_read", "execution": "client"})
                            content_items.append(
                                {
                                    "type": "input_video_reference",
                                    "execution": "client",
                                    "video_id": vid_id,
                                }
                            )
                        else:
                            fid = self._upload_file(p, item.mime_type)
                            uploaded_ids.append(fid)
                            if not any(t.get("type") == "video_read" for t in tools):
                                tools.append({"type": "video_read", "execution": "server"})
                            content_items.append(
                                {
                                    "type": "input_video_reference",
                                    "execution": "server",
                                    "file_id": fid,
                                }
                            )
                    else:
                        # Graceful automatic keyframe-burst fallback for gpt-4o / gpt-4.1
                        for ts, jpg in _extract_video_frames_jpeg(p, max_frames=8):
                            content_items.append({"type": "input_text", "text": f"[Video frame @ {ts:.2f}s]"})
                            content_items.append(
                                {
                                    "type": "input_image",
                                    "image_url": f"data:image/jpeg;base64,{_encode_b64(jpg)}",
                                    "detail": "high",
                                }
                            )
                elif item.mime_type.startswith("audio/"):
                    if p.stat().st_size > 8 * 1024 * 1024:
                        fid = self._upload_file(p, item.mime_type)
                        uploaded_ids.append(fid)
                        content_items.append({"type": "input_audio", "file_id": fid})
                    else:
                        content_items.append(
                            {
                                "type": "input_audio",
                                "audio_url": _encode_file_data_url(p, item.mime_type),
                            }
                        )
                elif item.mime_type.startswith("image/"):
                    detail = "high" if (item.resolution in ("HIGH", "ULTRA_HIGH", None)) else "low"
                    content_items.append(
                        {
                            "type": "input_image",
                            "image_url": _encode_file_data_url(p, item.mime_type),
                            "detail": detail,
                        }
                    )

            json_guard = "\n\nReturn ONLY a single valid JSON object (no markdown fences, no commentary)."
            content_items.append({"type": "input_text", "text": prompt + json_guard})

            effort = clamp_openai_effort(model, thinking_level)
            payload: dict[str, Any] = {
                "model": model,
                "input": [{"role": "user", "content": content_items}],
                "max_output_tokens": max(4096, max_output_tokens),
                "text": {"format": {"type": "json_object"}},
            }
            if system_instruction:
                payload["instructions"] = system_instruction
            if is_astra:
                payload["reasoning"] = {"effort": effort}
            if tools:
                payload["tools"] = tools

            resp = _http_json_request(
                f"{self.base_url}/responses",
                headers=self._auth_headers(),
                payload=payload,
            )

            # Handle optional client-side video_read tool call turns (up to 6 turns)
            video_read_steps = 0
            for _turn in range(6):
                if not client_video_map:
                    break
                tool_outputs = self._fulfill_client_video_calls(resp, client_video_map)
                if not tool_outputs:
                    break
                video_read_steps += len(tool_outputs)
                follow_payload: dict[str, Any] = {
                    "model": model,
                    "previous_response_id": resp.get("id"),
                    "input": tool_outputs,
                    "tools": tools,
                    "max_output_tokens": max(4096, max_output_tokens),
                    "text": {"format": {"type": "json_object"}},
                }
                if is_astra:
                    follow_payload["reasoning"] = {"effort": effort}
                resp = _http_json_request(
                    f"{self.base_url}/responses",
                    headers=self._auth_headers(),
                    payload=follow_payload,
                )

            # Count server-side video_read calls too
            for item in resp.get("output") or []:
                if isinstance(item, dict) and item.get("type") in ("video_read_call", "video_metadata_call"):
                    video_read_steps += 1

            text = _extract_responses_api_text(resp)
            parsed = parse_json_response(text)
            parsed["_provider_meta"] = {
                "provider": "openai",
                "model": model,
                "reasoning_effort": effort,
                "video_read_steps": video_read_steps,
                "native_video_mode": "client" if (is_astra and self.local_video_read) else ("server" if is_astra else "keyframe_burst"),
            }
            return parsed
        finally:
            for fid in uploaded_ids:
                self._safe_delete_file(fid)

    def ping_model(self, model: str = "gpt-6.3-astra") -> dict[str, Any]:
        t0 = time.monotonic()
        resp = _http_json_request(
            f"{self.base_url}/responses",
            headers=self._auth_headers(),
            payload={
                "model": model,
                "input": "Reply with exactly: OK",
                "max_output_tokens": 32,
            },
            timeout_s=30.0,
            retries=0,
        )
        return {
            "provider": "openai",
            "model": model,
            "reply": _extract_responses_api_text(resp).strip(),
            "latency_ms": round((time.monotonic() - t0) * 1000, 1),
        }


class AnthropicClaudeClient:
    """Native Anthropic Claude 5.5 (Opus / Sonnet / Haiku) Multimodal Messages API Client.

    Automatically adapts video attachments into evenly sampled high-resolution temporal
    frames so Claude sees full shot progression, lighting, color, and typography cleanly.
    """

    provider_name = "anthropic"

    def __init__(self, api_key: str | None = None, base_url: str | None = None):
        key = (api_key or os.getenv("ANTHROPIC_API_KEY") or "").strip()
        if not key:
            raise ProviderError("ANTHROPIC_API_KEY is not set. Export ANTHROPIC_API_KEY to use Claude 5.5.")
        self.api_key = key
        self.base_url = (base_url or os.getenv("ANTHROPIC_BASE_URL") or "https://api.anthropic.com/v1").rstrip("/")

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }

    def generate_json(
        self,
        *,
        model: str = "claude-opus-5-5",
        prompt: str,
        media: list[MediaAttachment] | None = None,
        system_instruction: str | None = None,
        thinking_level: ThinkingLevelStr = "HIGH",
        max_output_tokens: int = 8192,
        use_streaming: bool = False,
    ) -> dict[str, Any]:
        del use_streaming
        blocks: list[dict[str, Any]] = []
        adapted_frames = 0
        for item in media or []:
            p = Path(item.path)
            if not p.is_file():
                continue
            if item.mime_type.startswith("image/"):
                blocks.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": item.mime_type,
                            "data": _encode_b64(p.read_bytes()),
                        },
                    }
                )
            elif item.mime_type.startswith("video/"):
                for ts, jpg in _extract_video_frames_jpeg(p, max_frames=8):
                    adapted_frames += 1
                    blocks.append({"type": "text", "text": f"[Sampled video frame @ {ts:.2f}s]"})
                    blocks.append(
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": _encode_b64(jpg),
                            },
                        }
                    )

        blocks.append(
            {
                "type": "text",
                "text": prompt + "\n\nRespond with ONLY a single valid JSON object (no markdown fences, no preamble).",
            }
        )

        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": max(2048, min(max_output_tokens, 16384)),
            "messages": [{"role": "user", "content": blocks}],
        }
        if system_instruction:
            payload["system"] = system_instruction

        resp = _http_json_request(
            f"{self.base_url}/messages",
            headers=self._headers(),
            payload=payload,
        )
        texts = [
            str(b.get("text") or "")
            for b in (resp.get("content") or [])
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        parsed = parse_json_response("\n".join(texts))
        parsed["_provider_meta"] = {
            "provider": "anthropic",
            "model": model,
            "thinking_level": thinking_level,
            "video_adapted_frames": adapted_frames,
        }
        return parsed

    def ping_model(self, model: str = "claude-haiku-5-5") -> dict[str, Any]:
        t0 = time.monotonic()
        resp = _http_json_request(
            f"{self.base_url}/messages",
            headers=self._headers(),
            payload={
                "model": model,
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
            },
            timeout_s=30.0,
            retries=0,
        )
        reply = "".join(
            str(b.get("text") or "") for b in (resp.get("content") or []) if isinstance(b, dict) and b.get("type") == "text"
        ).strip()
        return {"provider": "anthropic", "model": model, "reply": reply, "latency_ms": round((time.monotonic() - t0) * 1000, 1)}


class OpenAICompatClient:
    """Universal OpenAI-Compatible Multimodal Client (OpenRouter, Qwen3-VL, Grok, Ollama, vLLM, Azure, Bedrock)."""

    provider_name = "openai-compatible"

    def __init__(self, api_key: str | None = None, base_url: str | None = None):
        url = (
            base_url
            or os.getenv("OPENAI_COMPAT_BASE_URL")
            or ("https://openrouter.ai/api/v1" if os.getenv("OPENROUTER_API_KEY") else "")
        ).strip().rstrip("/")
        if not url:
            raise ProviderError(
                "OPENAI_COMPAT_BASE_URL (or --base-url / OPENROUTER_API_KEY) is required for openai-compatible provider."
            )
        self.base_url = url
        self.api_key = (
            api_key
            or os.getenv("OPENAI_COMPAT_API_KEY")
            or os.getenv("OPENROUTER_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or "local-no-key"
        ).strip()

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    def generate_json(
        self,
        *,
        model: str,
        prompt: str,
        media: list[MediaAttachment] | None = None,
        system_instruction: str | None = None,
        thinking_level: ThinkingLevelStr = "HIGH",
        max_output_tokens: int = 8192,
        use_streaming: bool = False,
    ) -> dict[str, Any]:
        del use_streaming
        content: list[dict[str, Any]] = []
        for item in media or []:
            p = Path(item.path)
            if not p.is_file():
                continue
            if item.mime_type.startswith("image/"):
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": _encode_file_data_url(p, item.mime_type), "detail": "high"},
                    }
                )
            elif item.mime_type.startswith("video/"):
                for ts, jpg in _extract_video_frames_jpeg(p, max_frames=8):
                    content.append({"type": "text", "text": f"[Video frame @ {ts:.2f}s]"})
                    content.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{_encode_b64(jpg)}", "detail": "high"},
                        }
                    )
            elif item.mime_type.startswith("audio/"):
                fmt = "wav" if "wav" in item.mime_type else "mp3"
                content.append(
                    {
                        "type": "input_audio",
                        "input_audio": {"data": _encode_b64(p.read_bytes()), "format": fmt},
                    }
                )

        content.append(
            {
                "type": "text",
                "text": prompt + "\n\nRespond with ONLY a single valid JSON object (no markdown fences).",
            }
        )

        messages: list[dict[str, Any]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": content})

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max(2048, max_output_tokens),
            "response_format": {"type": "json_object"},
        }
        try:
            resp = _http_json_request(f"{self.base_url}/chat/completions", headers=self._headers(), payload=payload)
        except ProviderError:
            # Retry without response_format for local endpoints (Ollama/vLLM) that don't support json_object
            payload.pop("response_format", None)
            resp = _http_json_request(f"{self.base_url}/chat/completions", headers=self._headers(), payload=payload)

        choices = resp.get("choices") or []
        text = ((choices[0].get("message") or {}).get("content") or "") if choices else ""
        parsed = parse_json_response(str(text))
        parsed["_provider_meta"] = {
            "provider": "openai-compatible",
            "base_url": self.base_url,
            "model": model,
            "thinking_level": thinking_level,
        }
        return parsed

    def ping_model(self, model: str) -> dict[str, Any]:
        t0 = time.monotonic()
        resp = _http_json_request(
            f"{self.base_url}/chat/completions",
            headers=self._headers(),
            payload={"model": model, "messages": [{"role": "user", "content": "Reply with OK"}], "max_tokens": 16},
            timeout_s=30.0,
            retries=0,
        )
        choices = resp.get("choices") or []
        reply = str(((choices[0].get("message") or {}).get("content") or "") if choices else "").strip()
        return {"provider": "openai-compatible", "model": model, "reply": reply, "latency_ms": round((time.monotonic() - t0) * 1000, 1)}


def detect_configured_providers() -> dict[str, bool]:
    """Return availability status of all supported multimodal AI providers."""
    return {
        "gemini": gemini_is_configured(),
        "openai": bool((os.getenv("OPENAI_API_KEY") or "").strip()),
        "anthropic": bool((os.getenv("ANTHROPIC_API_KEY") or "").strip()),
        "openai-compatible": bool(
            (os.getenv("OPENAI_COMPAT_BASE_URL") or "").strip() or (os.getenv("OPENROUTER_API_KEY") or "").strip()
        ),
    }


def resolve_provider(provider: str = "auto") -> str | None:
    """Resolve ``auto`` to the highest-capability configured multimodal provider (native video first)."""
    p = (provider or "auto").strip().lower()
    avail = detect_configured_providers()
    if p != "auto":
        if p not in avail:
            raise ValueError(f"Unknown provider {provider!r}. Choose from: auto, gemini, openai, anthropic, openai-compatible.")
        return p if avail[p] else None
    # Native full-video + audio models first: Gemini 4 -> OpenAI GPT-6.3 Astra -> Anthropic Claude 5.5 -> OpenAI-Compatible
    for cand in ("gemini", "openai", "anthropic", "openai-compatible"):
        if avail[cand]:
            return cand
    return None


def create_multimodal_client(
    provider: str = "auto",
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    local_video_read: bool = False,
) -> tuple[str, Any]:
    """Instantiate the selected multimodal provider client."""
    p = (provider or "auto").strip().lower()
    if p == "auto":
        resolved = resolve_provider("auto")
        if resolved is None:
            raise ProviderError(
                "No multimodal AI provider API key found. Set GEMINI_API_KEY, OPENAI_API_KEY (for GPT-6.3 Astra), "
                "ANTHROPIC_API_KEY (for Claude 5.5), or OPENAI_COMPAT_BASE_URL — or pass --offline."
            )
        p = resolved

    if p == "gemini":
        return "gemini", Gemini4Client(api_key=api_key)
    if p == "openai":
        return "openai", OpenAIAstraClient(api_key=api_key, base_url=base_url, local_video_read=local_video_read)
    if p == "anthropic":
        return "anthropic", AnthropicClaudeClient(api_key=api_key, base_url=base_url)
    if p == "openai-compatible":
        return "openai-compatible", OpenAICompatClient(api_key=api_key, base_url=base_url)
    raise ValueError(f"Unsupported provider: {provider!r}")


def list_all_supported_models() -> dict[str, list[str]]:
    return {
        "gemini": list(GEMINI4_MODELS.keys()),
        "openai": list(OPENAI_MODELS.keys()),
        "anthropic": list(ANTHROPIC_MODELS.keys()),
        "openai-compatible": ["any multimodal model via --base-url & --model"],
    }
