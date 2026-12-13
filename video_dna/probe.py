"""Media probing, AIGC/container metadata forensics, and FFmpeg frame/clip utilities."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


AIGC_KEYWORDS = (
    "aigc",
    "ai_generated",
    "c2pa",
    "jumbf",
    "sora",
    "kling",
    "runway",
    "veo",
    "gemini omni",
    "seedance",
    "minimax",
    "hailuo",
    "pika",
    "luma",
    "midjourney",
    "comfyui",
    "stable diffusion",
    "wan2",
    "capcut",
    "jianying",
    "remotion",
    "after effects",
    "premiere",
    "davinci",
    "blender",
)


@dataclass
class VideoMetadataInfo:
    path: str
    filename: str
    size_bytes: int
    duration_s: float
    width: int
    height: int
    aspect_ratio: str
    fps: float
    frame_count: int
    video_codec: str
    pix_fmt: str
    color_space: str
    color_transfer: str
    color_primaries: str
    bitrate_kbps: float
    has_audio: bool
    audio_codec: str
    audio_sample_rate: int
    audio_channels: int
    encoder_tag: str
    creation_time: str
    aigc_signals: list[str] = field(default_factory=list)
    raw_tags: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def require_ffmpeg() -> tuple[str, str]:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError(
            "ffmpeg and ffprobe are required on PATH. Install with "
            "`brew install ffmpeg` (macOS) or `sudo apt-get install ffmpeg` (Ubuntu/Debian)."
        )
    return ffmpeg, ffprobe


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return float(num) / d if d > 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(rate_str)
    except ValueError:
        return 0.0


def _aspect_label(w: int, h: int) -> str:
    if w <= 0 or h <= 0:
        return "unknown"
    r = w / h
    presets = [
        (16 / 9, "16:9"),
        (9 / 16, "9:16"),
        (1.0, "1:1"),
        (4 / 3, "4:3"),
        (3 / 4, "3:4"),
        (4 / 5, "4:5"),
        (21 / 9, "21:9"),
        (2.39, "2.39:1"),
    ]
    best = min(presets, key=lambda p: abs(r - p[0]))
    if abs(r - best[0]) < 0.08:
        return best[1]
    g = math.gcd(w, h)
    return f"{w // g}:{h // g}"


def probe_video(video_path: str | Path) -> VideoMetadataInfo:
    """Run ffprobe to extract complete stream, colorimetry, audio, and metadata signals."""
    _, ffprobe = require_ffmpeg()
    p = Path(video_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Video file not found: {p}")

    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(p),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    fmt = data.get("format") or {}
    streams = data.get("streams") or []

    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if vstream is None:
        raise ValueError(f"No video stream found in {p}")
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    width = int(vstream.get("width") or 0)
    height = int(vstream.get("height") or 0)
    fps = _parse_fps(vstream.get("avg_frame_rate")) or _parse_fps(vstream.get("r_frame_rate")) or 30.0
    duration = float(fmt.get("duration") or vstream.get("duration") or 0.0)
    nb_frames = int(vstream.get("nb_frames") or 0) or max(1, int(round(duration * fps)))
    bitrate_kbps = round(float(fmt.get("bit_rate") or 0.0) / 1000.0, 1)

    tags: dict[str, str] = {}
    for src in (fmt.get("tags") or {}, vstream.get("tags") or {}, (astream or {}).get("tags") or {}):
        for k, v in src.items():
            if v is not None:
                tags[str(k)] = str(v)

    aigc_signals: list[str] = []
    for k, v in tags.items():
        combined = f"{k}={v}".lower()
        for kw in AIGC_KEYWORDS:
            if kw in combined:
                aigc_signals.append(f"metadata:{k}={v[:80]}")
                break

    # Inspect first 64 KB for C2PA / JUMBF / AIGC box markers in MP4 container
    try:
        head = p.read_bytes()[:65536]
        for marker in (b"c2pa", b"jumb", b"AIGC", b"aigc"):
            if marker in head:
                aigc_signals.append(f"container_marker:{marker.decode('ascii', 'ignore')}")
    except OSError:
        pass

    return VideoMetadataInfo(
        path=str(p),
        filename=p.name,
        size_bytes=p.stat().st_size,
        duration_s=round(duration, 3),
        width=width,
        height=height,
        aspect_ratio=_aspect_label(width, height),
        fps=round(fps, 3),
        frame_count=nb_frames,
        video_codec=str(vstream.get("codec_name") or "unknown"),
        pix_fmt=str(vstream.get("pix_fmt") or "unknown"),
        color_space=str(vstream.get("color_space") or "unknown"),
        color_transfer=str(vstream.get("color_transfer") or "unknown"),
        color_primaries=str(vstream.get("color_primaries") or "unknown"),
        bitrate_kbps=bitrate_kbps,
        has_audio=astream is not None,
        audio_codec=str((astream or {}).get("codec_name") or "none"),
        audio_sample_rate=int((astream or {}).get("sample_rate") or 0),
        audio_channels=int((astream or {}).get("channels") or 0),
        encoder_tag=tags.get("encoder") or tags.get("ENCODER") or "",
        creation_time=tags.get("creation_time") or "",
        aigc_signals=sorted(set(aigc_signals)),
        raw_tags=tags,
    )


def extract_clip(
    video_path: str | Path,
    start_s: float,
    end_s: float,
    out_path: str | Path,
    *,
    max_height: int = 540,
    include_audio: bool = True,
    slow_factor: float = 1.0,
) -> Path:
    """Extract a clean H.264 MP4 clip slice for Gemini 4 shot inspection."""
    ffmpeg, _ = require_ffmpeg()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.15, end_s - start_s)

    vf_parts = [f"scale=-2:'min({max_height},ih)'"]
    if slow_factor > 1.01:
        vf_parts.append(f"setpts={slow_factor:.2f}*PTS")
        include_audio = False

    cmd = [
        ffmpeg,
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
        "-vf",
        ",".join(vf_parts),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
    ]
    if include_audio:
        cmd += ["-c:a", "aac", "-b:a", "128k"]
    else:
        cmd += ["-an"]
    cmd.append(str(out))
    subprocess.run(cmd, check=True, capture_output=True)
    return out


def extract_motion_strip(
    video_path: str | Path,
    center_s: float,
    out_path: str | Path,
    *,
    num_frames: int = 6,
    fps: float = 12.0,
    tile_width: int = 320,
) -> Path | None:
    """Extract a horizontal N-frame filmstrip around a timestamp (transitions/fast moves)."""
    ffmpeg, _ = require_ffmpeg()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    span = num_frames / max(1.0, fps)
    start = max(0.0, center_s - span / 2.0)

    cmd = [
        ffmpeg,
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{span + 0.1:.3f}",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps:.2f},scale={tile_width}:-2,tile={num_frames}x1",
        "-frames:v",
        "1",
        "-q:v",
        "3",
        str(out),
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode == 0 and out.is_file() and out.stat().st_size > 0:
        return out
    return None


def extract_audio_wav(
    video_path: str | Path,
    out_wav: str | Path,
    *,
    sample_rate: int = 22050,
    mono: bool = True,
) -> Path | None:
    """Extract PCM WAV audio for quantitative loudness, BPM, and ducking analysis."""
    ffmpeg, _ = require_ffmpeg()
    out = Path(out_wav)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1" if mono else "2",
        str(out),
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode == 0 and out.is_file() and out.stat().st_size > 44:
        return out
    return None
