"""Audio DNA Forensics: EBU R128 LUFS Loudness, BPM & Beat Grid, Cut-to-Beat Sync Offsets, Ducking & Waveform Plot."""

from __future__ import annotations

import re
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import signal

from .probe import extract_audio_wav, require_ffmpeg


def _measure_ebur128(video_path: str | Path) -> dict[str, float]:
    """Measure integrated LUFS, Loudness Range (LRA), and True Peak (dBTP) via FFmpeg ebur128."""
    ffmpeg, _ = require_ffmpeg()
    cmd = [
        ffmpeg,
        "-nostdin",
        "-i",
        str(video_path),
        "-vn",
        "-af",
        "ebur128=peak=true",
        "-f",
        "null",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    stderr = res.stderr or ""

    def _find(pattern: str, default: float) -> float:
        matches = re.findall(pattern, stderr)
        if not matches:
            return default
        try:
            return float(matches[-1])
        except ValueError:
            return default

    return {
        "integrated_lufs": round(_find(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", -14.0), 2),
        "loudness_range_lu": round(_find(r"LRA:\s*(-?\d+(?:\.\d+)?)\s*LU", 6.0), 2),
        "true_peak_dbtp": round(_find(r"Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", -1.0), 2),
    }


def _load_wav_mono(wav_path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1)
    return arr, sr


def analyze_audio_dna(
    video_path: str | Path,
    cut_timestamps_s: list[float],
    work_dir: str | Path,
    *,
    plot_path: str | Path | None = None,
) -> dict[str, Any]:
    """Extract loudness, BPM, beat grid, cut-to-beat sync metrics, ducking ratio, SFX transients, and visual plot."""
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    wav_path = extract_audio_wav(video_path, work / "audio_mono.wav", sample_rate=22050, mono=True)
    if wav_path is None:
        if plot_path is not None:
            _render_silent_audio_profile(Path(plot_path), cut_timestamps_s)
        return {
            "has_audio": False,
            "loudness": {"integrated_lufs": -70.0, "loudness_range_lu": 0.0, "true_peak_dbtp": -70.0},
            "bpm_estimate": 0.0,
            "beat_sync": {
                "cut_count": len(cut_timestamps_s),
                "beat_synced_cuts": 0,
                "beat_sync_ratio": 0.0,
                "median_offset_ms": 0.0,
            },
            "spectral_character": "silent",
            "sfx_transient_candidates_s": [],
        }

    loudness = _measure_ebur128(video_path)
    y, sr = _load_wav_mono(wav_path)
    dur_s = len(y) / max(1, sr)

    # Frame-level RMS envelope at ~43 Hz (hop=512)
    hop = 512
    n_frames = max(1, (len(y) - hop) // hop)
    frames = np.lib.stride_tricks.as_strided(
        y[: n_frames * hop],
        shape=(n_frames, hop),
        strides=(y.strides[0] * hop, y.strides[0]),
    )
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-10)
    env_times = np.arange(n_frames) * (hop / sr)
    env_sr = sr / hop

    # Onset strength envelope (positive spectral/energy flux)
    rms_db = 20.0 * np.log10(rms + 1e-6)
    onset = np.maximum(0.0, np.diff(rms_db, prepend=rms_db[0]))
    onset_smooth = np.convolve(onset, np.ones(3) / 3.0, mode="same")

    # BPM via autocorrelation of onset envelope in [65, 175] BPM
    bpm = 0.0
    beat_times_s: list[float] = []
    if len(onset_smooth) > int(env_sr * 2.0):
        ac = np.correlate(onset_smooth - onset_smooth.mean(), onset_smooth - onset_smooth.mean(), mode="full")
        ac = ac[len(ac) // 2 :]
        min_lag = max(1, int(env_sr * 60.0 / 175.0))
        max_lag = min(len(ac) - 1, int(env_sr * 60.0 / 65.0))
        if max_lag > min_lag:
            best_lag = min_lag + int(np.argmax(ac[min_lag : max_lag + 1]))
            bpm = round(60.0 * env_sr / best_lag, 1)
            # Find beat phase anchor with strongest energy
            period = 60.0 / max(40.0, bpm)
            best_phase = 0.0
            best_score = -1.0
            for ph in np.linspace(0.0, period, 16, endpoint=False):
                grid = np.arange(ph, dur_s, period)
                idxs = np.clip((grid * env_sr).astype(int), 0, len(onset_smooth) - 1)
                score = float(onset_smooth[idxs].mean()) if len(idxs) else 0.0
                if score > best_score:
                    best_score = score
                    best_phase = float(ph)
            beat_times_s = [round(float(t), 3) for t in np.arange(best_phase, dur_s, period)]

    # Cut-to-Beat Alignment Histogram (cuts within +-120 ms of a beat = synced)
    offsets_ms: list[float] = []
    synced_count = 0
    if cut_timestamps_s and beat_times_s:
        b_arr = np.array(beat_times_s, dtype=np.float32)
        for ct in cut_timestamps_s:
            deltas = np.abs(b_arr - ct) * 1000.0
            d_min = float(deltas.min())
            offsets_ms.append(round(d_min, 1))
            if d_min <= 120.0:
                synced_count += 1

    # Spectral centroid & tilt (warm/dark vs crisp/bright)
    freqs, psd = signal.welch(y, fs=sr, nperseg=min(2048, max(256, len(y))))
    psd_sum = float(psd.sum()) + 1e-12
    centroid_hz = float((freqs * psd).sum() / psd_sum)
    voice_band = float(psd[(freqs >= 300) & (freqs <= 3400)].sum() / psd_sum)
    low_band = float(psd[(freqs >= 40) & (freqs < 250)].sum() / psd_sum)
    high_band = float(psd[freqs > 4000].sum() / psd_sum)

    spectral_char = (
        "warm_bass_rich"
        if low_band > 0.35 and centroid_hz < 1600
        else "bright_crisp_modern"
        if centroid_hz > 2800 or high_band > 0.22
        else "voice_focused_podcast"
        if voice_band > 0.58
        else "balanced_commercial_mix"
    )

    # Silence / pause ratio
    silence_thresh = float(np.percentile(rms, 90)) * 0.08 + 1e-4
    silence_ratio = round(float((rms < silence_thresh).mean()), 3)

    # Transient SFX candidates (sharp onset spikes > median + 3.2 * std)
    thr = float(np.median(onset_smooth) + 3.0 * np.std(onset_smooth))
    peaks, _ = signal.find_peaks(onset_smooth, height=max(thr, 3.0), distance=max(1, int(env_sr * 0.45)))
    sfx_candidates = [round(float(env_times[p]), 3) for p in peaks[:30]]

    # Approximate voice-to-BGM ducking estimate
    ducking_est = round(float(np.percentile(rms_db, 90) - np.percentile(rms_db, 35)), 1)

    if plot_path is not None:
        _render_audio_profile(y, sr, env_times, rms, beat_times_s, cut_timestamps_s, loudness, bpm, Path(plot_path))

    # Clean up temporary WAV after analysis so vault stays lean
    try:
        wav_path.unlink(missing_ok=True)
    except OSError:
        pass

    return {
        "has_audio": True,
        "duration_s": round(dur_s, 3),
        "loudness": loudness,
        "bpm_estimate": bpm,
        "beat_count": len(beat_times_s),
        "beat_sync": {
            "cut_count": len(cut_timestamps_s),
            "beat_synced_cuts": synced_count,
            "beat_sync_ratio": round(synced_count / max(1, len(cut_timestamps_s)), 3) if cut_timestamps_s else 0.0,
            "median_offset_ms": round(float(np.median(offsets_ms)), 1) if offsets_ms else 0.0,
            "cut_offsets_ms": offsets_ms[:40],
        },
        "spectral_profile": {
            "centroid_hz": round(centroid_hz, 1),
            "low_band_ratio": round(low_band, 3),
            "voice_band_ratio": round(voice_band, 3),
            "high_band_ratio": round(high_band, 3),
            "spectral_character": spectral_char,
        },
        "dynamics": {
            "silence_ratio": silence_ratio,
            "dynamic_contrast_db": ducking_est,
            "recommended_target_lufs": round(loudness["integrated_lufs"], 1),
        },
        "sfx_transient_candidates_s": sfx_candidates,
    }


def _render_audio_profile(
    y: np.ndarray,
    sr: int,
    env_times: np.ndarray,
    rms: np.ndarray,
    beats_s: list[float],
    cuts_s: list[float],
    loudness: dict[str, float],
    bpm: float,
    out_path: Path,
) -> Path:
    """Render waveform + RMS envelope + beat grid + shot cut overlay PNG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 1120, 300
    img = Image.new("RGB", (w, h), (11, 15, 23))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    dur_s = max(0.1, len(y) / max(1, sr))
    draw.text(
        (24, 16),
        f"AUDIO & RHYTHM DNA  |  {loudness['integrated_lufs']:.1f} LUFS  |  LRA {loudness['loudness_range_lu']:.1f} LU  |  "
        f"PEAK {loudness['true_peak_dbtp']:.1f} dBTP  |  EST BPM {bpm:.1f}",
        fill=(232, 238, 248),
        font=font,
    )

    px0, py0, pw, ph = 24, 48, w - 48, 200
    mid_y = py0 + ph // 2
    draw.rounded_rectangle([px0, py0, px0 + pw, py0 + ph], radius=10, fill=(18, 24, 36), outline=(42, 54, 74))

    # Beat grid lines (subtle cyan)
    for bt in beats_s:
        bx = int(px0 + (bt / dur_s) * pw)
        if px0 < bx < px0 + pw:
            draw.line([(bx, py0 + 4), (bx, py0 + ph - 4)], fill=(30, 58, 82), width=1)

    # Waveform bars
    bins = pw
    samples_per_bin = max(1, len(y) // bins)
    peak_val = float(np.max(np.abs(y))) + 1e-5
    for i in range(bins):
        seg = y[i * samples_per_bin : (i + 1) * samples_per_bin]
        if len(seg) == 0:
            continue
        amp = float(np.max(np.abs(seg))) / peak_val
        bar_h = int(amp * (ph * 0.44))
        draw.line([(px0 + i, mid_y - bar_h), (px0 + i, mid_y + bar_h)], fill=(72, 164, 245), width=1)

    # RMS curve (warm amber)
    if len(rms) >= 2:
        rms_max = float(np.max(rms)) + 1e-6
        pts = [
            (
                px0 + (float(t) / dur_s) * pw,
                py0 + ph - 8 - (float(r) / rms_max) * (ph * 0.85),
            )
            for t, r in zip(env_times[:: max(1, len(env_times) // 240)], rms[:: max(1, len(rms) // 240)])
        ]
        if len(pts) >= 2:
            draw.line(pts, fill=(251, 191, 36), width=2)

    # Shot cut lines (bright magenta/rose)
    for ct in cuts_s:
        cx = int(px0 + (ct / dur_s) * pw)
        if px0 < cx < px0 + pw:
            draw.line([(cx, py0 + 2), (cx, py0 + ph - 2)], fill=(244, 63, 94), width=2)

    draw.text(
        (24, 264),
        "LEGEND:  Blue = Waveform   |   Amber = RMS Energy   |   Cyan Grid = Detected Beats   |   Rose Verticals = Shot Cuts",
        fill=(155, 170, 196),
        font=font,
    )
    img.save(out_path)
    return out_path


def _render_silent_audio_profile(out_path: Path, cuts_s: list[float]) -> Path:
    """Render a clean dark-mode card when source video has no audio stream."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (1120, 300), (11, 15, 23))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    draw.text((24, 16), "AUDIO & RHYTHM DNA  |  NO AUDIO STREAM DETECTED (AUDIO-LESS SOURCE)", fill=(232, 238, 248), font=font)
    draw.rounded_rectangle([24, 48, 1096, 248], radius=10, fill=(18, 24, 36), outline=(42, 54, 74))
    draw.line([(36, 148), (1084, 148)], fill=(56, 72, 98), width=2)
    draw.text((40, 128), f"Source contains video only ({len(cuts_s)} shot cut(s) detected; add voiceover/BGM in post).", fill=(155, 170, 196), font=font)
    img.save(out_path)
    return out_path

