"""Environment Doctor & 10-Point Forensic Style Vault Integrity Verifier."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from .gemini4_client import Gemini4Client, is_configured
from .models import GEMINI4_MODELS, GEMINI_OMNI_MODEL


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_doctor(*, live_ping: bool = False) -> dict[str, Any]:
    """Verify Python, FFmpeg, core libraries, google-genai Gemini 4 SDK features, and API credentials."""
    checks: list[dict[str, Any]] = []

    def _add(name: str, ok: bool, detail: str, critical: bool = True) -> None:
        checks.append({"name": name, "ok": ok, "detail": detail, "critical": critical})

    # 1. Python version
    py_ok = sys.version_info >= (3, 10)
    _add("python>=3.10", py_ok, f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")

    # 2. FFmpeg & FFprobe
    for tool in ("ffmpeg", "ffprobe"):
        path = shutil.which(tool)
        if path:
            out = subprocess.run([path, "-version"], capture_output=True, text=True).stdout.splitlines()
            _add(tool, True, out[0] if out else path)
        else:
            _add(tool, False, f"{tool} not found on PATH")

    # 3. Python libraries
    for pkg in ("numpy", "cv2", "PIL", "yaml", "scipy"):
        try:
            __import__(pkg)
            _add(f"python:{pkg}", True, "importable")
        except Exception as exc:
            _add(f"python:{pkg}", False, str(exc))

    # 4. google-genai Gemini 4 SDK capabilities
    try:
        from google.genai import types

        ver = importlib.metadata.version("google-genai")
        has_thinking = hasattr(types, "ThinkingLevel") and hasattr(types.ThinkingLevel, "XHIGH")
        has_agentic = hasattr(types, "MediaProcessing") and hasattr(types.MediaProcessing, "AGENTIC")
        has_ultra_res = hasattr(types, "PartMediaResolutionLevel") and hasattr(
            types.PartMediaResolutionLevel, "MEDIA_RESOLUTION_ULTRA_HIGH"
        )
        all_ok = has_thinking and has_agentic and has_ultra_res
        _add(
            "google-genai(Gemini4)",
            all_ok,
            f"v{ver} | ThinkingLevel.XHIGH={has_thinking} | MediaProcessing.AGENTIC={has_agentic} | ULTRA_HIGH={has_ultra_res}",
        )
    except Exception as exc:
        _add("google-genai(Gemini4)", False, str(exc))

    # 5. Universal Multimodal AI Provider Credentials (non-critical if user runs --offline)
    from .models import ANTHROPIC_MODELS, OPENAI_MODELS
    from .providers import create_multimodal_client, detect_configured_providers

    prov_status = detect_configured_providers()
    has_key = prov_status["gemini"]
    _add(
        "GEMINI_API_KEY",
        has_key,
        "configured (ready for Gemini 4 Carbon/Neon/Hydrogen & Gemini Omni)"
        if has_key
        else "not set (optional if using OpenAI GPT-6.3 Astra, Claude 5.5, or --offline)",
        critical=False,
    )
    _add(
        "OPENAI_API_KEY",
        prov_status["openai"],
        "configured (ready for GPT-6.3 Astra native video_read + input_audio)"
        if prov_status["openai"]
        else "not set (set OPENAI_API_KEY to enable GPT-6.3 Astra)",
        critical=False,
    )
    _add(
        "ANTHROPIC_API_KEY",
        prov_status["anthropic"],
        "configured (ready for Claude Opus/Sonnet/Haiku 5.5)"
        if prov_status["anthropic"]
        else "not set (set ANTHROPIC_API_KEY to enable Claude 5.5)",
        critical=False,
    )
    _add(
        "OPENAI_COMPAT_BASE_URL",
        prov_status["openai-compatible"],
        "configured (OpenRouter / Qwen3-VL / Ollama / vLLM / custom endpoint)"
        if prov_status["openai-compatible"]
        else "not set (optional custom multimodal endpoint)",
        critical=False,
    )

    # 6. Optional live multimodal API ping across all configured providers
    if live_ping:
        any_pinged = False
        if prov_status["gemini"]:
            any_pinged = True
            try:
                ping = Gemini4Client().ping_model("gemini-4-hydrogen")
                _add("gemini4_live_ping", True, f"{ping['model']} replied {ping['reply']!r} in {ping['latency_ms']} ms")
            except Exception as exc:
                _add("gemini4_live_ping", False, str(exc))
        if prov_status["openai"]:
            any_pinged = True
            try:
                _, cli = create_multimodal_client("openai")
                ping = cli.ping_model("gpt-6.3-astra")
                _add("openai_astra_live_ping", True, f"{ping['model']} replied {ping['reply']!r} in {ping['latency_ms']} ms")
            except Exception as exc:
                _add("openai_astra_live_ping", False, str(exc))
        if prov_status["anthropic"]:
            any_pinged = True
            try:
                _, cli = create_multimodal_client("anthropic")
                ping = cli.ping_model("claude-haiku-5-5")
                _add("anthropic_live_ping", True, f"{ping['model']} replied {ping['reply']!r} in {ping['latency_ms']} ms")
            except Exception as exc:
                _add("anthropic_live_ping", False, str(exc))
        if not any_pinged:
            _add("multimodal_live_ping", False, "skipped: no provider API key configured")

    # 7. Multi-Agent Skill Discovery Check (Antigravity, Codex, Claude Code, OpenCode, Cursor)
    agent_checks = {
        "antigravity": (Path.cwd() / ".agents" / "skills" / "gemini-video-dna" / "SKILL.md").is_file()
        or (Path.home() / ".gemini" / "config" / "skills" / "gemini-video-dna" / "SKILL.md").is_file(),
        "codex": (Path.cwd() / ".agents" / "skills" / "gemini-video-dna" / "SKILL.md").is_file()
        or (Path.home() / ".codex" / "skills" / "gemini-video-dna" / "SKILL.md").is_file(),
        "claude": (Path.cwd() / ".claude" / "skills" / "gemini-video-dna" / "SKILL.md").is_file()
        or (Path.home() / ".claude" / "skills" / "gemini-video-dna" / "SKILL.md").is_file(),
        "opencode": (Path.cwd() / ".opencode" / "skills" / "gemini-video-dna" / "SKILL.md").is_file()
        or (Path.home() / ".config" / "opencode" / "skills" / "gemini-video-dna" / "SKILL.md").is_file()
        or (Path.cwd() / ".agents" / "skills" / "gemini-video-dna" / "SKILL.md").is_file(),
        "cursor": (Path.cwd() / ".cursor" / "rules" / "gemini-video-dna.mdc").is_file(),
    }
    _add(
        "agent_skills",
        any(agent_checks.values()),
        ", ".join(f"{k}={v}" for k, v in agent_checks.items()),
        critical=False,
    )

    all_critical_ok = all(c["ok"] for c in checks if c["critical"])
    return {
        "healthy": all_critical_ok,
        "supported_gemini4_models": list(GEMINI4_MODELS.keys()),
        "supported_openai_models": list(OPENAI_MODELS.keys()),
        "supported_anthropic_models": list(ANTHROPIC_MODELS.keys()),
        "supported_video_gen_model": GEMINI_OMNI_MODEL,
        "configured_providers": prov_status,
        "installed_agents": agent_checks,
        "checks": checks,
    }


REQUIRED_VAULT_FILES = (
    "STYLE.md",
    "SKILL.md",
    "report.html",
    "manifest.json",
    "dna/director_dna.json",
    "dna/personalization.json",
    "dna/base_dna_snapshot.json",
    "dna/color_grade.json",
    "dna/grade.cube",
    "dna/lighting_camera.json",
    "dna/editing_rhythm.json",
    "dna/typography_hud.json",
    "dna/captions.ass",
    "dna/style_tokens.css",
    "dna/audio_dna.json",
    "dna/shots.json",
    "dna/production_forensics.json",
    "dna/toolchain_repos.json",
    "refs/master_storyboard.jpg",
    "refs/color_palette.png",
    "refs/lighting_rig.svg",
    "refs/audio_profile.png",
    "prompts/new_topic_director.md",
    "prompts/gemini_omni_prompts.json",
    "prompts/ffmpeg_grade_chain.sh",
    "nle/timeline.edl",
    "nle/timeline.fcpxml",
    "nle/davinci_resolve_recipe.json",
    "nle/remotion_style.ts",
)


def _validate_cube_lut(lut_path: Path) -> tuple[bool, str]:
    size = 0
    triplets = 0
    for raw in lut_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith(("TITLE", "DOMAIN_MIN", "DOMAIN_MAX")):
            continue
        if line.startswith("LUT_3D_SIZE"):
            parts = line.split()
            size = int(parts[1])
            continue
        vals = line.split()
        if len(vals) != 3:
            return False, f"Invalid LUT row: {line!r}"
        r, g, b = float(vals[0]), float(vals[1]), float(vals[2])
        if not (0.0 <= r <= 1.0 and 0.0 <= g <= 1.0 and 0.0 <= b <= 1.0):
            return False, f"Out-of-range LUT entry: {r}, {g}, {b}"
        triplets += 1
    expected = size**3
    if size < 2 or triplets != expected:
        return False, f"Expected {expected} RGB triplets for LUT_3D_SIZE {size}, found {triplets}"
    return True, f"valid {size}x{size}x{size} 3D LUT ({triplets} entries in [0,1])"


def _validate_markdown_frontmatter(md_path: Path, required_keys: tuple[str, ...]) -> tuple[bool, str]:
    text = md_path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        return False, "Missing opening YAML frontmatter delimiter"
    parts = text.split("---\n", 2)
    if len(parts) < 3:
        return False, "Malformed YAML frontmatter block"
    meta = yaml.safe_load(parts[1])
    if not isinstance(meta, dict):
        return False, "Frontmatter did not parse to a YAML mapping"
    missing = [k for k in required_keys if not meta.get(k)]
    if missing:
        return False, f"Missing required frontmatter keys: {missing}"
    return True, f"valid frontmatter ({', '.join(required_keys)})"


def verify_vault(vault_dir: str | Path) -> dict[str, Any]:
    """Run a 10-point forensic integrity checkup on a generated Style Vault."""
    vault = Path(vault_dir).expanduser().resolve()
    checks: list[dict[str, Any]] = []

    def _add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": ok, "detail": detail})

    if not vault.is_dir():
        return {"valid": False, "vault_dir": str(vault), "checks": [{"name": "exists", "ok": False, "detail": "Directory not found"}]}

    # 1. Required files present
    missing = [rel for rel in REQUIRED_VAULT_FILES if not (vault / rel).is_file()]
    _add(
        "required_files",
        len(missing) == 0,
        f"all {len(REQUIRED_VAULT_FILES)} core vault files present" if not missing else f"missing: {missing}",
    )

    # 2. SHA-256 manifest verification
    manifest_p = vault / "manifest.json"
    if manifest_p.is_file():
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        mismatches = []
        for rel, info in (manifest.get("files") or {}).items():
            fp = vault / rel
            if not fp.is_file():
                mismatches.append(f"{rel}:missing")
            elif _sha256(fp) != info.get("sha256"):
                mismatches.append(f"{rel}:checksum_mismatch")
        _add(
            "sha256_manifest",
            len(mismatches) == 0,
            f"verified {len(manifest.get('files') or {})} file checksums" if not mismatches else f"issues: {mismatches[:5]}",
        )
    else:
        _add("sha256_manifest", False, "manifest.json missing")

    # 3. 3D .cube LUT validation
    lut_p = vault / "dna" / "grade.cube"
    if lut_p.is_file():
        ok, msg = _validate_cube_lut(lut_p)
        _add("cube_3d_lut", ok, msg)
    else:
        _add("cube_3d_lut", False, "dna/grade.cube missing")

    # 4. All DNA & Prompt JSON files parse cleanly
    json_errors = []
    json_files = list((vault / "dna").glob("*.json")) + list((vault / "prompts").glob("*.json"))
    for jf in json_files:
        try:
            json.loads(jf.read_text(encoding="utf-8"))
        except Exception as exc:
            json_errors.append(f"{jf.name}: {exc}")
    _add("json_schemas", len(json_errors) == 0, f"parsed {len(json_files)} JSON files cleanly" if not json_errors else "; ".join(json_errors))

    # 5. SKILL.md Antigravity frontmatter validation
    skill_p = vault / "SKILL.md"
    if skill_p.is_file():
        ok, msg = _validate_markdown_frontmatter(skill_p, ("name", "description"))
        _add("skill_md_frontmatter", ok, msg)
    else:
        _add("skill_md_frontmatter", False, "SKILL.md missing")

    # 6. STYLE.md L0 manifest frontmatter validation
    style_p = vault / "STYLE.md"
    if style_p.is_file():
        ok, msg = _validate_markdown_frontmatter(style_p, ("format", "schema_version", "style_slug"))
        _add("style_md_frontmatter", ok, msg)
    else:
        _add("style_md_frontmatter", False, "STYLE.md missing")

    # 7. FFmpeg grade script syntax validation (`bash -n`)
    sh_p = vault / "prompts" / "ffmpeg_grade_chain.sh"
    if sh_p.is_file():
        res = subprocess.run(["bash", "-n", str(sh_p)], capture_output=True, text=True)
        _add("ffmpeg_script_syntax", res.returncode == 0, "bash -n passed" if res.returncode == 0 else res.stderr.strip())
    else:
        _add("ffmpeg_script_syntax", False, "prompts/ffmpeg_grade_chain.sh missing")

    # 8. ASS subtitle template validation
    ass_p = vault / "dna" / "captions.ass"
    if ass_p.is_file():
        txt = ass_p.read_text(encoding="utf-8")
        ok = "[Script Info]" in txt and "[V4+ Styles]" in txt and "[Events]" in txt
        _add("captions_ass_valid", ok, "valid ASS v4.00+ template" if ok else "missing required ASS sections")
    else:
        _add("captions_ass_valid", False, "dna/captions.ass missing")

    # 9. Lighting rig SVG validation
    svg_p = vault / "refs" / "lighting_rig.svg"
    if svg_p.is_file():
        txt = svg_p.read_text(encoding="utf-8")
        ok = "<svg" in txt and "</svg>" in txt
        _add("lighting_rig_svg", ok, "valid SVG blueprint" if ok else "malformed SVG")
    else:
        _add("lighting_rig_svg", False, "refs/lighting_rig.svg missing")

    # 10. HTML report validation
    html_p = vault / "report.html"
    if html_p.is_file():
        txt = html_p.read_text(encoding="utf-8")
        ok = "<!DOCTYPE html>" in txt and "</html>" in txt and len(txt) > 1000
        _add("report_html", ok, f"valid standalone HTML ({len(txt)} bytes)" if ok else "incomplete HTML")
    else:
        _add("report_html", False, "report.html missing")

    return {
        "valid": all(c["ok"] for c in checks),
        "vault_dir": str(vault),
        "passed": sum(1 for c in checks if c["ok"]),
        "total": len(checks),
        "checks": checks,
    }
