"""Command-line interface for gemini-video-dna."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .compare import compare_style_fidelity
from .doctor import run_doctor, verify_vault
from .gemini4_client import Gemini4Client
from .pipeline import analyze_video, direct_new_video
from .vault import install_vault_skill


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def _cmd_analyze(args: argparse.Namespace) -> int:
    result = analyze_video(
        args.video,
        output_dir=args.output,
        style_name=args.name,
        tier=args.tier,
        use_agentic_video=not args.static_video,
        offline=args.offline,
        max_gemini_shots=args.max_shots,
        install_skill=args.install_skill,
        global_skill=args.global_skill,
    )
    if args.json:
        _print_json(result)
    else:
        print(f"[OK] Style Vault created: {result['vault_dir']}")
        print(f"     Codename:   {result['codename']} ({result['style_slug']})")
        print(f"     Shots:      {result['shot_count']}  |  Vault files: {result['file_count']}")
        print(f"     Engine:     {result['gemini4_info']['mode']} (tier={result['gemini4_info']['tier']})")
        if result["installed_skill_path"]:
            print(f"     Skill:      {result['installed_skill_path']}")
        print(f"     Report:     {Path(result['vault_dir']) / 'report.html'}")
        print(f"     Next step:  video-dna verify \"{result['vault_dir']}\"")
    return 0


def _cmd_direct(args: argparse.Namespace) -> int:
    result = direct_new_video(
        args.vault,
        topic=args.topic,
        duration_s=args.duration,
        aspect_ratio=args.aspect,
        notes=args.notes or "",
        output_dir=args.output,
        tier=args.tier,
        offline=args.offline,
    )
    if args.json:
        _print_json(result)
    else:
        print(f"[OK] Production plan generated: {result['plan_path']}")
        print(f"     Title:      {result['project_title']}")
        print(f"     Shots:      {result['shot_count']}  |  Gemini Omni batches: {result['batch_count']}")
        print(f"     Dry-run:    video-dna generate \"{result['plan_path']}\" --dry-run")
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    plan_p = Path(args.plan).expanduser().resolve()
    if not plan_p.is_file():
        print(f"[ERROR] Production plan not found: {plan_p}", file=sys.stderr)
        return 1
    plan = json.loads(plan_p.read_text(encoding="utf-8"))
    batches = plan.get("gemini_omni_batches") or []
    vault_p = Path(plan.get("vault_path", "")) if plan.get("vault_path") else None

    if not args.execute:
        summary = {
            "mode": "dry_run",
            "model": "gemini-omni-1.2-flash",
            "project_title": plan.get("project_title"),
            "batch_count": len(batches),
            "total_duration_s": round(sum(float(b.get("duration_s", 0)) for b in batches), 2),
            "batches": [
                {"batch_id": b.get("batch_id"), "shots": b.get("shot_indices"), "duration_s": b.get("duration_s")}
                for b in batches
            ],
            "note": "Re-run with --execute to invoke Gemini Omni 1.2 Flash (incurs API usage).",
        }
        _print_json(summary)
        return 0

    g4 = Gemini4Client()
    out_clips_dir = plan_p.parent / "generated_clips"
    out_clips_dir.mkdir(parents=True, exist_ok=True)
    ref_images = sorted((vault_p / "refs" / "keyframes").glob("shot_*_hero.jpg"))[:6] if vault_p and vault_p.is_dir() else []

    results = []
    saved_clips: list[Path] = []
    for b in batches:
        bid = b.get("batch_id", f"G{len(results) + 1}")
        clip_out = out_clips_dir / f"{bid}.mp4"
        r = g4.generate_omni_video(
            prompt=str(b.get("prompt") or ""),
            reference_images=ref_images,
            out_path=clip_out,
        )
        results.append({"batch_id": bid, **r})
        if r.get("saved"):
            saved_clips.append(clip_out)

    final_output = ""
    if saved_clips:
        concat_list = out_clips_dir / "concat.txt"
        concat_list.write_text("".join(f"file '{c.resolve()}'\n" for c in saved_clips), encoding="utf-8")
        assembled = plan_p.parent / "assembled_raw.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(assembled)],
            check=True,
            capture_output=True,
        )
        final_output = str(assembled)
        if args.grade and vault_p and (vault_p / "prompts" / "ffmpeg_grade_chain.sh").is_file():
            graded = plan_p.parent / "final_graded.mp4"
            subprocess.run(
                ["bash", str(vault_p / "prompts" / "ffmpeg_grade_chain.sh"), str(assembled), str(graded)],
                check=True,
            )
            final_output = str(graded)

    _print_json({"mode": "executed", "results": results, "final_output": final_output})
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    res = compare_style_fidelity(args.reference, args.candidate, use_vlm=args.vlm, tier=args.tier)
    if args.json:
        _print_json(res)
    else:
        print(f"STYLE FIDELITY SCORE: {res['overall_fidelity_score']}/100  [{res['verdict']}]")
        for dim, score in res["dimension_scores"].items():
            print(f"  - {dim:20s}: {score}/100")
        if res["actionable_deltas"]:
            print("Actionable fixes:")
            for d in res["actionable_deltas"]:
                print(f"  * {d}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    res = verify_vault(args.vault)
    if args.json:
        _print_json(res)
    else:
        status = "PASS" if res["valid"] else "FAIL"
        print(f"[{status}] Style Vault Verification ({res['passed']}/{res['total']} checks passed): {res['vault_dir']}")
        for c in res["checks"]:
            mark = "OK  " if c["ok"] else "FAIL"
            print(f"  [{mark}] {c['name']:22s} — {c['detail']}")
    return 0 if res["valid"] else 1


def _cmd_doctor(args: argparse.Namespace) -> int:
    res = run_doctor(live_ping=args.live)
    if args.json:
        _print_json(res)
    else:
        status = "HEALTHY" if res["healthy"] else "ISSUES FOUND"
        print(f"[{status}] gemini-video-dna v{__version__} Doctor")
        print(f"  Gemini 4 Models: {', '.join(res['supported_gemini4_models'])}")
        print(f"  Video Gen Model: {res['supported_video_gen_model']}")
        for c in res["checks"]:
            mark = "OK  " if c["ok"] else ("WARN" if not c["critical"] else "FAIL")
            print(f"  [{mark}] {c['name']:24s} — {c['detail']}")
    return 0 if res["healthy"] else 1


def _cmd_install_skill(args: argparse.Namespace) -> int:
    if args.vault:
        dest = install_vault_skill(args.vault, global_install=args.global_skill)
        print(f"[OK] Installed generated Style Vault skill to: {dest}")
        return 0

    # Install core gemini-video-dna Antigravity skill
    repo_root = Path(__file__).resolve().parent.parent
    src_dir = repo_root / "skills" / "gemini-video-dna"
    if not (src_dir / "SKILL.md").is_file():
        print(f"[ERROR] Core skill directory not found at {src_dir}", file=sys.stderr)
        return 1
    base = (Path.home() / ".gemini" / "config" / "skills") if args.global_skill else (Path.cwd() / ".agents" / "skills")
    dest_dir = base / "gemini-video-dna"
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    shutil.copytree(src_dir, dest_dir)
    print(f"[OK] Installed core gemini-video-dna skill to: {dest_dir / 'SKILL.md'}")
    return 0


def _cmd_list_styles(args: argparse.Namespace) -> int:
    root = Path(args.dir).expanduser().resolve()
    vaults = []
    if root.is_dir():
        for mf in sorted(root.glob("*/manifest.json")):
            data = json.loads(mf.read_text(encoding="utf-8"))
            vaults.append(
                {
                    "style_slug": data.get("style_slug"),
                    "codename": data.get("codename"),
                    "path": str(mf.parent),
                    "files": data.get("file_count"),
                    "mode": (data.get("gemini4_info") or {}).get("mode"),
                }
            )
    if args.json:
        _print_json(vaults)
    elif not vaults:
        print(f"No Style Vaults found under {root}")
    else:
        for v in vaults:
            print(f"- {v['style_slug']:24s} | {v['codename']} ({v['mode']}, {v['files']} files) -> {v['path']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="video-dna",
        description="Gemini 4-native Video Reverse-Engineering & Director Style-Cloning Engine",
    )
    p.add_argument("--version", action="version", version=f"gemini-video-dna {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    pa = sub.add_parser("analyze", help="Reverse-engineer a video into a complete Style Vault + Antigravity Skill")
    pa.add_argument("video", help="Path to reference video file (.mp4, .mov, .mkv)")
    pa.add_argument("-o", "--output", help="Output Style Vault directory (default: ./styles/<slug>)")
    pa.add_argument("--name", help="Custom style slug / codename")
    pa.add_argument("--tier", choices=["ultra", "balanced", "fast", "free"], default="balanced", help="Gemini 4 tier routing")
    pa.add_argument("--static-video", action="store_true", help="Disable Agentic Video Understanding and use static FPS sampling")
    pa.add_argument("--offline", action="store_true", help="Run local pixel/lighting/motion/audio forensics without Gemini API calls")
    pa.add_argument("--max-shots", type=int, default=12, help="Max shots to send for Gemini 4 per-shot deep dive")
    pa.add_argument("--install-skill", action="store_true", help="Auto-install generated Style Vault SKILL.md into Antigravity")
    pa.add_argument("--global-skill", action="store_true", help="Install skill globally into ~/.gemini/config/skills")
    pa.add_argument("--json", action="store_true", help="Print structured JSON output")
    pa.set_defaults(func=_cmd_analyze)

    pd = sub.add_parser("direct", help="Direct a brand-new video on a new topic using a Style Vault")
    pd.add_argument("vault", help="Path to Style Vault directory")
    pd.add_argument("--topic", required=True, help="New video topic to direct in this exact style")
    pd.add_argument("--duration", type=float, default=45.0, help="Target video duration in seconds")
    pd.add_argument("--aspect", help="Target aspect ratio (e.g. 9:16, 16:9, 1:1)")
    pd.add_argument("--notes", help="Additional creative instructions")
    pd.add_argument("-o", "--output", help="Output directory for production plan")
    pd.add_argument("--tier", choices=["ultra", "balanced", "fast", "free"], default="balanced")
    pd.add_argument("--offline", action="store_true", help="Generate deterministic blueprint without API call")
    pd.add_argument("--json", action="store_true")
    pd.set_defaults(func=_cmd_direct)

    pg = sub.add_parser("generate", help="Generate video batches via Gemini Omni 1.2 Flash (dry-run by default)")
    pg.add_argument("plan", help="Path to production_plan.json")
    pg.add_argument("--dry-run", action="store_true", help="Preview generation batches without API calls (default)")
    pg.add_argument("--execute", action="store_true", help="Execute Gemini Omni 1.2 Flash generation calls")
    pg.add_argument("--grade", action="store_true", help="Apply Style Vault 3D .cube LUT & LUFS mastering after generation")
    pg.set_defaults(func=_cmd_generate)

    pc = sub.add_parser("compare", help="Score style fidelity (0-100) between a Style Vault/reference and a new video")
    pc.add_argument("reference", help="Path to Style Vault directory or original reference video")
    pc.add_argument("candidate", help="Path to newly created video")
    pc.add_argument("--vlm", action="store_true", help="Also run Gemini 4 Carbon Visual Critic")
    pc.add_argument("--tier", choices=["ultra", "balanced", "fast", "free"], default="balanced")
    pc.add_argument("--json", action="store_true")
    pc.set_defaults(func=_cmd_compare)

    pv = sub.add_parser("verify", help="Run 10-point forensic integrity checkup on a Style Vault")
    pv.add_argument("vault", help="Path to Style Vault directory")
    pv.add_argument("--json", action="store_true")
    pv.set_defaults(func=_cmd_verify)

    pdoc = sub.add_parser("doctor", help="Check environment, FFmpeg, google-genai Gemini 4 SDK, and credentials")
    pdoc.add_argument("--live", action="store_true", help="Ping gemini-4-hydrogen live to confirm API access")
    pdoc.add_argument("--json", action="store_true")
    pdoc.set_defaults(func=_cmd_doctor)

    pi = sub.add_parser("install-skill", help="Install the core skill or a Style Vault's generated skill into Antigravity")
    pi.add_argument("--vault", help="Optional Style Vault path (omit to install core gemini-video-dna skill)")
    pi.add_argument("--global", dest="global_skill", action="store_true", help="Install to ~/.gemini/config/skills")
    pi.set_defaults(func=_cmd_install_skill)

    pl = sub.add_parser("list-styles", help="List available Style Vaults")
    pl.add_argument("dir", nargs="?", default="styles", help="Styles directory (default: ./styles)")
    pl.add_argument("--json", action="store_true")
    pl.set_defaults(func=_cmd_list_styles)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
