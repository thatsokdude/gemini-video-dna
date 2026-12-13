"""Command-line interface for gemini-video-dna."""

from __future__ import annotations

import argparse
import hashlib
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
from .personalize import StyleOverrides
from .pipeline import analyze_video, direct_new_video, personalize_vault
from .proof_gate import build_automated_proof_video, run_frame_by_frame_proof_audit
from .repo_matcher import recommend_toolchain_repos, search_github_repos
from .vault import install_vault_skill


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def _overrides_from_args(args: argparse.Namespace) -> StyleOverrides | None:
    """Merge optional --overrides YAML/JSON file with inline CLI personalization flags."""
    base: dict[str, Any] = {}
    if getattr(args, "overrides", None):
        base = StyleOverrides.from_file(args.overrides).to_dict()

    inline_map = {
        "custom_codename": getattr(args, "custom_codename", None),
        "brand_name": getattr(args, "brand", None),
        "creator_persona": getattr(args, "persona", None),
        "accent_color_hex": getattr(args, "accent_color", None),
        "lighting_notes": getattr(args, "lighting_note", None),
        "camera_rig_feel": getattr(args, "camera_rig", None),
        "caption_primary_hex": getattr(args, "caption_color", None),
        "caption_highlight_hex": getattr(args, "caption_highlight", None),
        "caption_font_archetype": getattr(args, "caption_font", None),
        "grade_archetype": getattr(args, "grade_archetype", None),
    }
    for k, v in inline_map.items():
        if v:
            base[k] = v

    if getattr(args, "kelvin_shift", 0):
        base["kelvin_shift"] = int(args.kelvin_shift)
    if getattr(args, "target_kelvin", None) is not None:
        base["target_kelvin"] = int(args.target_kelvin)
    if getattr(args, "sat_scale", None) is not None:
        base["saturation_scale"] = float(args.sat_scale)
    if getattr(args, "contrast_scale", None) is not None:
        base["contrast_scale"] = float(args.contrast_scale)
    if getattr(args, "pace_scale", None) is not None:
        base["pacing_scale"] = float(args.pace_scale)
    if getattr(args, "grain_scale", None) is not None:
        base["grain_scale"] = float(args.grain_scale)
    if getattr(args, "vignette_scale", None) is not None:
        base["vignette_scale"] = float(args.vignette_scale)

    for arg_name, field_name in (
        ("trait", "characteristic_traits"),
        ("do_rule", "extra_do_rules"),
        ("never_rule", "extra_never_rules"),
        ("brand_color", "brand_palette_hex"),
    ):
        vals = getattr(args, arg_name, None) or []
        if vals:
            existing = list(base.get(field_name) or [])
            base[field_name] = existing + list(vals)

    ov = StyleOverrides.from_dict(base)
    return None if ov.is_empty() else ov


def _add_personalization_flags(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("Personalization (optional layer on top of exact base style)")
    g.add_argument("-i", "--interactive", action="store_true", help="Ask interactively before creating Style Vault & Skill if you want to customize color/traits")
    g.add_argument("--exact", action="store_true", help="Lock 100%% exact reverse-engineered style with zero custom overrides")
    g.add_argument("--overrides", help="Path to YAML or JSON StyleOverrides file")
    g.add_argument("--brand", help="Your creator/brand name to attach to the style")
    g.add_argument("--custom-codename", help="Override style codename")
    g.add_argument("--persona", help="Your personal creator persona / tone")
    g.add_argument("--accent-color", help="Signature accent & caption highlight hex color (e.g. #00F5D4)")
    g.add_argument("--brand-color", action="append", default=[], help="Additional brand palette hex color (repeatable)")
    g.add_argument("--kelvin-shift", type=int, default=0, help="Warmth shift in Kelvin baked into .cube LUT (e.g. +400 warmer, -400 cooler)")
    g.add_argument("--target-kelvin", type=int, help="Explicit Kelvin target baked into .cube LUT (2500-10000)")
    g.add_argument("--sat-scale", type=float, help="Saturation multiplier baked into .cube LUT (e.g. 1.15)")
    g.add_argument("--contrast-scale", type=float, help="Contrast multiplier baked into .cube LUT (e.g. 1.10)")
    g.add_argument("--grain-scale", type=float, help="Film grain multiplier (e.g. 0.0 to remove, 1.5 more filmic)")
    g.add_argument("--vignette-scale", type=float, help="Vignette multiplier (e.g. 0.0 to remove, 1.3 stronger)")
    g.add_argument("--grade-archetype", help="Override grade archetype label")
    g.add_argument("--pace-scale", type=float, help="Editing pace multiplier (<1.0 faster cuts, >1.0 slower)")
    g.add_argument("--lighting-note", help="Custom personal lighting touch (e.g. subtle cyan rim light)")
    g.add_argument("--camera-rig", help="Override camera rig feel (e.g. gimbal_or_slider_smooth)")
    g.add_argument("--caption-color", help="Caption primary text hex color (e.g. #FFFFFF)")
    g.add_argument("--caption-highlight", help="Caption keyword highlight hex color (e.g. #FACC15)")
    g.add_argument("--caption-font", help="Caption font archetype (bold_geometric_sans, editorial_serif, monospace_tech, etc.)")
    g.add_argument("--trait", action="append", default=[], help="Personal characteristic trademark/prop/motif (repeatable)")
    g.add_argument("--do-rule", action="append", default=[], help="Extra ALWAYS-DO creative rule (repeatable)")
    g.add_argument("--never-rule", action="append", default=[], help="Extra NEVER-DO constraint (repeatable)")


def _cmd_analyze(args: argparse.Namespace) -> int:
    overrides = None if args.exact else _overrides_from_args(args)
    interactive = bool(args.interactive) and not bool(args.exact) and overrides is None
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
        overrides=overrides,
        interactive=interactive,
        search_github_repos=bool(getattr(args, "search_github", False)),
    )
    if args.json:
        _print_json(result)
    else:
        pers = result.get("personalization") or {}
        mode_lbl = "PERSONALIZED (base + signature)" if pers.get("personalized") else "EXACT reference fidelity"
        print(f"[OK] Style Vault created: {result['vault_dir']}")
        print(f"     Codename:   {result['codename']} ({result['style_slug']})")
        print(f"     Style Mode: {mode_lbl}")
        print(f"     Shots:      {result['shot_count']}  |  Vault files: {result['file_count']}")
        print(f"     Engine:     {result['gemini4_info']['mode']} (tier={result['gemini4_info']['tier']})")
        if result["installed_skill_path"]:
            print(f"     Skill:      {result['installed_skill_path']}")
        print(f"     Report:     {Path(result['vault_dir']) / 'report.html'}")
        print(f"     Next step:  video-dna verify \"{result['vault_dir']}\"")
    return 0


def _cmd_personalize(args: argparse.Namespace) -> int:
    overrides = None if (args.reset_to_exact or args.exact) else _overrides_from_args(args)
    interactive = bool(args.interactive) and not bool(args.reset_to_exact) and not bool(args.exact) and overrides is None
    result = personalize_vault(
        args.vault,
        overrides=overrides,
        interactive=interactive,
        reset_to_exact=bool(args.reset_to_exact or args.exact),
        reinstall_skill=bool(args.reinstall_skill),
        global_skill=bool(args.global_skill),
    )
    if args.json:
        _print_json(result)
    else:
        pers = result.get("personalization") or {}
        mode_lbl = "PERSONALIZED (base + signature)" if pers.get("personalized") else "EXACT reference fidelity"
        print(f"[OK] Style Vault updated: {result['vault_dir']}")
        print(f"     Codename:   {result['codename']}  |  Mode: {mode_lbl}")
        for ch in pers.get("applied_changes") or []:
            print(f"     * {ch}")
        if result.get("installed_skill_path"):
            print(f"     Skill:      {result['installed_skill_path']}")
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
                    "personalized": data.get("personalized", False),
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
            tag = "custom" if v.get("personalized") else "exact"
            print(f"- {v['style_slug']:24s} | {v['codename']} [{tag}] ({v['mode']}, {v['files']} files) -> {v['path']}")
    return 0


def _cmd_recommend_repos(args: argparse.Namespace) -> int:
    if args.vault:
        vault = Path(args.vault).expanduser().resolve()
        if not (vault / "manifest.json").is_file():
            print(f"[ERROR] Not a valid Style Vault: {vault}", file=sys.stderr)
            return 1
        color = json.loads((vault / "dna" / "color_grade.json").read_text(encoding="utf-8"))
        lc = json.loads((vault / "dna" / "lighting_camera.json").read_text(encoding="utf-8"))
        director = json.loads((vault / "dna" / "director_dna.json").read_text(encoding="utf-8"))
        typo = json.loads((vault / "dna" / "typography_hud.json").read_text(encoding="utf-8"))
        res = recommend_toolchain_repos(
            color_dna=color,
            lighting_dna=lc.get("lighting") or {},
            motion_summary=lc.get("motion") or {},
            director_dna=director,
            typography=typo,
            search_github=bool(args.search_github),
            custom_query=args.query,
        )
        # Refresh vault's dna/toolchain_repos.json when live search ran and keep manifest.json SHA-256 synced
        if args.search_github or args.query:
            tc_path = vault / "dna" / "toolchain_repos.json"
            raw_bytes = (json.dumps(res, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
            tc_path.write_bytes(raw_bytes)
            mf_path = vault / "manifest.json"
            mf = json.loads(mf_path.read_text(encoding="utf-8"))
            mf.setdefault("files", {})["dna/toolchain_repos.json"] = {
                "bytes": len(raw_bytes),
                "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            }
            mf["file_count"] = len(mf["files"])
            mf_path.write_text(json.dumps(mf, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        if not args.query:
            print("[ERROR] Provide either a <vault> path or --query '<capability>'.", file=sys.stderr)
            return 1
        res = {"query": args.query, "live_github_discoveries": {args.query: search_github_repos(args.query, limit=args.limit)}}

    if args.json:
        _print_json(res)
    else:
        if res.get("preferred_renderer"):
            print(f"Preferred Programmatic Renderer: {res['preferred_renderer']}")
            print(f"Detected Capabilities: {', '.join(res.get('detected_capabilities') or [])}")
            print("\nMatched Open-Source GitHub Toolchain:")
            for r in res.get("recommended_repos") or []:
                print(f"  - {r['repo']:34s} [{r['category']}]  ->  {r['install_hint']}")
        for q, hits in (res.get("live_github_discoveries") or {}).items():
            print(f"\nLive GitHub Search ({q!r}):")
            for h in hits:
                print(f"  * {h['repo']:36s} ★{h.get('stars', 0):<6d}  {h.get('description', '')[:90]}")
    return 0


def _cmd_proof_check(args: argparse.Namespace) -> int:
    vault = Path(args.vault).expanduser().resolve()
    if args.proof_video:
        pvid = Path(args.proof_video).expanduser().resolve()
    elif args.simulate_proof:
        pvid = build_automated_proof_video(vault, topic=args.topic, duration_s=args.duration)
    else:
        print("[ERROR] Pass --proof-video <10s_test.mp4> OR --simulate-proof to run the 10s frame-by-frame proof gate.", file=sys.stderr)
        return 1

    audit = run_frame_by_frame_proof_audit(
        vault,
        pvid,
        topic=args.topic,
        min_score=args.min_score,
        use_vlm=bool(args.vlm),
        tier=args.tier,
        install_skill_on_pass=bool(args.install_skill_on_pass),
        global_skill=bool(args.global_skill),
    )
    if args.json:
        _print_json(audit)
    else:
        badge = "PASS" if audit["passed"] else "FAIL (SKILL LOCKED)"
        print(f"[{badge}] Frame-by-Frame Proof Gate: {audit['overall_proof_score']}/100 (min {audit['min_required_score']})")
        print(f"  Topic:            {audit['proof_topic']}")
        print(f"  Frames Audited:   {audit['frames_audited']} (outliers: {audit['outlier_frame_count']})")
        print(f"  Comparison Sheet: {audit['comparison_sheet']}")
        for dim, sc in audit["dimension_scores"].items():
            print(f"  - {dim:24s}: {sc}/100")
        if audit["discrepancies"]:
            print("  Discrepancies to fix before installing Skill:")
            for d in audit["discrepancies"]:
                print(f"    * {d}")
        if audit["skill_installed"]:
            print(f"  [OK] Proof passed — Skill unlocked & installed: {audit['installed_skill_path']}")
    return 0 if audit["passed"] else 1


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
    pa.add_argument("--search-github", action="store_true", help="Live-search GitHub for top open-source 2D/3D/camera/blur/sourcing repos matching this video")
    pa.add_argument("--install-skill", action="store_true", help="Auto-install generated Style Vault SKILL.md into Antigravity")
    pa.add_argument("--global-skill", action="store_true", help="Install skill globally into ~/.gemini/config/skills")
    pa.add_argument("--json", action="store_true", help="Print structured JSON output")
    _add_personalization_flags(pa)
    pa.set_defaults(func=_cmd_analyze)

    pr = sub.add_parser("recommend-repos", help="Recommend & live-search best open-source GitHub repos for real-footage sourcing and 2D/3D animation")
    pr.add_argument("vault", nargs="?", help="Optional Style Vault directory to match capabilities against")
    pr.add_argument("--search-github", action="store_true", help="Run live GitHub repository search for detected capabilities")
    pr.add_argument("--query", help="Custom GitHub capability query (e.g. 'three.js smooth camera orbit')")
    pr.add_argument("--limit", type=int, default=5, help="Max live GitHub results per query")
    pr.add_argument("--json", action="store_true")
    pr.set_defaults(func=_cmd_recommend_repos)

    ppr = sub.add_parser("proof-check", help="Run 10s frame-by-frame Proof-of-Fidelity Gate BEFORE locking/installing the Style Skill")
    ppr.add_argument("vault", help="Path to Style Vault directory")
    ppr.add_argument("--proof-video", help="Path to your 10s different-topic test video built in this vault's style")
    ppr.add_argument("--simulate-proof", action="store_true", help="Auto-build a 10s different-topic proof video applying all vault artifacts & audit it")
    ppr.add_argument("--topic", default="Coffee Roasting Craft", help="Different topic used for the 10s proof test")
    ppr.add_argument("--duration", type=float, default=10.0, help="Proof video duration in seconds (default: 10s)")
    ppr.add_argument("--min-score", type=float, default=75.0, help="Minimum 0-100 fidelity score required to pass & unlock Skill")
    ppr.add_argument("--vlm", action="store_true", help="Also run Gemini 4 Carbon side-by-side frame critic")
    ppr.add_argument("--tier", choices=["ultra", "balanced", "fast", "free"], default="balanced")
    ppr.add_argument("--install-skill-on-pass", action="store_true", help="Install SKILL.md into Antigravity ONLY if Proof Gate passes")
    ppr.add_argument("--global-skill", action="store_true", help="Install skill globally into ~/.gemini/config/skills on pass")
    ppr.add_argument("--json", action="store_true")
    ppr.set_defaults(func=_cmd_proof_check)

    pp = sub.add_parser("personalize", help="Layer personal color/characteristic tweaks onto an existing Style Vault (or reset to exact)")
    pp.add_argument("vault", help="Path to existing Style Vault directory")
    pp.add_argument("--reset-to-exact", action="store_true", help="Restore 100%% exact unmodified reverse-engineered style from base snapshot")
    pp.add_argument("--reinstall-skill", action="store_true", help="Re-install updated SKILL.md into Antigravity")
    pp.add_argument("--global-skill", action="store_true", help="Install skill globally into ~/.gemini/config/skills")
    pp.add_argument("--json", action="store_true")
    _add_personalization_flags(pp)
    pp.set_defaults(func=_cmd_personalize)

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
