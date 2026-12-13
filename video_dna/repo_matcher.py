"""Open-Source GitHub Toolchain Matcher & Live GitHub Repository Discovery Engine.

Enforces two core reverse-engineering rules:
1. REAL-LIFE FOOTAGE & PHOTOS MUST NEVER BE FAKED WITH CODE:
   Routes live-action, documentary, product-photo, and archival shots to real-world
   media-sourcing GitHub repos (``thatsokdude/unlimited-video-asset``, ``yt-dlp/yt-dlp``,
   ``mikf/gallery-dl``) so the agent searches & downloads real matching footage/photos
   and grades/edits them through the Style Vault's 3D LUT + camera/audio chain.
2. 2D/3D ANIMATION, MOTION GRAPHICS, SMOOTH CAMERAS & SHADERS USE BEST-IN-CLASS GITHUB REPOS:
   Inspects the extracted Style DNA (3D camera moves, Gaussian/DOF blur, bloom/halation,
   kinetic typography, 2D vector/hand-drawn motion) and selects optimal open-source repos
   for rendering in **Remotion** or **HyperFrames** — plus dynamically searches GitHub
   live (via ``gh search repos`` or GitHub Search API) for specialized libraries.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class RepoRecommendation:
    repo: str
    url: str
    category: str
    capabilities: tuple[str, ...]
    why: str
    install_hint: str
    renderer_compat: tuple[str, ...] = ("remotion", "hyperframes", "ffmpeg")
    source: str = "curated"
    stars: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Curated, production-proven open-source GitHub repos organized by reverse-engineering need
CURATED_REPOS: tuple[RepoRecommendation, ...] = (
    # --- Real-Life Footage & Photo Sourcing (NEVER rebuild real footage with code!) ---
    RepoRecommendation(
        repo="thatsokdude/unlimited-video-asset",
        url="https://github.com/thatsokdude/unlimited-video-asset",
        category="real_footage_sourcing",
        capabilities=("real_footage", "stock_broll", "public_domain_video", "real_photos", "cutaway_assembly"),
        why="Primary AI-agent toolkit for searching & downloading real-world B-roll, public-domain archives, free stock videos/photos, and yt-dlp clips instead of faking live footage in code.",
        install_hint="npx skills add thatsokdude/unlimited-video-asset -g -a antigravity -y",
        renderer_compat=("ffmpeg", "remotion", "hyperframes"),
    ),
    RepoRecommendation(
        repo="yt-dlp/yt-dlp",
        url="https://github.com/yt-dlp/yt-dlp",
        category="real_footage_sourcing",
        capabilities=("real_footage", "video_download", "section_clip_slicing", "archival_footage"),
        why="Downloads high-resolution real-world reference/licensed/CC clips from 1,000+ platforms with exact timestamp slicing (--download-sections) ready for Vault LUT grading.",
        install_hint="pip install -U yt-dlp",
        renderer_compat=("ffmpeg", "remotion", "hyperframes"),
    ),
    RepoRecommendation(
        repo="mikf/gallery-dl",
        url="https://github.com/mikf/gallery-dl",
        category="real_photo_sourcing",
        capabilities=("real_photos", "editorial_photography", "reference_stills", "image_download"),
        why="Fetches high-resolution real-world photography and editorial image sets for photo cutaways, Ken Burns stills, and visual collage compositions.",
        install_hint="pip install -U gallery-dl",
        renderer_compat=("ffmpeg", "remotion", "hyperframes"),
    ),
    # --- Programmatic Video Rendering (Remotion & HyperFrames) ---
    RepoRecommendation(
        repo="remotion-dev/remotion",
        url="https://github.com/remotion-dev/remotion",
        category="video_renderer",
        capabilities=("2d_motion_graphics", "3d_render", "kinetic_typography", "captions", "react_video", "css_blur"),
        why="Frame-accurate React/TypeScript video renderer supporting CSS/SVG, Gaussian blur, Three.js (@remotion/three), spring physics, and exact style_tokens.css import.",
        install_hint="npx create-video@latest",
        renderer_compat=("remotion",),
    ),
    RepoRecommendation(
        repo="heygen-com/hyperframes",
        url="https://github.com/heygen-com/hyperframes",
        category="video_renderer",
        capabilities=("2d_motion_graphics", "html_video", "kinetic_typography", "gsap_timeline", "p5_canvas"),
        why="Deterministic HTML/CSS/Canvas/SVG frame-by-frame video renderer ideal for GSAP choreography, CSS backdrop-filter Gaussian blur, and p5.brush hand-drawn scenes.",
        install_hint="npm install -g hyperframes",
        renderer_compat=("hyperframes",),
    ),
    # --- 3D Modeling, Smooth Camera Movement & Cinematic Shaders ---
    RepoRecommendation(
        repo="mrdoob/three.js",
        url="https://github.com/mrdoob/three.js",
        category="3d_animation",
        capabilities=("3d_models", "3d_lighting_rig", "pbr_materials", "webgl_shaders"),
        why="Core 3D WebGL/WebGPU engine to rebuild exact 3D lighting rigs, PBR materials, GLTF models, and physical camera lenses inside Remotion or HyperFrames.",
        install_hint="npm install three",
        renderer_compat=("remotion", "hyperframes"),
    ),
    RepoRecommendation(
        repo="pmndrs/react-three-fiber",
        url="https://github.com/pmndrs/react-three-fiber",
        category="3d_animation",
        capabilities=("3d_models", "3d_scenes", "react_3d", "remotion_three"),
        why="Declarative React renderer for Three.js; pairs directly with @remotion/three for deterministic frame-synced 3D animations.",
        install_hint="npm install @react-three/fiber @remotion/three",
        renderer_compat=("remotion",),
    ),
    RepoRecommendation(
        repo="yomotsu/camera-controls",
        url="https://github.com/yomotsu/camera-controls",
        category="3d_camera_motion",
        capabilities=("3d_smooth_camera", "dolly_orbit_truck", "camera_damping", "camera_transitions"),
        why="Silky-smooth damped 3D camera dolly, orbit, truck, crane, and focal-zoom transitions matching optical-flow camera trajectories.",
        install_hint="npm install camera-controls",
        renderer_compat=("remotion", "hyperframes"),
    ),
    RepoRecommendation(
        repo="pmndrs/drei",
        url="https://github.com/pmndrs/drei",
        category="3d_camera_motion",
        capabilities=("3d_smooth_camera", "camera_rig", "environment_lighting", "3d_text", "float_motion"),
        why="Ready-made Three.js helpers for CameraShake (handheld jitter FFT match!), Environment studio softboxes, ContactShadows, MeshTransmissionMaterial, and 3D typography.",
        install_hint="npm install @react-three/drei",
        renderer_compat=("remotion",),
    ),
    RepoRecommendation(
        repo="pmndrs/postprocessing",
        url="https://github.com/pmndrs/postprocessing",
        category="shaders_blur_bloom",
        capabilities=("gaussian_blur", "kawase_blur", "dof_bokeh", "bloom_halation", "chromatic_aberration", "vignette", "film_grain"),
        why="High-performance WebGL post-processing pipeline providing real Gaussian/Kawase blur, shallow Depth-of-Field Bokeh, Bloom/Halation, Chromatic Aberration, Vignette, and Film Grain.",
        install_hint="npm install postprocessing @react-three/postprocessing",
        renderer_compat=("remotion", "hyperframes"),
    ),
    RepoRecommendation(
        repo="theatre-js/theatre",
        url="https://github.com/theatre-js/theatre",
        category="3d_camera_motion",
        capabilities=("3d_smooth_camera", "bezier_keyframes", "speed_ramps", "timeline_choreography"),
        why="Keyframe animation & cubic-bezier timeline studio for choreographing complex 3D camera paths, speed ramps, and multi-object motion curves.",
        install_hint="npm install @theatre/core @theatre/studio",
        renderer_compat=("remotion", "hyperframes"),
    ),
    RepoRecommendation(
        repo="ManimCommunity/manim",
        url="https://github.com/ManimCommunity/manim",
        category="2d_3d_explainer",
        capabilities=("2d_vector_animation", "3d_explainer", "math_diagrams", "smooth_camera_zoom"),
        why="Precision programmatic 2D/3D explainer animation engine with smooth camera panning/zooming, crisp morphs, and LaTeX/diagram reveals.",
        install_hint="pip install manim",
        renderer_compat=("ffmpeg",),
    ),
    # --- 2D Motion Graphics, Kinetic Typography & Rich Styling ---
    RepoRecommendation(
        repo="greensock/GSAP",
        url="https://github.com/greensock/GSAP",
        category="2d_motion_graphics",
        capabilities=("2d_motion_graphics", "kinetic_typography", "smooth_easing", "motion_paths", "speed_ramps"),
        why="Gold-standard timeline animation library for ultra-smooth easing curves, staggered kinetic captions, motion-blur sweeps, and exact beat-synced choreography in HyperFrames/HTML.",
        install_hint="npm install gsap",
        renderer_compat=("hyperframes", "remotion"),
    ),
    RepoRecommendation(
        repo="motion-canvas/motion-canvas",
        url="https://github.com/motion-canvas/motion-canvas",
        category="2d_motion_graphics",
        capabilities=("2d_motion_graphics", "gaussian_blur", "code_explainer", "procedural_animation", "audio_beat_sync"),
        why="TypeScript procedural 2D animation studio with built-in Gaussian blur, glow filters, smooth spline cameras, and beat-synced timeline markers.",
        install_hint="npm init @motion-canvas@latest",
        renderer_compat=("ffmpeg",),
    ),
    RepoRecommendation(
        repo="motiondivision/motion",
        url="https://github.com/motiondivision/motion",
        category="2d_motion_graphics",
        capabilities=("2d_ui_animation", "spring_physics", "kinetic_typography", "micro_interactions"),
        why="Spring-physics & gesture-grade UI motion library ideal for crisp SaaS product promos, HUD cards, and bouncy word-pop captions inside Remotion.",
        install_hint="npm install motion",
        renderer_compat=("remotion", "hyperframes"),
    ),
    RepoRecommendation(
        repo="acamposuribe/p5.brush",
        url="https://github.com/acamposuribe/p5.brush",
        category="2d_illustrated_animation",
        capabilities=("hand_drawn", "watercolor", "pencil_write_on", "2d_artistic"),
        why="Authentic procedural watercolor, charcoal, and ink brush strokes for hand-drawn 2D animated explainers rendered via HyperFrames.",
        install_hint="npm install p5 p5.brush",
        renderer_compat=("hyperframes",),
    ),
    # --- Video Compositing, Optical Blur & Mastering ---
    RepoRecommendation(
        repo="FFmpeg/FFmpeg",
        url="https://github.com/FFmpeg/FFmpeg",
        category="video_post_editing",
        capabilities=("lut3d_grading", "gaussian_blur", "audio_mastering", "ass_captions", "transitions", "real_footage_edit"),
        why="Applies the Vault's exact 33x33x33 .cube 3D LUT, gblur Gaussian blur, film grain, vignette, speed ramps, xfade transitions, ASS captions, and EBU R128 loudness mastering.",
        install_hint="brew install ffmpeg  # or sudo apt-get install ffmpeg",
        renderer_compat=("ffmpeg", "remotion", "hyperframes"),
    ),
)


def search_github_repos(
    query: str,
    *,
    limit: int = 5,
    timeout_s: float = 10.0,
) -> list[dict[str, Any]]:
    """Dynamically search GitHub for top starred open-source repos matching a reverse-engineering capability.

    Prefers authenticated ``gh search repos`` when available (higher rate limit), falling back
    to GitHub's public REST search endpoint. Because GitHub search treats spaces as strict AND,
    if a multi-word natural-language query returns zero hits, this automatically normalizes dots
    (e.g. ``three.js`` -> ``threejs``) and broadens to the top 3 / 2 distinctive keywords.
    Never raises on offline/rate-limit; returns ``[]``.
    """
    q = query.strip()
    if not q:
        return []

    def _run_once(term: str) -> list[dict[str, Any]]:
        gh_bin = shutil.which("gh")
        if gh_bin:
            try:
                res = subprocess.run(
                    [
                        gh_bin,
                        "search",
                        "repos",
                        term,
                        "--sort",
                        "stars",
                        "--limit",
                        str(limit),
                        "--json",
                        "fullName,url,description,stargazersCount,language,updatedAt",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                if res.returncode == 0 and res.stdout.strip():
                    items = json.loads(res.stdout)
                    return [
                        {
                            "repo": it.get("fullName", ""),
                            "url": it.get("url", ""),
                            "description": (it.get("description") or "")[:180],
                            "stars": int(it.get("stargazersCount") or 0),
                            "language": it.get("language") or "",
                            "source": "github_live_search",
                        }
                        for it in items
                        if isinstance(it, dict) and it.get("fullName")
                    ]
            except Exception:
                pass

        # Public REST fallback (works without gh CLI)
        try:
            url = (
                "https://api.github.com/search/repositories?q="
                + urllib.parse.quote(term)
                + f"&sort=stars&order=desc&per_page={limit}"
            )
            req = urllib.request.Request(
                url,
                headers={"Accept": "application/vnd.github+json", "User-Agent": "gemini-video-dna/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return [
                {
                    "repo": it.get("full_name", ""),
                    "url": it.get("html_url", ""),
                    "description": (it.get("description") or "")[:180],
                    "stars": int(it.get("stargazers_count") or 0),
                    "language": it.get("language") or "",
                    "source": "github_live_search",
                }
                for it in (data.get("items") or [])[:limit]
                if isinstance(it, dict) and it.get("full_name")
            ]
        except Exception:
            return []

    # 1. Exact query
    hits = _run_once(q)
    if hits:
        return hits

    # 2. Progressive relaxation for multi-word natural-language queries
    stop = {"the", "for", "and", "with", "that", "help", "make", "best", "good", "rich", "looking", "smooth", "movement", "repo", "repos", "library", "tool"}
    norm = q.lower().replace("three.js", "threejs").replace("p5.brush", "p5 brush").replace("p5.js", "p5js")
    tokens = [t.strip(".,;:/()[]{}") for t in norm.split() if t.strip(".,;:/()[]{}")]
    core = [t for t in tokens if t not in stop and len(t) > 1]
    fallbacks: list[str] = []
    if len(core) >= 3:
        fallbacks.append(" ".join(core[:3]))
    if len(core) >= 2:
        fallbacks.append(" ".join(core[:2]))
    for fb in fallbacks:
        if fb and fb != q.lower():
            hits = _run_once(fb)
            if hits:
                return hits
    return []


def _infer_detected_needs(
    *,
    color_dna: dict[str, Any],
    lighting_dna: dict[str, Any],
    motion_summary: dict[str, Any],
    director_dna: dict[str, Any],
    typography: dict[str, Any],
) -> tuple[set[str], list[str]]:
    """Inspect Style Vault DNA to determine exact visual/production capabilities & GitHub search queries."""
    needs: set[str] = {"lut3d_grading", "real_footage_edit"}
    live_queries: list[str] = []

    prod = (director_dna.get("production_verdict") or {}).get("primary_medium") or motion_summary.get("deterministic_production_prior", "")
    prod_l = str(prod).lower()
    flat_ratio = float(motion_summary.get("median_flat_vector_ratio") or 0.0)
    dom_move = str(motion_summary.get("dominant_camera_move") or "").lower()
    rig_feel = str(motion_summary.get("dominant_rig_feel") or "").lower()
    optics = color_dna.get("optics_texture") or {}
    blur_ratio = float((lighting_dna.get("optics_depth") or {}).get("bg_blur_ratio") or 1.0)
    bloom = float(optics.get("bloom_glow_index") or 0.0)

    # 1. Real-life footage / photography detection -> ALWAYS source real media, NEVER fake in code
    is_real_or_hybrid = any(k in prod_l for k in ("live", "hybrid", "mixed", "documentary", "real", "film")) or flat_ratio < 0.48
    if is_real_or_hybrid:
        needs.update({"real_footage", "stock_broll", "real_photos", "video_download"})
        live_queries.append("yt-dlp video downloader")

    # 2. 2D motion graphics / code-rendered / UI animations -> Remotion + HyperFrames + GSAP / Motion Canvas
    is_2d_or_mg = any(k in prod_l for k in ("code", "motion_graphics", "2d", "screen", "mixed", "hybrid")) or flat_ratio >= 0.45
    if is_2d_or_mg:
        needs.update({"2d_motion_graphics", "react_video", "html_video", "smooth_easing", "2d_ui_animation"})
        live_queries.append("remotion animation")

    # 3. 3D animation / smooth camera / parallax / volumetric look -> Three.js + camera-controls + postprocessing
    is_3d = any(k in prod_l for k in ("3d", "cg", "blender")) or float(motion_summary.get("median_parallax_score") or 0.0) > 0.35
    if is_3d or dom_move in ("dolly_or_zoom_in", "dolly_or_zoom_out", "pan_right", "pan_left", "orbit"):
        needs.update({"3d_models", "3d_smooth_camera", "bezier_keyframes", "camera_rig"})
        live_queries.append("threejs camera")

    # 4. Gaussian blur / shallow DOF bokeh / bloom / halation / glow -> WebGL postprocessing + FFmpeg gblur
    if blur_ratio < 0.65 or bloom > 0.25 or float(optics.get("grain_sigma") or 0.0) >= 2.0:
        needs.update({"gaussian_blur", "dof_bokeh", "bloom_halation"})
        live_queries.append("webgl gaussian blur")

    # 5. Captions / Kinetic Typography -> Remotion / GSAP / ASS
    if typography.get("captions_present") or any(k in prod_l for k in ("code", "mixed", "talking")):
        needs.update({"kinetic_typography", "captions", "ass_captions"})

    # 6. Speed ramps or energetic handheld shake -> Theatre.js / drei CameraShake / GSAP
    if int(motion_summary.get("speed_ramp_shot_count") or 0) > 0 or "handheld" in rig_feel:
        needs.update({"speed_ramps", "camera_rig"})

    # 7. Hand-drawn / watercolor / ink / sketch cues -> p5.brush; math / diagrams -> Manim
    evidence_txt = " ".join(
        [
            prod_l,
            str(director_dna.get("style_summary") or "").lower(),
            " ".join(str(x).lower() for x in ((director_dna.get("production_verdict") or {}).get("evidence") or [])),
        ]
    )
    if any(k in evidence_txt for k in ("hand-drawn", "hand_drawn", "watercolor", "watercolour", "sketch", "ink", "brush", "pencil")):
        needs.update({"hand_drawn", "watercolor", "ink_strokes"})
        live_queries.append("p5 watercolor brush")
    if any(k in evidence_txt for k in ("math", "equation", "formula", "diagram", "graph", "chart", "explainer")):
        needs.update({"math_animation", "vector_diagrams", "3d_charts"})
        live_queries.append("manim animation")

    return needs, live_queries[:5]


def recommend_toolchain_repos(
    *,
    color_dna: dict[str, Any],
    lighting_dna: dict[str, Any],
    motion_summary: dict[str, Any],
    director_dna: dict[str, Any],
    typography: dict[str, Any],
    search_github: bool = False,
    custom_query: str | None = None,
) -> dict[str, Any]:
    """Select the optimal open-source GitHub repo stack for rebuilding this video's style & shots."""
    needs, auto_queries = _infer_detected_needs(
        color_dna=color_dna,
        lighting_dna=lighting_dna,
        motion_summary=motion_summary,
        director_dna=director_dna,
        typography=typography,
    )

    selected: list[dict[str, Any]] = []
    for rec in CURATED_REPOS:
        overlap = sorted(needs.intersection(rec.capabilities))
        if overlap:
            item = rec.to_dict()
            item["matched_capabilities"] = overlap
            selected.append(item)

    # Always decide preferred programmatic renderer (Remotion vs HyperFrames)
    has_3d = "3d_models" in needs
    has_2d = "2d_motion_graphics" in needs
    preferred_renderer = "remotion" if has_3d else ("hyperframes" if has_2d else "ffmpeg_plus_remotion_overlays")

    # Live GitHub discovery (when explicitly requested via --search-github or custom_query)
    live_discovered: dict[str, list[dict[str, Any]]] = {}
    queries_to_run = [custom_query] if custom_query else (auto_queries if search_github else [])
    for q in queries_to_run:
        if q:
            live_discovered[q] = search_github_repos(q, limit=5)

    # Explicit routing policy written into every Style Vault for the AI agent
    routing_rules = {
        "real_life_footage_and_photos": {
            "rule": "NEVER rebuild real-life photos or live-action footage with HTML/Canvas/SVG code. Search & download matching real videos/photos using unlimited-video-asset, yt-dlp, or gallery-dl, then edit & grade them through prompts/ffmpeg_grade_chain.sh (dna/grade.cube + grain + vignette + audio LUFS) so they look identical in style to the reference video.",
            "primary_repos": [
                "thatsokdude/unlimited-video-asset",
                "yt-dlp/yt-dlp",
                "mikf/gallery-dl",
                "FFmpeg/FFmpeg",
            ],
        },
        "2d_motion_graphics_and_typography": {
            "rule": "Use Remotion or HyperFrames with GSAP, Motion Canvas, or Motion for 2D kinetic typography, UI demos, Gaussian blur cards, and smooth cubic-bezier easing, importing dna/style_tokens.css directly.",
            "primary_repos": [
                "remotion-dev/remotion",
                "heygen-com/hyperframes",
                "greensock/GSAP",
                "motion-canvas/motion-canvas",
            ],
        },
        "3d_models_camera_and_shaders": {
            "rule": "Use Three.js + react-three-fiber + camera-controls/drei/Theatre.js inside Remotion or HyperFrames for 3D models & silky camera motion, plus pmndrs/postprocessing for Gaussian/Kawase blur, DOF Bokeh, Bloom, and Halation.",
            "primary_repos": [
                "mrdoob/three.js",
                "pmndrs/react-three-fiber",
                "yomotsu/camera-controls",
                "pmndrs/drei",
                "pmndrs/postprocessing",
                "theatre-js/theatre",
            ],
        },
    }

    return {
        "preferred_renderer": preferred_renderer,
        "detected_capabilities": sorted(needs),
        "routing_policy": routing_rules,
        "recommended_repos": selected,
        "auto_github_search_queries": auto_queries,
        "live_github_discoveries": live_discovered,
    }
