"""Standalone dark-mode interactive HTML Director Dossier generator."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


def render_html_report(
    *,
    style_slug: str,
    meta: dict[str, Any],
    color_dna: dict[str, Any],
    lighting_dna: dict[str, Any],
    motion_summary: dict[str, Any],
    rhythm_metrics: dict[str, Any],
    audio_dna: dict[str, Any],
    director_dna: dict[str, Any],
    shots: list[dict[str, Any]],
    ffmpeg_filter: str,
    gemini4_info: dict[str, Any],
    out_path: Path,
    personalization: dict[str, Any] | None = None,
) -> Path:
    """Render a self-contained visual Style Vault Dossier (report.html)."""
    pers = personalization or {"personalized": False, "mode": "exact_reference_fidelity", "applied_changes": []}
    codename = (
        director_dna.get("style_codename")
        or director_dna.get("style_name")
        or style_slug.replace("-", " ").title()
    )
    one_line = (
        director_dna.get("one_line_dna")
        or director_dna.get("style_summary")
        or f"{color_dna.get('grade_archetype', '')} | {lighting_dna.get('lighting_style', '')} | {rhythm_metrics.get('pacing_profile', '')}"
    )

    # Palette swatches HTML
    swatches_html = []
    for sw in color_dna.get("dominant_palette") or []:
        hx = _esc(sw.get("hex", "#334155"))
        pct = sw.get("coverage_pct", 0.0)
        custom_tag = " ★" if sw.get("custom_brand_accent") else ""
        swatches_html.append(
            f'<div class="swatch"><div class="swatch-box" style="background:{hx}"></div>'
            f'<div class="swatch-hex">{hx}{custom_tag}</div><div class="swatch-pct">{pct:.1f}%</div></div>'
        )

    # Personalization banner HTML
    if pers.get("personalized"):
        changes_li = "".join(f"<li>{_esc(ch)}</li>" for ch in (pers.get("applied_changes") or []))
        pers_banner = (
            f'<div class="pers-box"><strong>Personal Signature Layer Active</strong> '
            f'(Base reverse-engineered DNA preserved in <code>dna/base_dna_snapshot.json</code>)'
            f'<ul>{changes_li}</ul></div>'
        )
    else:
        pers_banner = (
            '<div class="pers-box exact"><strong>Exact Reference Fidelity Mode</strong> — '
            '100% unmodified reverse-engineered style, color LUT, lighting, pacing, and details.</div>'
        )

    # Shots grid HTML
    shots_html = []
    for s in shots:
        idx = s.get("index", 0)
        hero_rel = f"refs/keyframes/shot_{idx:03d}_hero.jpg"
        g4 = s.get("gemini4") or {}
        mot = s.get("motion") or {}
        desc = g4.get("visual_description") or f"Camera: {mot.get('primary_camera_move', 'static')} ({mot.get('camera_rig_feel', 'locked')})"
        tpl = (g4.get("prompts") or {}).get("style_template_prompt") or ""
        tpl_block = f'<details><summary>Reusable Style-Template Prompt</summary><pre>{_esc(tpl)}</pre></details>' if tpl else ""
        shots_html.append(
            f"""<article class="shot-card">
              <img src="{_esc(hero_rel)}" alt="Shot {idx}" loading="lazy"/>
              <div class="shot-body">
                <div class="shot-meta">
                  <span class="badge">#{idx:02d}</span>
                  <span>{s.get('start_s', 0):.2f}s &ndash; {s.get('end_s', 0):.2f}s ({s.get('duration_s', 0):.2f}s)</span>
                  <span class="pill">{_esc(s.get('transition_in', 'cut'))}</span>
                  <span class="pill">{_esc(mot.get('primary_camera_move', 'static'))}</span>
                </div>
                <p>{_esc(desc)}</p>
                <div class="mini-stats">
                  <span>Rig: {_esc(mot.get('camera_rig_feel', 'n/a'))}</span>
                  <span>Jitter: {mot.get('handheld_jitter_hz', 0)} Hz</span>
                  <span>Parallax: {mot.get('parallax_score', 0)}</span>
                </div>
                {tpl_block}
              </div>
            </article>"""
        )

    # Pillars / Do-Never rules
    pillars_html = []
    for p in director_dna.get("signature_pillars") or []:
        pillars_html.append(
            f'<div class="pillar"><strong>{_esc(p.get("pillar"))}</strong>'
            f'<div class="spec">{_esc(p.get("measured_spec"))}</div>'
            f'<p>{_esc(p.get("creative_rule"))}</p></div>'
        )

    key_l = lighting_dna.get("key_light") or {}
    fill_l = lighting_dna.get("fill_light") or {}
    loud = audio_dna.get("loudness") or {}
    bsync = audio_dna.get("beat_sync") or {}

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>{_esc(codename)} — Gemini 4 Video DNA Style Vault</title>
<style>
  :root {{
    --bg: #070b12; --panel: #0f1624; --panel-2: #151e30; --border: #22304a;
    --text: #e6eef9; --muted: #94a3b8; --accent: #38bdf8; --accent-2: #a78bfa; --ok: #34d399;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.55; }}
  .wrap {{ max-width: 1220px; margin: 0 auto; padding: 32px 20px 64px; }}
  header {{ background: linear-gradient(135deg, #0f172a 0%, #17153b 100%); border: 1px solid var(--border); border-radius: 18px; padding: 28px; margin-bottom: 24px; }}
  .eyebrow {{ font-size: 12px; letter-spacing: .12em; text-transform: uppercase; color: var(--accent); font-weight: 700; }}
  h1 {{ margin: 8px 0 10px; font-size: 32px; letter-spacing: -.02em; }}
  .sub {{ color: #cbd5e1; max-width: 880px; margin: 0 0 18px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; }}
  .kpi {{ background: rgba(15,22,36,.85); border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px; }}
  .kpi .lbl {{ font-size: 11px; text-transform: uppercase; color: var(--muted); }}
  .kpi .val {{ font-size: 18px; font-weight: 700; margin-top: 2px; color: var(--text); }}
  section {{ background: var(--panel); border: 1px solid var(--border); border-radius: 16px; padding: 22px; margin-bottom: 20px; }}
  h2 {{ margin: 0 0 14px; font-size: 18px; color: var(--accent); }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 18px; }}
  .swatches {{ display: flex; flex-wrap: wrap; gap: 10px; margin: 12px 0; }}
  .swatch {{ width: 92px; text-align: center; }}
  .swatch-box {{ height: 54px; border-radius: 10px; border: 1px solid rgba(255,255,255,.15); }}
  .swatch-hex {{ font-family: ui-monospace, monospace; font-size: 12px; margin-top: 4px; }}
  .swatch-pct {{ font-size: 11px; color: var(--muted); }}
  img.full {{ width: 100%; border-radius: 12px; border: 1px solid var(--border); display: block; }}
  pre {{ background: #090d16; border: 1px solid var(--border); border-radius: 10px; padding: 12px; overflow-x: auto; font-size: 12px; color: #bae6fd; }}
  .shots-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 16px; }}
  .shot-card {{ background: var(--panel-2); border: 1px solid var(--border); border-radius: 14px; overflow: hidden; }}
  .shot-card img {{ width: 100%; aspect-ratio: 16/9; object-fit: cover; display: block; background: #000; }}
  .shot-body {{ padding: 14px; }}
  .shot-meta {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px; font-size: 12px; color: var(--muted); margin-bottom: 8px; }}
  .badge {{ background: var(--accent); color: #051320; font-weight: 800; padding: 2px 7px; border-radius: 6px; }}
  .pill {{ background: #1e293b; color: #cbd5e1; padding: 2px 7px; border-radius: 999px; font-size: 11px; }}
  .mini-stats {{ display: flex; flex-wrap: wrap; gap: 10px; font-size: 11px; color: var(--muted); font-family: ui-monospace, monospace; }}
  .pillars {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px; }}
  .pillar {{ background: var(--panel-2); border: 1px solid var(--border); border-radius: 12px; padding: 14px; }}
  .pillar .spec {{ font-family: ui-monospace, monospace; font-size: 12px; color: var(--ok); margin: 4px 0; }}
  details summary {{ cursor: pointer; color: var(--accent-2); font-size: 12px; margin-top: 8px; }}
  .cmd-box {{ background: #0a1220; border: 1px dashed var(--accent); border-radius: 12px; padding: 14px; font-family: ui-monospace, monospace; font-size: 13px; color: #e0f2fe; display: flex; justify-content: space-between; align-items: center; gap: 12px; }}
  .copy-btn {{ background: var(--accent); color: #051320; border: none; border-radius: 8px; padding: 6px 12px; font-weight: 700; font-size: 12px; cursor: pointer; white-space: nowrap; }}
  .copy-btn:hover {{ filter: brightness(1.1); }}
  .nle-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin-top: 12px; }}
  .nle-card {{ background: var(--panel-2); border: 1px solid var(--border); border-radius: 12px; padding: 14px; text-decoration: none; color: var(--text); transition: border-color .15s; display: block; }}
  .nle-card:hover {{ border-color: var(--accent); }}
  .nle-card .nle-tag {{ font-size: 10px; text-transform: uppercase; letter-spacing: .1em; color: var(--accent); font-weight: 700; }}
  .nle-card .nle-title {{ font-size: 14px; font-weight: 700; margin: 4px 0; }}
  .nle-card .nle-sub {{ font-size: 12px; color: var(--muted); }}
  .pers-box {{ background: rgba(167,139,250,.1); border: 1px solid var(--accent-2); border-radius: 12px; padding: 14px; margin: 14px 0; font-size: 13px; }}
  .pers-box.exact {{ background: rgba(52,211,153,.08); border-color: var(--ok); }}
  .pers-box ul {{ margin: 8px 0 0 18px; padding: 0; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="eyebrow">Video DNA Studio v2.0 &bull; Universal Multimodal Style Vault ({_esc(style_slug)})</div>
    <h1>{_esc(codename)}</h1>
    <p class="sub">{_esc(one_line)}</p>
    {pers_banner}
    <div class="kpis">
      <div class="kpi"><div class="lbl">Source</div><div class="val">{_esc(meta.get('width'))}x{_esc(meta.get('height'))} &middot; {_esc(meta.get('fps'))} fps</div></div>
      <div class="kpi"><div class="lbl">Duration / Shots</div><div class="val">{meta.get('duration_s', 0):.1f}s &middot; {rhythm_metrics.get('shot_count', 0)} shots</div></div>
      <div class="kpi"><div class="lbl">Color Grade</div><div class="val">~{color_dna.get('estimated_kelvin', 5600)}K &middot; {_esc(color_dna.get('grade_archetype', ''))}</div></div>
      <div class="kpi"><div class="lbl">Lighting Rig</div><div class="val">{_esc(fill_l.get('contrast_ratio', 'n/a'))} &middot; {_esc(key_l.get('side', 'frontal'))}</div></div>
      <div class="kpi"><div class="lbl">Editing Pace</div><div class="val">{rhythm_metrics.get('median_shot_length_s', 0):.2f}s med &middot; {rhythm_metrics.get('cuts_per_minute', 0):.0f} CPM</div></div>
      <div class="kpi"><div class="lbl">Audio / Beat Sync</div><div class="val">{loud.get('integrated_lufs', -14):.1f} LUFS &middot; {bsync.get('beat_sync_ratio', 0)*100:.0f}% sync</div></div>
      <div class="kpi"><div class="lbl">Multimodal Engine</div><div class="val">{_esc(gemini4_info.get('provider', 'offline'))} &middot; {_esc(gemini4_info.get('mode', 'offline'))}</div></div>
    </div>
  </header>

  <section>
    <h2>1. Pro Creator NLE &amp; AI Agent Export Pack</h2>
    <div class="nle-grid">
      <a class="nle-card" href="dna/grade.cube"><div class="nle-tag">3D Color LUT</div><div class="nle-title">dna/grade.cube</div><div class="nle-sub">33&times;33&times;33 3-Zone Split-Tone LUT for DaVinci Resolve, Premiere, FCP &amp; CapCut</div></a>
      <a class="nle-card" href="nle/timeline.edl"><div class="nle-tag">CMX 3600 EDL</div><div class="nle-title">nle/timeline.edl</div><div class="nle-sub">Frame-accurate shot cut template for Premiere Pro, Resolve &amp; Avid</div></a>
      <a class="nle-card" href="nle/timeline.fcpxml"><div class="nle-tag">FCPXML v1.10</div><div class="nle-title">nle/timeline.fcpxml</div><div class="nle-sub">Final Cut Pro &amp; DaVinci Resolve sequence with shot &amp; beat markers</div></a>
      <a class="nle-card" href="nle/remotion_style.ts"><div class="nle-tag">Remotion / HyperFrames</div><div class="nle-title">nle/remotion_style.ts</div><div class="nle-sub">Drop-in TypeScript colors, springs, bezier curves, pacing &amp; captions</div></a>
      <a class="nle-card" href="nle/davinci_resolve_recipe.json"><div class="nle-tag">Colorist Sheet</div><div class="nle-title">davinci_resolve_recipe.json</div><div class="nle-sub">Lift/Gamma/Gain wheels, Kelvin, grain, vignette &amp; LUFS mastering specs</div></a>
      <a class="nle-card" href="SKILL.md"><div class="nle-tag">Universal AI Skill</div><div class="nle-title">SKILL.md</div><div class="nle-sub">Ready for Antigravity, OpenAI Codex, Claude Code, OpenCode &amp; Cursor</div></a>
    </div>
  </section>

  <section>
    <h2>2. Create Brand-New Videos &amp; Package for Sale</h2>
    <div class="cmd-box">
      <span id="cmd-direct">video-dna direct . --topic "Your brand-new video topic here" --duration 45 --aspect {_esc(meta.get('aspect_ratio', '9:16'))}</span>
      <button class="copy-btn" onclick="copyText('cmd-direct', this)">Copy</button>
    </div>
    <div class="cmd-box" style="margin-top:10px;border-color:var(--accent-2);">
      <span id="cmd-pack">video-dna proof-check . --simulate-proof --install-skill-on-pass --agent all &amp;&amp; video-dna export-pack .</span>
      <button class="copy-btn" style="background:var(--accent-2);" onclick="copyText('cmd-pack', this)">Copy</button>
    </div>
    {f'<div class="pillars" style="margin-top:14px;">{"".join(pillars_html)}</div>' if pillars_html else ''}
  </section>

  <section>
    <h2>3. Color Science, 3D LUT &amp; Optical Texture</h2>
    <div class="swatches">{''.join(swatches_html)}</div>
    <img class="full" src="refs/color_palette.png" alt="Color Palette and Tone Curve"/>
    <h3 style="font-size:14px;margin:14px 0 6px;color:var(--muted);">One-Click FFmpeg Grade &amp; Output Blanking Chain (<code>prompts/ffmpeg_grade_chain.sh</code>)</h3>
    <pre id="cmd-ffmpeg">ffmpeg -i input.mp4 -vf "{_esc(ffmpeg_filter)}" -c:a copy graded_output.mp4</pre>
  </section>

  <section>
    <h2>4. 3D Virtual Lighting Rig &amp; Audio Rhythm</h2>
    <div class="grid-2">
      <div><img class="full" src="refs/lighting_rig.svg" alt="Lighting Rig Blueprint"/></div>
      <div><img class="full" src="refs/audio_profile.png" alt="Audio Waveform and Beat Grid"/></div>
    </div>
  </section>

  <section>
    <h2>5. Master Storyboard</h2>
    <img class="full" src="refs/master_storyboard.jpg" alt="Master Storyboard"/>
  </section>

  <section>
    <h2>6. Shot-by-Shot Cinematography &amp; Style Templates ({len(shots)} shots)</h2>
    <div class="shots-grid">{''.join(shots_html)}</div>
  </section>
</div>
<script>
function copyText(id, btn) {{
  const el = document.getElementById(id);
  if (!el || !navigator.clipboard) return;
  navigator.clipboard.writeText(el.textContent.trim()).then(() => {{
    const prev = btn.textContent;
    btn.textContent = 'Copied!';
    setTimeout(() => btn.textContent = prev, 1400);
  }});
}}
</script>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")
    return out_path
