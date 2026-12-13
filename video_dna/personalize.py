"""Style Personalization & Characteristic Signature Override Engine.

Allows users (or AI agents on their behalf) to take the exact reverse-engineered
base Style DNA and optionally layer personal characteristic tweaks — color warmth,
saturation/contrast, brand accent palette, caption styling, pacing, lighting notes,
signature visual motifs/wardrobe/props, and custom Do/Never rules — BEFORE building
the Style Vault folder, 3D .cube LUT, and Antigravity SKILL.md.

When no overrides are supplied (the user answers "no"), every pixel, LUT, lighting,
motion, rhythm, typography, and audio value stays 100% exact to the reference video.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_HEX_RE = re.compile(r"^#?[0-9a-fA-F]{6}$")


def _norm_hex(val: str | None) -> str | None:
    if not val:
        return None
    s = val.strip()
    if not _HEX_RE.match(s):
        raise ValueError(f"Invalid hex color {val!r}. Expected 6-digit hex like '#FF5500'.")
    return ("#" + s.lstrip("#")).upper()


def _hex_to_rgb(hex_color: str) -> list[int]:
    h = hex_color.lstrip("#")
    return [int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)]


@dataclass
class StyleOverrides:
    """Optional personalization overrides applied on top of exact base Style DNA."""

    # Identity & Personal Brand
    custom_codename: str | None = None
    brand_name: str | None = None
    creator_persona: str | None = None

    # Color & Optics Adjustments
    kelvin_shift: int = 0  # e.g. +500 warmer, -500 cooler
    target_kelvin: int | None = None  # explicit Kelvin target (2800..9500)
    saturation_scale: float = 1.0  # e.g. 1.15 punchier, 0.80 muted
    contrast_scale: float = 1.0  # e.g. 1.10 punchier, 0.90 softer
    grade_archetype: str | None = None
    accent_color_hex: str | None = None
    brand_palette_hex: list[str] = field(default_factory=list)
    grain_scale: float = 1.0
    vignette_scale: float = 1.0

    # Lighting, Camera & Pacing Tweaks
    lighting_notes: str | None = None
    camera_rig_feel: str | None = None
    pacing_scale: float = 1.0  # < 1.0 = faster cuts, > 1.0 = slower cuts

    # Typography / Caption Tweaks
    caption_font_archetype: str | None = None
    caption_primary_hex: str | None = None
    caption_highlight_hex: str | None = None
    caption_case_style: str | None = None
    caption_position_zone: str | None = None
    caption_animation_feel: str | None = None

    # Personal Characteristic Trademarks & Creative Rules
    characteristic_traits: list[str] = field(default_factory=list)
    extra_do_rules: list[str] = field(default_factory=list)
    extra_never_rules: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.accent_color_hex = _norm_hex(self.accent_color_hex)
        self.caption_primary_hex = _norm_hex(self.caption_primary_hex)
        self.caption_highlight_hex = _norm_hex(self.caption_highlight_hex)
        self.brand_palette_hex = [c for c in (_norm_hex(x) for x in self.brand_palette_hex) if c]
        self.characteristic_traits = [t.strip() for t in self.characteristic_traits if t and t.strip()]
        self.extra_do_rules = [r.strip() for r in self.extra_do_rules if r and r.strip()]
        self.extra_never_rules = [r.strip() for r in self.extra_never_rules if r and r.strip()]

        if not (0.05 <= self.saturation_scale <= 3.0):
            raise ValueError(f"saturation_scale must be in [0.05, 3.0], got {self.saturation_scale}")
        if not (0.5 <= self.contrast_scale <= 2.0):
            raise ValueError(f"contrast_scale must be in [0.5, 2.0], got {self.contrast_scale}")
        if not (0.4 <= self.pacing_scale <= 2.5):
            raise ValueError(f"pacing_scale must be in [0.4, 2.5], got {self.pacing_scale}")
        if not (0.0 <= self.grain_scale <= 3.0):
            raise ValueError(f"grain_scale must be in [0.0, 3.0], got {self.grain_scale}")
        if not (0.0 <= self.vignette_scale <= 3.0):
            raise ValueError(f"vignette_scale must be in [0.0, 3.0], got {self.vignette_scale}")
        if self.target_kelvin is not None and not (2500 <= self.target_kelvin <= 10000):
            raise ValueError(f"target_kelvin must be in [2500, 10000], got {self.target_kelvin}")

    def is_empty(self) -> bool:
        """True when zero customizations are specified -> exact base reverse-engineered style."""
        return (
            not self.custom_codename
            and not self.brand_name
            and not self.creator_persona
            and self.kelvin_shift == 0
            and self.target_kelvin is None
            and abs(self.saturation_scale - 1.0) < 1e-6
            and abs(self.contrast_scale - 1.0) < 1e-6
            and not self.grade_archetype
            and not self.accent_color_hex
            and not self.brand_palette_hex
            and abs(self.grain_scale - 1.0) < 1e-6
            and abs(self.vignette_scale - 1.0) < 1e-6
            and not self.lighting_notes
            and not self.camera_rig_feel
            and abs(self.pacing_scale - 1.0) < 1e-6
            and not self.caption_font_archetype
            and not self.caption_primary_hex
            and not self.caption_highlight_hex
            and not self.caption_case_style
            and not self.caption_position_zone
            and not self.caption_animation_feel
            and not self.characteristic_traits
            and not self.extra_do_rules
            and not self.extra_never_rules
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "StyleOverrides":
        if not data:
            return cls()
        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in valid_fields and v is not None}
        return cls(**filtered)

    @classmethod
    def from_file(cls, path: str | Path) -> "StyleOverrides":
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Overrides file not found: {p}")
        text = p.read_text(encoding="utf-8")
        raw = json.loads(text) if p.suffix.lower() == ".json" else yaml.safe_load(text)
        if raw is None:
            return cls()
        if not isinstance(raw, dict):
            raise ValueError(f"Overrides file must contain a JSON/YAML mapping, got {type(raw).__name__}")
        return cls.from_dict(raw)


def apply_personalization(
    *,
    color_dna: dict[str, Any],
    lighting_dna: dict[str, Any],
    motion_summary: dict[str, Any],
    rhythm_metrics: dict[str, Any],
    director_dna: dict[str, Any],
    overrides: StyleOverrides | None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Apply optional StyleOverrides on top of exact base DNA.

    Returns ``(color, lighting, motion, rhythm, director, personalization_record)``.
    When ``overrides`` is None or empty, returns exact deep-copied base DNA with
    ``personalization_record["personalized"] == False``.
    """
    c = copy.deepcopy(color_dna)
    l = copy.deepcopy(lighting_dna)
    m = copy.deepcopy(motion_summary)
    r = copy.deepcopy(rhythm_metrics)
    d = copy.deepcopy(director_dna)

    if overrides is None or overrides.is_empty():
        record = {
            "personalized": False,
            "mode": "exact_reference_fidelity",
            "applied_changes": [],
            "overrides": {},
        }
        return c, l, m, r, d, record

    changes: list[str] = []

    # --- 1. Color & 3D LUT wheel adjustments ---
    base_kelvin = int(c.get("estimated_kelvin", 5600))
    new_kelvin = base_kelvin
    if overrides.target_kelvin is not None:
        new_kelvin = overrides.target_kelvin
    elif overrides.kelvin_shift != 0:
        new_kelvin = int(np.clip(base_kelvin + overrides.kelvin_shift, 2800, 9500))

    if new_kelvin != base_kelvin:
        # Warm shift (+K means warmer in creator intent OR lower Kelvin -> map delta cleanly:
        # positive kelvin_shift = warmer golden shift; explicit target_kelvin < base = warmer)
        if overrides.target_kelvin is not None:
            warm_delta = (base_kelvin - new_kelvin) / 2500.0
        else:
            warm_delta = overrides.kelvin_shift / 2500.0
        warm_delta = float(np.clip(warm_delta, -0.14, 0.14))
        c["estimated_kelvin"] = new_kelvin
        wheels = c.setdefault("three_way_wheels_rgb", {"lift_shadows": [0, 0, 0], "gamma_midtones": [0, 0, 0], "gain_highlights": [0, 0, 0]})
        for wk, weight in (("lift_shadows", 0.4), ("gamma_midtones", 1.0), ("gain_highlights", 0.8)):
            vec = list(wheels.get(wk) or [0.0, 0.0, 0.0])
            vec[0] = round(float(np.clip(vec[0] + warm_delta * weight, -0.18, 0.18)), 4)
            vec[2] = round(float(np.clip(vec[2] - warm_delta * weight, -0.18, 0.18)), 4)
            wheels[wk] = vec
        changes.append(f"Color temperature personalized: {base_kelvin}K -> {new_kelvin}K (baked into 3D .cube LUT)")

    if abs(overrides.saturation_scale - 1.0) >= 1e-4:
        old_sat = float(c.get("saturation_mean", 0.30))
        new_sat = round(float(np.clip(old_sat * overrides.saturation_scale, 0.02, 0.95)), 3)
        c["saturation_mean"] = new_sat
        changes.append(f"Saturation scaled x{overrides.saturation_scale:.2f}: {old_sat:.3f} -> {new_sat:.3f}")

    if abs(overrides.contrast_scale - 1.0) >= 1e-4:
        old_con = float(c.get("contrast_std", 0.22))
        new_con = round(float(np.clip(old_con * overrides.contrast_scale, 0.06, 0.45)), 3)
        c["contrast_std"] = new_con
        changes.append(f"Contrast scaled x{overrides.contrast_scale:.2f}: {old_con:.3f} -> {new_con:.3f}")

    if overrides.grade_archetype:
        old_arch = c.get("grade_archetype")
        c["grade_archetype"] = overrides.grade_archetype
        changes.append(f"Grade archetype set: {old_arch} -> {overrides.grade_archetype}")

    optics = c.setdefault("optics_texture", {})
    if abs(overrides.grain_scale - 1.0) >= 1e-4:
        old_g = float(optics.get("grain_sigma", 0.0))
        optics["grain_sigma"] = round(float(np.clip(old_g * overrides.grain_scale, 0.0, 15.0)), 3)
        changes.append(f"Film grain scaled x{overrides.grain_scale:.2f}: {old_g:.2f} -> {optics['grain_sigma']:.2f}")

    if abs(overrides.vignette_scale - 1.0) >= 1e-4:
        old_v = float(optics.get("vignette_strength", 0.0))
        optics["vignette_strength"] = round(float(np.clip(old_v * overrides.vignette_scale, 0.0, 0.85)), 3)
        changes.append(f"Vignette scaled x{overrides.vignette_scale:.2f}: {old_v:.2f} -> {optics['vignette_strength']:.2f}")

    # Inject brand / accent colors into dominant palette
    extra_hexes: list[str] = []
    if overrides.accent_color_hex:
        extra_hexes.append(overrides.accent_color_hex)
    for hx in overrides.brand_palette_hex:
        if hx not in extra_hexes:
            extra_hexes.append(hx)
    if extra_hexes:
        pal = list(c.get("dominant_palette") or [])
        injected = [
            {"hex": hx, "rgb": _hex_to_rgb(hx), "lab": [50.0, 0.0, 0.0], "coverage_pct": 12.0, "custom_brand_accent": True}
            for hx in extra_hexes
        ]
        # Place brand accents right after primary background tone so CSS tokens & palette card feature them
        if len(pal) >= 2:
            c["dominant_palette"] = [pal[0], pal[1], *injected, *pal[2:]][:8]
        else:
            c["dominant_palette"] = [*injected, *pal][:8]
        changes.append(f"Custom brand/accent colors added: {', '.join(extra_hexes)}")

    # --- 2. Lighting, Camera & Pacing Tweaks ---
    if overrides.lighting_notes:
        l["personal_lighting_signature"] = overrides.lighting_notes
        changes.append(f"Lighting signature note added: {overrides.lighting_notes}")

    if overrides.camera_rig_feel:
        old_rig = m.get("dominant_rig_feel")
        m["dominant_rig_feel"] = overrides.camera_rig_feel
        changes.append(f"Camera rig feel customized: {old_rig} -> {overrides.camera_rig_feel}")

    if abs(overrides.pacing_scale - 1.0) >= 1e-4:
        for k in ("avg_shot_length_s", "median_shot_length_s", "hook_avg_shot_s", "body_avg_shot_s", "pattern_interrupt_interval_s"):
            if isinstance(r.get(k), (int, float)) and r[k] > 0:
                r[k] = round(float(r[k]) * overrides.pacing_scale, 3)
        if isinstance(r.get("cuts_per_minute"), (int, float)) and r["cuts_per_minute"] > 0:
            r["cuts_per_minute"] = round(float(r["cuts_per_minute"]) / overrides.pacing_scale, 2)
        changes.append(f"Editing pacing scaled x{overrides.pacing_scale:.2f} (median shot -> {r.get('median_shot_length_s')}s)")

    # --- 3. Typography & Caption Overrides ---
    typo = d.setdefault("typography_and_packaging", {})
    cap = typo.setdefault(
        "caption_style",
        {
            "font_archetype": "bold_geometric_sans",
            "case_style": "UPPERCASE",
            "primary_color_hex": "#FFFFFF",
            "highlight_color_hex": "#FACC15",
            "stroke_and_shadow": "4px black outline + soft drop shadow",
            "position_zone": "lower_third",
            "animation_feel": "word_pop_bounce",
            "words_per_caption_chunk": 3,
        },
    )
    cap_updates = {
        "font_archetype": overrides.caption_font_archetype,
        "primary_color_hex": overrides.caption_primary_hex,
        "highlight_color_hex": overrides.caption_highlight_hex or overrides.accent_color_hex,
        "case_style": overrides.caption_case_style,
        "position_zone": overrides.caption_position_zone,
        "animation_feel": overrides.caption_animation_feel,
    }
    for ck, cv in cap_updates.items():
        if cv:
            cap[ck] = cv
            changes.append(f"Caption {ck} -> {cv}")

    # --- 4. Characteristic Traits, Brand Identity & Custom Rules ---
    if overrides.custom_codename:
        d["style_codename"] = overrides.custom_codename
        d["style_name"] = overrides.custom_codename
        changes.append(f"Codename customized: {overrides.custom_codename}")
    elif overrides.brand_name:
        base_name = d.get("style_codename") or d.get("style_name") or "Custom Style"
        d["style_codename"] = f"{overrides.brand_name} × {base_name}"
        d["style_name"] = d["style_codename"]
        changes.append(f"Brand signature attached: {overrides.brand_name}")

    if overrides.creator_persona:
        d["director_persona"] = overrides.creator_persona
        changes.append(f"Creator persona set: {overrides.creator_persona}")

    if overrides.characteristic_traits:
        d["personal_characteristic_traits"] = list(overrides.characteristic_traits)
        changes.append(f"Added {len(overrides.characteristic_traits)} personal characteristic trait(s)")

    cine = d.setdefault("cinematography_and_lighting", {})
    do_rules = list(cine.get("visual_do_rules") or [])
    for t in overrides.characteristic_traits:
        rule = f"Signature Trait: {t}"
        if rule not in do_rules:
            do_rules.append(rule)
    for r_txt in overrides.extra_do_rules:
        if r_txt not in do_rules:
            do_rules.append(r_txt)
    if do_rules:
        cine["visual_do_rules"] = do_rules

    never_rules = list(d.get("master_negative_constraints") or cine.get("visual_never_rules") or [])
    for nr in overrides.extra_never_rules:
        if nr not in never_rules:
            never_rules.append(nr)
    if never_rules:
        d["master_negative_constraints"] = never_rules
        cine["visual_never_rules"] = never_rules

    if overrides.extra_do_rules:
        changes.append(f"Added {len(overrides.extra_do_rules)} custom ALWAYS-DO rule(s)")
    if overrides.extra_never_rules:
        changes.append(f"Added {len(overrides.extra_never_rules)} custom NEVER-DO rule(s)")

    # Add a dedicated Personalization pillar to director_dna
    pillars = list(d.get("signature_pillars") or [])
    pillars.append(
        {
            "pillar": "Personal Signature",
            "measured_spec": ", ".join(changes[:4]),
            "creative_rule": "; ".join(overrides.characteristic_traits or overrides.extra_do_rules or changes[:3]),
        }
    )
    d["signature_pillars"] = pillars

    record = {
        "personalized": True,
        "mode": "base_plus_personal_signature",
        "applied_changes": changes,
        "overrides": overrides.to_dict(),
    }
    return c, l, m, r, d, record


def prompt_interactive_personalization(
    *,
    color_dna: dict[str, Any],
    lighting_dna: dict[str, Any],
    motion_summary: dict[str, Any],
    rhythm_metrics: dict[str, Any],
    input_fn=input,
) -> StyleOverrides | None:
    """Interactive CLI pre-build gate asking the user if they want to personalize the base style.

    If the user answers 'n' / 'no' / Enter, returns None so the exact reverse-engineered style is saved.
    """
    print("\n=== Base Style DNA Preview (before creating Style Vault & Skill) ===")
    print(f"  Color Grade:  {color_dna.get('grade_archetype')} (~{color_dna.get('estimated_kelvin')}K, sat={color_dna.get('saturation_mean')}, contrast={color_dna.get('contrast_std')})")
    print(f"  Lighting Rig: {lighting_dna.get('lighting_style')} ({(lighting_dna.get('fill_light') or {}).get('contrast_ratio')} ratio)")
    print(f"  Camera Feel:  {motion_summary.get('dominant_camera_move')} / {motion_summary.get('dominant_rig_feel')}")
    print(f"  Editing Pace: {rhythm_metrics.get('pacing_profile')} (median {rhythm_metrics.get('median_shot_length_s')}s)")
    print("====================================================================")

    ans = input_fn(
        "\nDo you want to personalize this style before creating the Style Vault & Skill "
        "(e.g. tweak colors/warmth, accent hex, caption colors, or add characteristic traits)? [y/N]: "
    ).strip().lower()
    if ans not in ("y", "yes"):
        print("-> Keeping 100% exact reverse-engineered style and details.\n")
        return None

    print("Press Enter on any prompt to keep the exact reverse-engineered value.\n")
    brand = input_fn("  Brand / creator name (optional): ").strip() or None
    persona = input_fn("  Creator persona / vibe (optional): ").strip() or None
    accent = input_fn("  Signature accent/caption highlight hex color (e.g. #00F5D4): ").strip() or None
    k_raw = input_fn("  Color warmth shift in Kelvin (e.g. +400 warmer, -400 cooler, 0=exact): ").strip()
    kelvin_shift = int(k_raw) if k_raw else 0
    sat_raw = input_fn("  Saturation multiplier (e.g. 1.15 punchier, 0.85 muted, 1.0=exact): ").strip()
    sat_scale = float(sat_raw) if sat_raw else 1.0
    pace_raw = input_fn("  Editing pace multiplier (e.g. 0.85 faster, 1.2 slower, 1.0=exact): ").strip()
    pace_scale = float(pace_raw) if pace_raw else 1.0
    lighting_note = input_fn("  Custom lighting touch (e.g. subtle cyan rim light on right): ").strip() or None
    traits_raw = input_fn("  Characteristic traits (comma-separated, e.g. matte-black glasses, desk lamp practical): ").strip()
    traits = [t.strip() for t in traits_raw.split(",") if t.strip()] if traits_raw else []
    do_raw = input_fn("  Extra ALWAYS-DO rules (comma-separated, optional): ").strip()
    do_rules = [x.strip() for x in do_raw.split(",") if x.strip()] if do_raw else []
    never_raw = input_fn("  Extra NEVER-DO rules (comma-separated, optional): ").strip()
    never_rules = [x.strip() for x in never_raw.split(",") if x.strip()] if never_raw else []

    ov = StyleOverrides(
        brand_name=brand,
        creator_persona=persona,
        accent_color_hex=accent,
        kelvin_shift=kelvin_shift,
        saturation_scale=sat_scale,
        pacing_scale=pace_scale,
        lighting_notes=lighting_note,
        characteristic_traits=traits,
        extra_do_rules=do_rules,
        extra_never_rules=never_rules,
    )
    return None if ov.is_empty() else ov
