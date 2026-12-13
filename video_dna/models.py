"""Gemini 4 model registry, tier routing, and strict API parameter guards.

Designed exclusively for the Gemini 4 family (plus Gemini Omni 1.2 Flash for
native multimodal video generation & conversational editing):

- ``gemini-4-carbon``   — Deepest reasoning, visual verification & Director DNA synthesis
                          (thinking_level: LOW | MEDIUM | HIGH; 1M unified context)
- ``gemini-4-neon``     — High-steerability cinematography, shot forensics & prompt crafting
                          (thinking_level: LOW | MEDIUM | HIGH | XHIGH; 1M unified context)
- ``gemini-4-hydrogen`` — Fast, cost-efficient & free-tier multimodal analysis
                          (thinking_level: LOW | MEDIUM | HIGH | XHIGH; 1M unified context)
- ``gemini-omni-1.2-flash`` — Native video generation & conversational editing up to 15s
                              with synchronized audio and up to 6 reference images.

Note: Deprecated parameters (``temperature``, ``top_p``, ``top_k``) and deprecated
models (``gemini-4-argon``, Gemini 2.x/3.x) are intentionally excluded so requests
stay 100% compliant with Gemini 4 API contracts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ThinkingLevelStr = Literal["LOW", "MEDIUM", "HIGH", "XHIGH"]
MediaResolutionStr = Literal["LOW", "MEDIUM", "HIGH", "ULTRA_HIGH"]
TierName = Literal["ultra", "balanced", "fast"]


@dataclass(frozen=True)
class Gemini4ModelSpec:
    model_id: str
    display_name: str
    role: str
    context_tokens: int
    max_sync_output_tokens: int
    supported_thinking_levels: tuple[ThinkingLevelStr, ...]
    default_thinking_level: ThinkingLevelStr
    supports_agentic_video: bool
    supports_per_part_resolution: bool
    free_tier: bool


GEMINI4_MODELS: dict[str, Gemini4ModelSpec] = {
    "gemini-4-carbon": Gemini4ModelSpec(
        model_id="gemini-4-carbon",
        display_name="Gemini 4 Carbon",
        role="Frontier reasoning, Director DNA synthesis, lighting/optics audit & style critic",
        context_tokens=1_048_576,
        max_sync_output_tokens=65_536,
        supported_thinking_levels=("LOW", "MEDIUM", "HIGH"),
        default_thinking_level="HIGH",
        supports_agentic_video=True,
        supports_per_part_resolution=True,
        free_tier=False,
    ),
    "gemini-4-neon": Gemini4ModelSpec(
        model_id="gemini-4-neon",
        display_name="Gemini 4 Neon",
        role="High-steerability shot cinematography, motion physics, packaging & prompt authoring",
        context_tokens=1_048_576,
        max_sync_output_tokens=65_536,
        supported_thinking_levels=("LOW", "MEDIUM", "HIGH", "XHIGH"),
        default_thinking_level="HIGH",
        supports_agentic_video=True,
        supports_per_part_resolution=True,
        free_tier=False,
    ),
    "gemini-4-hydrogen": Gemini4ModelSpec(
        model_id="gemini-4-hydrogen",
        display_name="Gemini 4 Hydrogen",
        role="Fast multimodal video/audio pass, transcript/beat extraction & free-tier analysis",
        context_tokens=1_048_576,
        max_sync_output_tokens=65_536,
        supported_thinking_levels=("LOW", "MEDIUM", "HIGH", "XHIGH"),
        default_thinking_level="HIGH",
        supports_agentic_video=True,
        supports_per_part_resolution=True,
        free_tier=True,
    ),
}

GEMINI_OMNI_MODEL = "gemini-omni-1.2-flash"
GEMINI_OMNI_SPECS = {
    "model_id": GEMINI_OMNI_MODEL,
    "display_name": "Gemini Omni 1.2 Flash",
    "max_clip_seconds": 15.0,
    "max_reference_images": 6,
    "native_audio": True,
    "conversational_edit": True,
    "keyframe_interpolation": True,
    "video_extension": True,
    "api": "interactions",
}


@dataclass(frozen=True)
class TierRouting:
    """Assigns the optimal Gemini 4 model & thinking level to each pipeline stage."""

    name: TierName
    global_pass_model: str
    global_thinking: ThinkingLevelStr
    shot_pass_model: str
    shot_thinking: ThinkingLevelStr
    synthesis_model: str
    synthesis_thinking: ThinkingLevelStr
    director_model: str
    director_thinking: ThinkingLevelStr
    critic_model: str
    critic_thinking: ThinkingLevelStr
    hero_frame_resolution: MediaResolutionStr
    strip_resolution: MediaResolutionStr
    storyboard_resolution: MediaResolutionStr


TIER_ROUTING: dict[TierName, TierRouting] = {
    "ultra": TierRouting(
        name="ultra",
        global_pass_model="gemini-4-carbon",
        global_thinking="HIGH",
        shot_pass_model="gemini-4-neon",
        shot_thinking="HIGH",
        synthesis_model="gemini-4-carbon",
        synthesis_thinking="HIGH",
        director_model="gemini-4-carbon",
        director_thinking="HIGH",
        critic_model="gemini-4-carbon",
        critic_thinking="HIGH",
        hero_frame_resolution="ULTRA_HIGH",
        strip_resolution="HIGH",
        storyboard_resolution="HIGH",
    ),
    "balanced": TierRouting(
        name="balanced",
        global_pass_model="gemini-4-neon",
        global_thinking="HIGH",
        shot_pass_model="gemini-4-hydrogen",
        shot_thinking="MEDIUM",
        synthesis_model="gemini-4-carbon",
        synthesis_thinking="HIGH",
        director_model="gemini-4-neon",
        director_thinking="HIGH",
        critic_model="gemini-4-neon",
        critic_thinking="MEDIUM",
        hero_frame_resolution="ULTRA_HIGH",
        strip_resolution="HIGH",
        storyboard_resolution="MEDIUM",
    ),
    "fast": TierRouting(
        name="fast",
        global_pass_model="gemini-4-hydrogen",
        global_thinking="HIGH",
        shot_pass_model="gemini-4-hydrogen",
        shot_thinking="MEDIUM",
        synthesis_model="gemini-4-hydrogen",
        synthesis_thinking="HIGH",
        director_model="gemini-4-hydrogen",
        director_thinking="HIGH",
        critic_model="gemini-4-hydrogen",
        critic_thinking="MEDIUM",
        hero_frame_resolution="HIGH",
        strip_resolution="MEDIUM",
        storyboard_resolution="MEDIUM",
    ),
}


def validate_gemini4_model(model_id: str) -> Gemini4ModelSpec:
    """Strictly ensure only active Gemini 4 models are used."""
    if model_id == "gemini-4-argon":
        raise ValueError(
            "gemini-4-argon is deprecated (routes to gemini-4-carbon). "
            "Use 'gemini-4-carbon', 'gemini-4-neon', or 'gemini-4-hydrogen'."
        )
    if model_id not in GEMINI4_MODELS:
        allowed = ", ".join(GEMINI4_MODELS.keys())
        raise ValueError(
            f"Unsupported model {model_id!r}. gemini-video-dna is designed exclusively "
            f"for active Gemini 4 models: {allowed}."
        )
    return GEMINI4_MODELS[model_id]


def clamp_thinking_level(model_id: str, level: str) -> ThinkingLevelStr:
    """Validate and clamp thinking_level to what the target Gemini 4 model supports."""
    spec = validate_gemini4_model(model_id)
    normalized = level.strip().upper()
    if normalized == "XHIGH" and "XHIGH" not in spec.supported_thinking_levels:
        return "HIGH"
    if normalized not in spec.supported_thinking_levels:
        return spec.default_thinking_level
    return normalized  # type: ignore[return-value]


def get_tier_routing(tier: str = "balanced") -> TierRouting:
    key = tier.strip().lower()
    if key == "free":
        key = "fast"
    if key not in TIER_ROUTING:
        raise ValueError(f"Unknown tier {tier!r}. Choose from: ultra, balanced, fast (or free).")
    return TIER_ROUTING[key]  # type: ignore[index]
