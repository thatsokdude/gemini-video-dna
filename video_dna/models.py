"""Universal Multimodal AI model registry, provider routing, and strict API parameter guards.

Supports ALL frontier multimodal models that can see video/images and hear audio:

- **Google Gemini 4 (`provider="gemini"`):**
  - ``gemini-4-carbon``   — Deepest reasoning, visual verification & Director DNA synthesis (LOW|MEDIUM|HIGH)
  - ``gemini-4-neon``     — High-steerability cinematography, shot forensics & prompt crafting (LOW|MEDIUM|HIGH|XHIGH)
  - ``gemini-4-hydrogen`` — Fast, cost-efficient & free-tier multimodal analysis (LOW|MEDIUM|HIGH|XHIGH)
  - ``gemini-omni-1.2-flash`` — Native video generation & conversational editing up to 15s with audio
- **OpenAI GPT-6.3 Astra (`provider="openai"`):**
  - ``gpt-6.3-astra``     — Flagship 1.05M-context reasoning model with native Responses API ``video_read``
                            (agentic frame + audio inspection), ``input_audio``, and effort levels
                            (low | medium | high | xhigh | max)
  - ``gpt-4o`` / ``gpt-4.1`` — Vision/audio fallback OpenAI models
- **Anthropic Claude 5.5 (`provider="anthropic"`):**
  - ``claude-opus-5-5``, ``claude-sonnet-5-5``, ``claude-haiku-5-5`` — Native vision + structured reasoning
    with automatic video-to-keyframe-burst adaptation
- **OpenAI-Compatible (`provider="openai-compatible"`):**
  - Any OpenAI-compatible multimodal endpoint (OpenRouter, Qwen3-VL, Grok Vision, Ollama, vLLM, Azure, Bedrock)

Gemini 4 API guards remain strictly enforced: deprecated parameters (``temperature``, ``top_p``, ``top_k``)
and deprecated models (``gemini-4-argon``) are never sent to Gemini 4 endpoints.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ThinkingLevelStr = Literal["LOW", "MEDIUM", "HIGH", "XHIGH", "MAX"]
MediaResolutionStr = Literal["LOW", "MEDIUM", "HIGH", "ULTRA_HIGH"]
TierName = Literal["ultra", "balanced", "fast"]
ProviderName = Literal["auto", "gemini", "openai", "anthropic", "openai-compatible"]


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


@dataclass(frozen=True)
class MultimodalModelSpec:
    provider: str
    model_id: str
    display_name: str
    role: str
    context_tokens: int
    native_video: bool
    native_audio: bool
    native_images: bool
    supported_effort_levels: tuple[str, ...]
    default_effort: str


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

OPENAI_MODELS: dict[str, MultimodalModelSpec] = {
    "gpt-6.3-astra": MultimodalModelSpec(
        provider="openai",
        model_id="gpt-6.3-astra",
        display_name="GPT-6.3 Astra",
        role="OpenAI flagship with native Responses API video_read (synchronized video + audio) & persistent reasoning",
        context_tokens=1_050_000,
        native_video=True,
        native_audio=True,
        native_images=True,
        supported_effort_levels=("low", "medium", "high", "xhigh", "max"),
        default_effort="high",
    ),
    "gpt-4.1": MultimodalModelSpec(
        provider="openai",
        model_id="gpt-4.1",
        display_name="GPT-4.1",
        role="High-resolution vision & structured JSON reasoning (auto keyframe-burst video adaptation)",
        context_tokens=1_047_576,
        native_video=False,
        native_audio=False,
        native_images=True,
        supported_effort_levels=("low", "medium", "high"),
        default_effort="medium",
    ),
    "gpt-4o": MultimodalModelSpec(
        provider="openai",
        model_id="gpt-4o",
        display_name="GPT-4o",
        role="Multimodal image + audio model (auto keyframe-burst video adaptation)",
        context_tokens=128_000,
        native_video=False,
        native_audio=True,
        native_images=True,
        supported_effort_levels=("low", "medium", "high"),
        default_effort="medium",
    ),
}

ANTHROPIC_MODELS: dict[str, MultimodalModelSpec] = {
    "claude-opus-5-5": MultimodalModelSpec(
        provider="anthropic",
        model_id="claude-opus-5-5",
        display_name="Claude Opus 5.5",
        role="Anthropic flagship visual reasoning, cinematography critique & Director DNA synthesis",
        context_tokens=1_000_000,
        native_video=False,
        native_audio=False,
        native_images=True,
        supported_effort_levels=("low", "medium", "high"),
        default_effort="high",
    ),
    "claude-sonnet-5-5": MultimodalModelSpec(
        provider="anthropic",
        model_id="claude-sonnet-5-5",
        display_name="Claude Sonnet 5.5",
        role="Fast high-accuracy multimodal storyboard & shot breakdown",
        context_tokens=1_000_000,
        native_video=False,
        native_audio=False,
        native_images=True,
        supported_effort_levels=("low", "medium", "high"),
        default_effort="medium",
    ),
    "claude-haiku-5-5": MultimodalModelSpec(
        provider="anthropic",
        model_id="claude-haiku-5-5",
        display_name="Claude Haiku 5.5",
        role="Ultra-fast cost-efficient shot visual analysis",
        context_tokens=200_000,
        native_video=False,
        native_audio=False,
        native_images=True,
        supported_effort_levels=("low", "medium"),
        default_effort="low",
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
    """Assigns the optimal model & reasoning effort to each pipeline stage."""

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
    provider: str = "gemini"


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
        provider="gemini",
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
        provider="gemini",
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
        provider="gemini",
    ),
}

OPENAI_TIER_ROUTING: dict[TierName, TierRouting] = {
    "ultra": TierRouting(
        name="ultra",
        global_pass_model="gpt-6.3-astra",
        global_thinking="XHIGH",
        shot_pass_model="gpt-6.3-astra",
        shot_thinking="HIGH",
        synthesis_model="gpt-6.3-astra",
        synthesis_thinking="XHIGH",
        director_model="gpt-6.3-astra",
        director_thinking="HIGH",
        critic_model="gpt-6.3-astra",
        critic_thinking="HIGH",
        hero_frame_resolution="ULTRA_HIGH",
        strip_resolution="HIGH",
        storyboard_resolution="HIGH",
        provider="openai",
    ),
    "balanced": TierRouting(
        name="balanced",
        global_pass_model="gpt-6.3-astra",
        global_thinking="HIGH",
        shot_pass_model="gpt-6.3-astra",
        shot_thinking="MEDIUM",
        synthesis_model="gpt-6.3-astra",
        synthesis_thinking="HIGH",
        director_model="gpt-6.3-astra",
        director_thinking="HIGH",
        critic_model="gpt-6.3-astra",
        critic_thinking="MEDIUM",
        hero_frame_resolution="ULTRA_HIGH",
        strip_resolution="HIGH",
        storyboard_resolution="MEDIUM",
        provider="openai",
    ),
    "fast": TierRouting(
        name="fast",
        global_pass_model="gpt-6.3-astra",
        global_thinking="MEDIUM",
        shot_pass_model="gpt-6.3-astra",
        shot_thinking="LOW",
        synthesis_model="gpt-6.3-astra",
        synthesis_thinking="MEDIUM",
        director_model="gpt-6.3-astra",
        director_thinking="MEDIUM",
        critic_model="gpt-6.3-astra",
        critic_thinking="LOW",
        hero_frame_resolution="HIGH",
        strip_resolution="MEDIUM",
        storyboard_resolution="MEDIUM",
        provider="openai",
    ),
}

ANTHROPIC_TIER_ROUTING: dict[TierName, TierRouting] = {
    "ultra": TierRouting(
        name="ultra",
        global_pass_model="claude-opus-5-5",
        global_thinking="HIGH",
        shot_pass_model="claude-opus-5-5",
        shot_thinking="HIGH",
        synthesis_model="claude-opus-5-5",
        synthesis_thinking="HIGH",
        director_model="claude-opus-5-5",
        director_thinking="HIGH",
        critic_model="claude-opus-5-5",
        critic_thinking="HIGH",
        hero_frame_resolution="ULTRA_HIGH",
        strip_resolution="HIGH",
        storyboard_resolution="HIGH",
        provider="anthropic",
    ),
    "balanced": TierRouting(
        name="balanced",
        global_pass_model="claude-opus-5-5",
        global_thinking="HIGH",
        shot_pass_model="claude-sonnet-5-5",
        shot_thinking="MEDIUM",
        synthesis_model="claude-opus-5-5",
        synthesis_thinking="HIGH",
        director_model="claude-sonnet-5-5",
        director_thinking="HIGH",
        critic_model="claude-sonnet-5-5",
        critic_thinking="MEDIUM",
        hero_frame_resolution="ULTRA_HIGH",
        strip_resolution="HIGH",
        storyboard_resolution="MEDIUM",
        provider="anthropic",
    ),
    "fast": TierRouting(
        name="fast",
        global_pass_model="claude-sonnet-5-5",
        global_thinking="MEDIUM",
        shot_pass_model="claude-haiku-5-5",
        shot_thinking="LOW",
        synthesis_model="claude-sonnet-5-5",
        synthesis_thinking="MEDIUM",
        director_model="claude-sonnet-5-5",
        director_thinking="MEDIUM",
        critic_model="claude-haiku-5-5",
        critic_thinking="LOW",
        hero_frame_resolution="HIGH",
        strip_resolution="MEDIUM",
        storyboard_resolution="MEDIUM",
        provider="anthropic",
    ),
}


def validate_gemini4_model(model_id: str) -> Gemini4ModelSpec:
    """Strictly ensure only active Gemini 4 models are used when targeting Gemini."""
    if model_id == "gemini-4-argon":
        raise ValueError(
            "gemini-4-argon is deprecated (routes to gemini-4-carbon). "
            "Use 'gemini-4-carbon', 'gemini-4-neon', or 'gemini-4-hydrogen'."
        )
    if model_id not in GEMINI4_MODELS:
        allowed = ", ".join(GEMINI4_MODELS.keys())
        raise ValueError(
            f"Unsupported Gemini model {model_id!r}. Active Gemini 4 models are: {allowed}."
        )
    return GEMINI4_MODELS[model_id]


def clamp_thinking_level(model_id: str, level: str) -> ThinkingLevelStr:
    """Validate and clamp thinking_level to what the target Gemini 4 model supports."""
    spec = validate_gemini4_model(model_id)
    normalized = level.strip().upper()
    if normalized in ("XHIGH", "MAX") and "XHIGH" not in spec.supported_thinking_levels:
        return "HIGH"
    if normalized == "MAX":
        return "XHIGH"
    if normalized not in spec.supported_thinking_levels:
        return spec.default_thinking_level
    return normalized  # type: ignore[return-value]


def clamp_openai_effort(model_id: str, level: str) -> str:
    """Map universal thinking level to OpenAI GPT-6.3 Astra reasoning.effort."""
    spec = OPENAI_MODELS.get(model_id)
    norm = level.strip().lower()
    if spec is None:
        return norm if norm in ("low", "medium", "high", "xhigh", "max") else "high"
    if norm in spec.supported_effort_levels:
        return norm
    if norm == "max" and "xhigh" in spec.supported_effort_levels:
        return "xhigh"
    if norm in ("xhigh", "max") and "high" in spec.supported_effort_levels:
        return "high"
    return spec.default_effort


def get_tier_routing(
    tier: str = "balanced",
    *,
    provider: str = "gemini",
    model_override: str | None = None,
) -> TierRouting:
    """Return stage-by-stage model routing for any supported multimodal provider."""
    key = tier.strip().lower()
    if key == "free":
        key = "fast"
    if key not in TIER_ROUTING:
        raise ValueError(f"Unknown tier {tier!r}. Choose from: ultra, balanced, fast (or free).")

    prov = (provider or "gemini").strip().lower()
    if prov == "openai":
        base = OPENAI_TIER_ROUTING[key]  # type: ignore[index]
    elif prov == "anthropic":
        base = ANTHROPIC_TIER_ROUTING[key]  # type: ignore[index]
    elif prov == "openai-compatible":
        custom_model = (model_override or "gpt-6.3-astra").strip()
        return TierRouting(
            name=key,  # type: ignore[arg-type]
            global_pass_model=custom_model,
            global_thinking="HIGH" if key != "fast" else "MEDIUM",
            shot_pass_model=custom_model,
            shot_thinking="MEDIUM" if key != "ultra" else "HIGH",
            synthesis_model=custom_model,
            synthesis_thinking="HIGH",
            director_model=custom_model,
            director_thinking="HIGH",
            critic_model=custom_model,
            critic_thinking="MEDIUM",
            hero_frame_resolution="ULTRA_HIGH" if key != "fast" else "HIGH",
            strip_resolution="HIGH" if key != "fast" else "MEDIUM",
            storyboard_resolution="MEDIUM",
            provider="openai-compatible",
        )
    else:
        base = TIER_ROUTING[key]  # type: ignore[index]

    if model_override and model_override.strip():
        m = model_override.strip()
        return TierRouting(
            name=base.name,
            global_pass_model=m,
            global_thinking=base.global_thinking,
            shot_pass_model=m,
            shot_thinking=base.shot_thinking,
            synthesis_model=m,
            synthesis_thinking=base.synthesis_thinking,
            director_model=m,
            director_thinking=base.director_thinking,
            critic_model=m,
            critic_thinking=base.critic_thinking,
            hero_frame_resolution=base.hero_frame_resolution,
            strip_resolution=base.strip_resolution,
            storyboard_resolution=base.storyboard_resolution,
            provider=base.provider,
        )
    return base

