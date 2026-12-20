# CLAUDE.md — Claude Code Instructions (`gemini-video-dna` v2.0)

See [AGENTS.md](./AGENTS.md) for the complete universal agent workflow, provider matrix, and engineering rules.

## Quick Commands for Claude Code
```bash
# Install the skill into Claude Code (.claude/skills/) or all agents
video-dna install-skill --agent claude
video-dna install-skill --agent all

# Reverse-engineer a reference video (auto-uses ANTHROPIC_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY)
video-dna analyze reference.mp4 --name my-style --provider auto --search-github

# Run the mandatory 10s different-topic frame-by-frame Proof Gate before installing the style Skill
video-dna proof-check ./styles/my-style --simulate-proof --topic "Artisan Espresso" --install-skill-on-pass --agent claude

# Run the full 6-archetype quantitative benchmark & unit test suite
pytest -v && video-dna benchmark
```
