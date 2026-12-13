#!/usr/bin/env bash
# One-command installer for gemini-video-dna CLI + Antigravity Skill.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GLOBAL_FLAG=""
if [[ "${1:-}" == "--global" ]]; then
  GLOBAL_FLAG="--global"
fi

echo "==> Installing gemini-video-dna Python package..."
python3 -m pip install -e "$REPO_DIR"

echo "==> Installing Antigravity skill..."
video-dna install-skill $GLOBAL_FLAG

echo "==> Running environment doctor checkup..."
video-dna doctor
