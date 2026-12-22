#!/bin/bash
# Process every audio and video file in a folder from the command line.
# The desktop app does the same from its window: uv run speech-app
#
#   ./run_pipeline.sh <input folder> [output folder] [min speakers] [max speakers] [mode]
#
# mode: transcribe (text), timestamps (subtitles) or diarize (with speakers,
# the default). Results go to <output folder>/final_srt or final_txt.
# Models and other defaults come from .env (see .env.example); download the
# models first with: uv run speech-pipeline models download <id>
set -e

SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
INPUT_DIR="${1:-}"
OUTPUT_DIR="${2:-}"
MIN_SPEAKERS="${3:-}"
MAX_SPEAKERS="${4:-}"
MODE="${5:-}"

if [ -z "$INPUT_DIR" ] || [ ! -d "$INPUT_DIR" ]; then
    echo "Usage: $0 <input folder> [output folder] [min speakers] [max speakers] [mode]"
    exit 1
fi

# Resolve the caller's paths before changing to the project folder.
INPUT_DIR="$(cd "$INPUT_DIR" && pwd)"
OUTPUT_DIR="${OUTPUT_DIR:-$INPUT_DIR/output}"
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"
cd "$SRC_DIR"

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is needed: curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi
uv sync

ARGS=("$INPUT_DIR" --output-dir "$OUTPUT_DIR")
[ -n "$MODE" ] && ARGS+=(--mode "$MODE")
[ -n "$MIN_SPEAKERS" ] && ARGS+=(--min-speakers "$MIN_SPEAKERS")
[ -n "$MAX_SPEAKERS" ] && ARGS+=(--max-speakers "$MAX_SPEAKERS")
uv run speech-pipeline batch "${ARGS[@]}"
