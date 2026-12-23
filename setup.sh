#!/bin/bash
# Set up a development copy. People who use an installer do not need this.
set -e

if ! command -v uv &> /dev/null; then
    echo "uv is needed to install the project. Get it with:"
    echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi

# Creates .venv and installs everything, FFmpeg included (inside PyAV).
uv sync --group dev

echo ""
echo "Done. Start the app with:"
echo "  uv run speech-app"
echo ""
echo "Or use the command line:"
echo "  uv run speech-pipeline models"
echo "  uv run speech-pipeline setup"
