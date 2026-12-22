#!/bin/bash
# Put the speaker model that ships inside the app into packaging/bundled_models/.
# For machines without a copy, such as GitHub's. Needs HF_TOKEN: a Hugging Face
# token of an account that has accepted the model's terms.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${HF_TOKEN:?Set a Hugging Face token}"

# The exact state of the repository that was tested with this app.
uv run --no-dev hf download pyannote/speaker-diarization-community-1 \
    --revision 3533c8cf8e369892e6b79ff1bf80f7b0286a54ee \
    --include "config.yaml" --include "README.md" \
    --include "embedding/*" --include "segmentation/*" --include "plda/*" \
    --local-dir packaging/bundled_models/pyannote-community-1
