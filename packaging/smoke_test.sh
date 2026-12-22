#!/bin/bash
# Start the packaged macOS app without a window and check that it answers, has
# the expected version, and brings its speaker model.
#
#   ./packaging/smoke_test.sh <version>
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION="${1:?version}"
PORT="${PORT:-18765}"
DATA="$(mktemp -d)"
SPEECH_APP_DATA_DIR="${DATA}" \
    "dist/Speech Speaker Recognition.app/Contents/MacOS/Speech Speaker Recognition" \
    --server --no-session --port "${PORT}" >"${DATA}/output.txt" 2>&1 &
PID=$!
trap 'kill "${PID}" 2>/dev/null || true' EXIT
if ! curl --silent --fail --retry 90 --retry-delay 1 --retry-connrefused \
    "http://127.0.0.1:${PORT}/api/state" --output "${DATA}/state.json"; then
    cat "${DATA}/output.txt" >&2
    exit 1
fi
python3 - "${DATA}/state.json" "${VERSION}" <<'PY'
import json, sys

state = json.load(open(sys.argv[1], encoding="utf-8"))
assert state["app"]["version"] == sys.argv[2], f"the app says it is {state['app']['version']}"
speaker = next(m for m in state["models"] if m["id"] == "pyannote-community-1")
assert speaker["installed"] and speaker["source"] == "bundled", "the speaker model is not included"
PY
echo "The packaged app ${VERSION} starts and includes its speaker model."
