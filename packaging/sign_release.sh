#!/bin/bash
# Sign both installers and write the two feeds that announce them.
#
#   ./packaging/sign_release.sh <image.dmg> <setup.exe> <notes.md> <download folder URL> <new folder>
set -euo pipefail
cd "$(dirname "$0")/.."
DMG="${1:?disk image}" EXE="${2:?Windows installer}" NOTES="${3:?release notes}"
URL="${4:?download folder URL}" OUT="${5:?new folder}"
SEED="${SPARKLE_PRIVATE_KEY:?Set the private Sparkle key}"
unset SPARKLE_PRIVATE_KEY
VERSION="$(python3 packaging/release.py --version)"
BIN="${SPARKLE_DIR:-$(./packaging/fetch_sparkle.sh)}/bin"

# The key only travels through pipes: never in an argument or a file.
key() { printf '%s\n' "$SEED"; }
sign() { key | "$BIN/sign_update" --ed-key-file - "$@"; }

# The feed lists every image in the folder, so it has to be a new one.
mkdir -p "$(dirname "$OUT")"
mkdir "$OUT"
NAME="$(basename "$DMG")"
cp "$DMG" "$OUT/$NAME"
cp "$NOTES" "$OUT/${NAME%.dmg}.md"  # the feed tool finds the notes by name
key | "$BIN/generate_appcast" --ed-key-file - --embed-release-notes --maximum-deltas 0 \
    --download-url-prefix "${URL%/}/" "$OUT"

# Leave the signed Mac feed byte-for-byte as generated. WinSparkle has a
# separate feed because it would consider the disk image a Windows update.
sign --verify "$OUT/appcast.xml"
SETUP="$(basename "$EXE")"
cp "$EXE" "$OUT/$SETUP"
WINDOWS_SIGNATURE="$(sign -p "$OUT/$SETUP")"
MAC_SIGNATURE="$(python3 packaging/appcast.py "$OUT" "$VERSION" "$URL" "$WINDOWS_SIGNATURE")"
sign --verify "$OUT/$NAME" "$MAC_SIGNATURE"
sign --verify "$OUT/$SETUP" "$WINDOWS_SIGNATURE"
echo "Signed and checked $NAME and $SETUP"
