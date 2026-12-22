#!/bin/bash
# Sign a disk image for in-app updates and write the feed that announces it.
#
#   SPARKLE_PRIVATE_KEY=... ./packaging/sign_release.sh <image.dmg> <notes.md> <download folder URL> <new folder>
#
# The new folder receives the disk image, its notes and the signed appcast.xml.
# The image and the feed have to be published together, at the given address.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${SPARKLE_PRIVATE_KEY:?Set the private Sparkle key}"
DMG="${1:?disk image}" NOTES="${2:?release notes}" URL="${3:?download folder URL}" OUT="${4:?new folder}"
BIN="${SPARKLE_DIR:-$(./packaging/fetch_sparkle.sh)}/bin"

# The key only travels through pipes: never in an argument or a file.
key() { printf '%s\n' "${SPARKLE_PRIVATE_KEY}"; }

# The feed lists every image in the folder, so it has to be a new one.
mkdir -p "$(dirname "${OUT}")"
mkdir "${OUT}"
NAME="$(basename "${DMG}")"
cp "${DMG}" "${OUT}/${NAME}"
cp "${NOTES}" "${OUT}/${NAME%.dmg}.md"  # the feed tool finds the notes by name
key | "${BIN}/generate_appcast" --ed-key-file - --embed-release-notes --maximum-deltas 0 \
    --download-url-prefix "${URL%/}/" "${OUT}"

# Check the result the way an installed app will.
key | "${BIN}/sign_update" --ed-key-file - --verify "${OUT}/appcast.xml"
SIGNATURE="$(xmllint --xpath 'string(/rss/channel/item/enclosure/@*[local-name()="edSignature"])' "${OUT}/appcast.xml")"
test -n "${SIGNATURE}"
key | "${BIN}/sign_update" --ed-key-file - --verify "${OUT}/${NAME}" "${SIGNATURE}"
echo "Signed ${OUT}/${NAME}"
