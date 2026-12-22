#!/bin/bash
# Build the macOS app and a disk image (.dmg) that people can install from.
#
#   ./packaging/build_macos.sh
#
# Result: dist/Speech-Speaker-Recognition-<version>-macos-arm64.dmg
#
# Optional environment variables:
#   SPARKLE_PUBLIC_KEY     include in-app updates that trust this key. Without
#                          it, the app only links to the releases page.
#   SPARKLE_DIR            an unpacked Sparkle release, instead of downloading it
#   REQUIRE_SPEAKER_MODEL  set to 1 to stop if no speaker model is bundled
#   SIGN_IDENTITY          a "Developer ID Application" name
set -euo pipefail
cd "$(dirname "$0")/.."

APP="Speech Speaker Recognition"
BUNDLE="dist/${APP}.app"
FEED="https://github.com/daiyk/Speech-Speaker-Recognition/releases/latest/download/appcast.xml"
VERSION="$(uv run python -c 'import speech_pipeline; print(speech_pipeline.__version__)')"
DMG="dist/Speech-Speaker-Recognition-${VERSION}-macos-$(uname -m).dmg"

# PyInstaller imports the libraries while it inspects them. Keep them from
# reporting usage or going online from the build machine.
export PYANNOTE_METRICS_ENABLED=false ORT_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1

uv sync --group packaging
uv run python packaging/make_icon.py
uv run python packaging/collect_licenses.py
uv run python packaging/bundle_models.py ${REQUIRE_SPEAKER_MODEL:+--require-speaker-model}
uv run pyinstaller packaging/speech_app.spec --noconfirm

# Without a paid Apple developer certificate the app is signed "ad hoc": it
# runs, but macOS asks for confirmation the first time (System Settings,
# Privacy & Security, Open Anyway).
# To sign properly, set SIGN_IDENTITY to your "Developer ID Application" name.
SIGN=(codesign --force --sign "${SIGN_IDENTITY:--}")
"${SIGN[@]}" --deep "${BUNDLE}"

if [ -n "${SPARKLE_PUBLIC_KEY:-}" ]; then
    SPARKLE_DIR="${SPARKLE_DIR:-$(./packaging/fetch_sparkle.sh)}"
    FRAMEWORK="${BUNDLE}/Contents/Frameworks/Sparkle.framework"
    PLIST="${BUNDLE}/Contents/Info.plist"
    ditto "${SPARKLE_DIR}/Sparkle.framework" "${FRAMEWORK}"
    cp "${SPARKLE_DIR}/LICENSE" "${BUNDLE}/Contents/Resources/Sparkle-LICENSE.txt"
    plutil -insert SUFeedURL -string "${FEED}" "${PLIST}"
    plutil -insert SUPublicEDKey -string "${SPARKLE_PUBLIC_KEY}" "${PLIST}"
    # The app goes online only when asked to: no automatic checks, no question.
    plutil -insert SUEnableAutomaticChecks -bool NO "${PLIST}"
    # Trust nothing that the key did not sign: neither the feed nor the image.
    plutil -insert SURequireSignedFeed -bool YES "${PLIST}"
    plutil -insert SUVerifyUpdateBeforeExtraction -bool YES "${PLIST}"
    if [ -n "${SIGN_IDENTITY:-}" ]; then
        # Sparkle's helper programs, inside out. In an "ad hoc" build they keep
        # the signature they come with.
        PARTS="${FRAMEWORK}/Versions/Current"
        "${SIGN[@]}" "${PARTS}/XPCServices/Installer.xpc"
        "${SIGN[@]}" --preserve-metadata=entitlements "${PARTS}/XPCServices/Downloader.xpc"
        "${SIGN[@]}" "${PARTS}/Autoupdate" "${PARTS}/Updater.app" "${FRAMEWORK}"
    fi
    # Adding files broke the seal of the app itself, so sign that again.
    "${SIGN[@]}" "${BUNDLE}"
else
    echo "NOTE: SPARKLE_PUBLIC_KEY is not set, so this app cannot update itself."
fi
codesign --verify --deep --strict "${BUNDLE}"

STAGE="$(mktemp -d)"
cp -R "dist/${APP}.app" "${STAGE}/"
ln -s /Applications "${STAGE}/Applications"
rm -f "${DMG}"
if diskutil image create from --help >/dev/null 2>&1; then
    # Newer macOS versions: hdiutil's "create" is deprecated there.
    diskutil image create from --format UDZO --volumeName "${APP}" "${STAGE}" "${DMG}"
else
    hdiutil create -volname "${APP}" -srcfolder "${STAGE}" -ov -format UDZO "${DMG}"
fi
rm -rf "${STAGE}"
echo "Built ${DMG}"
