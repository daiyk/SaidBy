#!/bin/bash
# Build the macOS app and a disk image (.dmg) that people can install from.
#
#   ./packaging/build_macos.sh
#
# Result: dist/Speech-Speaker-Recognition-<version>-macos-arm64.dmg
set -euo pipefail
cd "$(dirname "$0")/.."

APP="Speech Speaker Recognition"
VERSION="$(uv run python -c 'import speech_pipeline; print(speech_pipeline.__version__)')"
DMG="dist/Speech-Speaker-Recognition-${VERSION}-macos-$(uname -m).dmg"

# PyInstaller imports the libraries while it inspects them. Keep them from
# reporting usage or going online from the build machine.
export PYANNOTE_METRICS_ENABLED=false ORT_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1

uv sync --group packaging
uv run python packaging/make_icon.py
uv run python packaging/collect_licenses.py
uv run python packaging/bundle_models.py
uv run pyinstaller packaging/speech_app.spec --noconfirm

# Without a paid Apple developer certificate the app is signed "ad hoc": it
# runs, but macOS asks for confirmation the first time (right-click, Open).
# To sign properly, set SIGN_IDENTITY to your "Developer ID Application" name.
codesign --force --deep --sign "${SIGN_IDENTITY:--}" "dist/${APP}.app"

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
