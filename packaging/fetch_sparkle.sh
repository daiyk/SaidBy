#!/bin/bash
# Download the Sparkle update framework and its release tools, pinned by
# version and checksum. Prints the folder; does nothing if it is already there.
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION=2.10.1
SHA256=1a856d2a9edb8e628de88121d7be04cf0e2167f8641650b78fca00b14244cf27
TARGET="${PWD}/build/sparkle-${VERSION}"

if [ ! -d "${TARGET}" ]; then
    ARCHIVE="${TARGET}.tar.xz"
    mkdir -p "${TARGET}.partial"
    curl --fail --location --silent --show-error --retry 3 --output "${ARCHIVE}" \
        "https://github.com/sparkle-project/Sparkle/releases/download/${VERSION}/Sparkle-${VERSION}.tar.xz"
    echo "${SHA256}  ${ARCHIVE}" | shasum -a 256 --check >&2
    tar -xJf "${ARCHIVE}" -C "${TARGET}.partial" ./Sparkle.framework ./bin ./LICENSE
    mv "${TARGET}.partial" "${TARGET}"
fi
echo "${TARGET}"
