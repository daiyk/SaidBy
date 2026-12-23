"""Write build/THIRD_PARTY_NOTICES.md: the summary plus every library's licence.

The packaged app ships other people's work, and most licences require their
text to travel with it. This gathers the licence files of every installed
distribution, so the list cannot fall behind the dependencies.
"""

from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAMES = ("LICENSE", "LICENCE", "COPYING", "NOTICE", "THIRD-PARTY")
SKIP = {
    "speech-speaker-recognition",
    "pyinstaller",
    "pyinstaller-hooks-contrib",
    "pytest",
    "black",
    "flake8",
    "mypy",
    "openvino-telemetry",  # left out of the app, see speech_app.spec
}


def licence_texts(distribution: metadata.Distribution) -> list[str]:
    texts = []
    for file in distribution.files or []:
        name = Path(str(file)).name.upper()
        inside = ".dist-info" in str(file)
        if inside and any(wanted in name for wanted in NAMES):
            try:
                path = Path(str(file.locate()))
                # A name in an older encoding must not cost us the whole text.
                texts.append(path.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                pass
    return [text.strip() for text in texts if text and text.strip()]


def main() -> None:
    parts = [(ROOT / "speech_app" / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8").rstrip()]
    parts.append("\n\nFull licence texts\n==================\n")
    missing = []
    seen = set()
    for distribution in sorted(
        metadata.distributions(), key=lambda d: (d.metadata["Name"] or "").lower()
    ):
        name = distribution.metadata["Name"]
        if not name or name.lower() in SKIP or name.lower() in seen:
            continue
        seen.add(name.lower())
        declared = distribution.metadata.get("License-Expression") or ""
        header = f"\n{name} {distribution.version}" + (f" ({declared})" if declared else "")
        texts = licence_texts(distribution)
        if not texts:
            missing.append(name)
            homepage = distribution.metadata.get("Home-page") or ""
            texts = [f"No licence file is included in this package. {homepage}".strip()]
        parts.append(header + "\n" + "-" * len(header.strip()) + "\n\n" + "\n\n".join(texts) + "\n")
    target = ROOT / "build" / "THIRD_PARTY_NOTICES.md"
    target.parent.mkdir(exist_ok=True)
    target.write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {target} ({len(seen)} packages)")
    if missing:
        print("Packages without a licence file, check them by hand: " + ", ".join(missing))


if __name__ == "__main__":
    main()
