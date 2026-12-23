"""Write the Windows feed and check the files referenced by both release feeds."""

from __future__ import annotations

import base64
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlsplit

SPARKLE = "http://www.andymatuschak.org/xml-namespaces/sparkle"
ET.register_namespace("sparkle", SPARKLE)
NS = "{" + SPARKLE + "}"


def windows_feed(installer: Path, version: str, url: str, signature: str) -> None:
    """Only the installer is signed. Keep HTML and command-line options out of the feed."""
    size = installer.stat().st_size
    if not 0 < size < 2**31:
        raise ValueError("WinSparkle needs a non-empty installer smaller than 2 GiB.")
    if len(base64.b64decode(signature, validate=True)) != 64:
        raise ValueError("Expected a base64-encoded 64-byte Ed25519 signature.")
    rss = ET.Element("rss", version="2.0")
    channel = ET.SubElement(rss, "channel")
    ET.SubElement(channel, "title").text = "SaidBy for Windows"
    item = ET.SubElement(channel, "item")
    ET.SubElement(item, "title").text = f"SaidBy {version}"
    ET.SubElement(item, NS + "version").text = version
    ET.SubElement(
        item,
        "enclosure",
        {
            "url": f"{url.rstrip('/')}/{installer.name}",
            "length": str(size),
            "type": "application/octet-stream",
            NS + "os": "windows-x64",
            NS + "edSignature": signature,
        },
    )
    ET.indent(rss)
    ET.ElementTree(rss).write(
        installer.with_name("appcast-windows.xml"), encoding="utf-8", xml_declaration=True
    )


def check_feed(feed: Path, file: Path, version: str, url: str) -> str:
    """Return the signature from the published XML for sign_update --verify."""
    items = ET.parse(feed).findall("channel/item")
    if len(items) != 1 or items[0].findtext(NS + "version") != version:
        raise ValueError(f"{feed.name} must announce just version {version}.")
    files = items[0].findall("enclosure")
    if (
        len(files) != 1
        or files[0].get("url") != f"{url.rstrip('/')}/{file.name}"
        or files[0].get("length") != str(file.stat().st_size)
    ):
        raise ValueError(f"{feed.name} does not describe {file.name}.")
    signature = files[0].get(NS + "edSignature")
    if not signature:
        raise ValueError(f"{file.name} has no signature in {feed.name}.")
    return signature


def main(folder: Path, version: str, url: str, signature: str) -> None:
    address = urlsplit(url)
    if address.scheme != "https" or not address.netloc or address.query or address.fragment:
        raise ValueError("Expected an HTTPS release folder URL.")
    dmg = folder / f"SaidBy-{version}-macos-arm64.dmg"
    exe = folder / f"SaidBy-{version}-windows-setup.exe"
    mac = check_feed(folder / "appcast.xml", dmg, version, url)
    windows_feed(exe, version, url, signature)
    if check_feed(folder / "appcast-windows.xml", exe, version, url) != signature:
        raise ValueError("Wrong Windows signature in appcast-windows.xml.")
    print(mac)


if __name__ == "__main__":
    try:
        main(Path(sys.argv[1]), *sys.argv[2:])
    except (OSError, ValueError, ET.ParseError) as exc:
        sys.exit(f"Cannot prepare update feeds: {exc}")
