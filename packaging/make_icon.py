"""Draw the app icon: a transcript in which two speakers take turns.

Each speaker is a dot in their own colour, followed by the lines they said.
The drawing is described once, below, and used for everything: the icons of
the installers in build/, and two files in speech_app/web/: icon.svg, which
the app shows in its sidebar and as the icon of the browser tab, and icon.ico
for its window and taskbar button on Windows.

Run this again after changing the drawing, and commit the two new files.
"""

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
SVG_FILE = ROOT / "speech_app" / "web" / "icon.svg"
ICO_FILE = SVG_FILE.with_suffix(".ico")

# The tile is 100 units wide and high. Its colour runs from top to bottom.
TILE_TOP = "#4353e0"  # the accent colour of the app
TILE_BOTTOM = "#6e5cf0"
TILE_RADIUS = 22.5

FIRST = "#ffffff"
SECOND = "#ffb84d"

# (left, top, width, height, colour). Every shape has fully rounded ends, so
# a square one is a dot.
SHAPES = [
    (18.8, 24.8, 12.4, 12.4, FIRST),  # the first speaker
    (39.0, 26.5, 41.0, 9.0, FIRST),
    (39.0, 42.5, 27.0, 9.0, FIRST),
    (18.8, 62.8, 12.4, 12.4, SECOND),  # the second speaker
    (39.0, 64.5, 35.0, 9.0, SECOND),
]

SIZE = 1024
MAC_MARGIN = 100 / 1024  # macOS icons leave this much air around the tile
WINDOWS_MARGIN = 0.02  # Windows icons fill their square
ICO_SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)


def _number(value: float) -> str:
    return f"{value:g}"


def svg() -> str:
    """The icon as an SVG file. The tile fills it completely."""
    shapes = "\n".join(
        f'  <rect x="{_number(x)}" y="{_number(y)}" width="{_number(w)}" height="{_number(h)}"'
        f' rx="{_number(min(w, h) / 2)}" fill="{colour}"/>'
        for x, y, w, h, colour in SHAPES
    )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">\n'
        '  <linearGradient id="tile" x1="0" y1="0" x2="0" y2="1">\n'
        f'    <stop offset="0" stop-color="{TILE_TOP}"/>\n'
        f'    <stop offset="1" stop-color="{TILE_BOTTOM}"/>\n'
        "  </linearGradient>\n"
        f'  <rect width="100" height="100" rx="{_number(TILE_RADIUS)}" fill="url(#tile)"/>\n'
        f"{shapes}\n"
        "</svg>\n"
    )


def draw(size: int = SIZE, margin: float = MAC_MARGIN) -> Image.Image:
    """The icon as a picture, with `margin` (a share of the size) left empty around the tile."""
    side = size * 4  # draw large, shrink for smooth edges
    left = round(side * margin)
    unit = (side - 2 * left) / 100

    def box(x: float, y: float, w: float, h: float) -> tuple[float, float, float, float]:
        return (left + x * unit, left + y * unit, left + (x + w) * unit, left + (y + h) * unit)

    blend = Image.linear_gradient("L").resize((side, side))  # black at the top, white at the bottom
    colours = Image.composite(
        Image.new("RGB", (side, side), TILE_BOTTOM), Image.new("RGB", (side, side), TILE_TOP), blend
    )
    tile = Image.new("L", (side, side), 0)
    ImageDraw.Draw(tile).rounded_rectangle(box(0, 0, 100, 100), radius=TILE_RADIUS * unit, fill=255)
    icon = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    icon.paste(colours, (0, 0), tile)

    pen = ImageDraw.Draw(icon)
    for x, y, w, h, colour in SHAPES:
        pen.rounded_rectangle(box(x, y, w, h), radius=min(w, h) / 2 * unit, fill=colour)
    return icon.resize((size, size), Image.LANCZOS)


def main() -> None:
    target = ROOT / "build"
    target.mkdir(exist_ok=True)
    mac = draw()
    mac.save(target / "icon.png")
    mac.save(target / "icon.icns")
    # Every size is drawn on its own, which is sharper than shrinking the largest one.
    windows = [draw(size, WINDOWS_MARGIN) for size in ICO_SIZES]
    for file in (target / "icon.ico", ICO_FILE):
        windows[-1].save(file, sizes=[(s, s) for s in ICO_SIZES], append_images=windows[:-1])
    SVG_FILE.write_text(svg(), encoding="utf-8", newline="\n")
    print(f"Icons written to {target} and {SVG_FILE.parent}")


if __name__ == "__main__":
    main()
