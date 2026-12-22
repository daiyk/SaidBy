"""Draw the app icon and save it as build/icon.png, .icns and .ico."""

from pathlib import Path

from PIL import Image, ImageDraw

SIZE = 1024
BARS = [0.30, 0.56, 0.86, 0.48, 0.22]  # heights of the waveform bars


def draw() -> Image.Image:
    scale = 4  # draw large, shrink for smooth edges
    side = SIZE * scale
    gradient = Image.new("RGB", (side, side))
    pixels = gradient.load()
    start, end = (91, 107, 255), (154, 92, 245)
    for y in range(side):
        for x in range(0, side):
            t = (x + y) / (2 * side)
            pixels[x, y] = tuple(round(a + (b - a) * t) for a, b in zip(start, end))

    margin = int(side * 0.09)  # macOS icons leave a little air around the shape
    mask = Image.new("L", (side, side), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (margin, margin, side - margin, side - margin), radius=int(side * 0.19), fill=255
    )
    icon = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    icon.paste(gradient, (0, 0), mask)

    pen = ImageDraw.Draw(icon)
    width = int(side * 0.062)
    gap = int(side * 0.058)
    total = len(BARS) * width + (len(BARS) - 1) * gap
    left = (side - total) // 2
    for index, height in enumerate(BARS):
        bar = int(side * 0.52 * height)
        x = left + index * (width + gap)
        pen.rounded_rectangle(
            (x, side // 2 - bar // 2, x + width, side // 2 + bar // 2),
            radius=width // 2,
            fill="white",
        )
    return icon.resize((SIZE, SIZE), Image.LANCZOS)


def main() -> None:
    target = Path(__file__).resolve().parent.parent / "build"
    target.mkdir(exist_ok=True)
    icon = draw()
    icon.save(target / "icon.png")
    icon.save(target / "icon.icns")
    icon.save(target / "icon.ico", sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
    print(f"Icons written to {target}")


if __name__ == "__main__":
    main()
