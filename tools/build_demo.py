"""Render the four original schematic mouse poses and their landmark coordinates."""

import json
from pathlib import Path

from PIL import Image, ImageDraw

DEMO = Path(__file__).resolve().parents[1] / "src" / "keypoint_draft" / "demo"
SCALE = 8  # Drawing coordinates use the original 256 by 144 grid.
WIDTH, HEIGHT = 256 * SCALE, 144 * SCALE
AA = 2


def pixel(value):
    """Map a drawing-grid pixel center to a frame pixel center."""
    return (value + 0.5) * SCALE - 0.5


def render(shift, flipped):
    image = Image.new("RGB", (WIDTH * AA, HEIGHT * AA), "#eae7db")
    draw = ImageDraw.Draw(image)

    def coords(values):
        return tuple(round((pixel(v) + 0.5) * AA - 0.5) for v in values)

    def shape(color, start, *curves):
        outline = ImageDraw.Outline()
        outline.move(*coords(start))
        for curve in curves:
            outline.curve(*coords(curve))
        draw.shape(outline, fill=color)

    def ellipse(bounds, color):
        draw.ellipse(coords(bounds), fill=color)

    # The tail narrows to its labeled tip. Draw it behind the haunch.
    shape("#a4807c", (181, 75.5),
          (202, 75, 213, 96 + shift, 233, 91 + shift),
          (218, 99 + shift, 200, 82, 181, 79.5))
    # Far ear and feet, visible beyond the outline of the near side.
    shape("#907f76", (79, 53), (72, 44, 76, 38, 81, 41), (85, 43, 86, 47, 87, 51))
    shape("#b3988b", (83, 84), (83, 90, 80, 92, 75, 94),
          (77, 96, 86, 95, 90, 92), (92, 89, 92, 87, 93, 83))
    shape("#a88d81", (153, 98), (150, 103, 145, 106, 138, 106),
          (136, 108, 151, 109, 158, 105), (162, 102, 165, 99, 166, 96))
    # A continuous contour from the muzzle, over the back, and under the belly.
    shape("#82736b", (47, 72),
          (48, 68, 56, 62, 64, 57), (72, 51, 80, 49, 90, 48),
          (112, 42, 134, 40, 152, 46), (172, 51, 183, 64, 183, 77),
          (184, 91, 171, 101, 152, 104), (131, 108, 109, 103, 96, 94),
          (89, 88, 83, 86, 76, 85), (63, 84, 53, 77, 48, 74),
          (47.5, 74, 47, 73, 47, 72))
    # Pinna, eye, muzzle and whiskers make the head legible when magnified.
    shape("#9e857a", (80, 56), (75, 51, 75, 43, 81, 42),
          (87, 40, 93, 46, 91, 51), (90, 54, 87, 56, 84, 57))
    shape("#bd9c8f", (81, 54), (78, 50, 79, 45, 83, 45),
          (87, 44, 89, 47, 88, 50), (87, 53, 84, 54, 81, 54))
    ellipse((62, 61.2, 66.6, 65.7), "#292725")
    ellipse((63, 62, 64, 63), "#e7dcd0")
    for whisker in ((53, 72.4, 39, 68.7), (53, 73.1, 37, 72), (53, 74, 40, 76.8)):
        draw.line(coords(whisker), fill="#a69b90", width=round(0.22 * SCALE * AA))
    shape("#ba8984", (46, 72), (46.6, 70.5, 48.5, 70.3, 49.2, 71.3),
          (49.8, 72.8, 48.8, 74.3, 47.9, 74.4), (46.8, 74.3, 46, 73, 46, 72))
    image = image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flipped else image


def main():
    records = []
    for index, (shift, flipped) in enumerate(((0, False), (12, False), (0, True), (-8, True)), 1):
        filename = f"mouse-{index}.png"
        render(shift, flipped).save(DEMO / "frames" / filename, optimize=True)
        points = {}
        for name, x, y in (("nose", 46, 72), ("tail_base", 183, 77), ("tail_tip", 233, 91 + shift)):
            x_pixel = WIDTH - 1 - pixel(x) if flipped else pixel(x)
            points[name] = {"x": x_pixel, "y": pixel(y), "valid": True, "visibility": "visible"}
        records.append({"image": filename, "width": WIDTH, "height": HEIGHT,
                        "instances": [{"id": "animal_1", "keypoints": points}]})
    (DEMO / "reference.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
