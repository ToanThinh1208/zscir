"""Build numbered candidate contact-sheet grids for listwise VLM reranking."""

from __future__ import annotations

import math

from PIL import Image, ImageDraw, ImageFont, ImageOps


def _grid_dims(n: int) -> tuple[int, int]:
    if n <= 2:
        return n, 1
    if n <= 4:
        return 2, 2
    if n <= 6:
        return 3, 2
    if n <= 9:
        return 3, 3
    if n <= 12:
        return 4, 3
    cols = math.ceil(math.sqrt(n))
    return cols, math.ceil(n / cols)


def _load_font():
    try:
        return ImageFont.load_default(size=22)
    except TypeError:
        return ImageFont.load_default()


def build_candidate_grid(
    images: list[Image.Image], *, cell_size: int = 224, pad: int = 6
) -> Image.Image:
    """Arrange candidate images into a numbered RGB grid (1..N in top-left of each tile)."""
    if not images:
        raise ValueError("Expected at least one candidate image for grid montage")
    if cell_size < 16 or pad < 0:
        raise ValueError("Invalid grid cell_size or pad")
    cols, rows = _grid_dims(len(images))
    width = cols * cell_size + (cols + 1) * pad
    height = rows * cell_size + (rows + 1) * pad
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = _load_font()
    for idx, im in enumerate(images):
        r, c = divmod(idx, cols)
        x0 = pad + c * (cell_size + pad)
        y0 = pad + r * (cell_size + pad)
        tile = ImageOps.pad(im.convert("RGB"), (cell_size, cell_size), color=(240, 240, 240))
        canvas.paste(tile, (x0, y0))
        draw.rectangle(
            (x0 + 4, y0 + 4, x0 + 42, y0 + 36),
            fill=(0, 0, 0),
            outline=(255, 255, 255),
            width=2,
        )
        draw.text((x0 + 11, y0 + 7), str(idx + 1), fill=(255, 255, 255), font=font)
    return canvas
