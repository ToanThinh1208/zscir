"""Two separate caption and text-only edit turns for adapted CIReVL (R2)."""

from zscir.schema import parse_caption


def compose(generate, image, instruction):
    caption = parse_caption(generate("caption", [image]))
    edited = parse_caption(generate("edit", [], caption=caption, instruction=instruction))
    return caption, edited
