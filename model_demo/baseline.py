"""Symbolic baseline (Eva): a hand-written parser + rule-based renderer.

It reads "<color> <shape> <vertical> <horizontal>" (or the position first) joined by "and",
and draws each shape in its quadrant. Perfect on the known vocabulary, but rigid:
any word it does not know (synonym, typo, new shape) makes it fail.
"""
import numpy as np
from PIL import Image, ImageDraw

COLORS = {"red": (220, 40, 40), "green": (40, 170, 60), "blue": (40, 80, 220), "yellow": (235, 200, 30)}
SHAPES = ["circle", "square", "triangle"]
QUADS = {("top", "left"): (16, 16), ("top", "right"): (48, 16),
         ("bottom", "left"): (16, 48), ("bottom", "right"): (48, 48)}


def parse(text):
    """'red circle top left and blue square bottom right' -> [('red','circle',('top','left')), ...]
    Returns None if a part cannot be parsed (the rules have no answer)."""
    objects = []
    for part in text.lower().replace(",", " ").split(" and "):
        words = part.split()
        color = [w for w in words if w in COLORS]
        shape = [w for w in words if w in SHAPES]
        vert = [w for w in words if w in ("top", "bottom")]
        hor = [w for w in words if w in ("left", "right")]
        if len(words) != 4 or not (len(color) == len(shape) == len(vert) == len(hor) == 1):
            return None
        objects.append((color[0], shape[0], (vert[0], hor[0])))
    return objects


def render(text, size=16):
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    objs = parse(text)
    if objs is None:
        return np.array(img)                       # rule failure -> blank image
    d = ImageDraw.Draw(img)
    r = size // 2
    for color, shape, quad in objs:
        cx, cy = QUADS[quad]
        c = COLORS[color]
        if shape == "circle":
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c)
        elif shape == "square":
            d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=c)
        else:
            d.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=c)
    return np.array(img)


def generate_symbolic(texts):
    return np.stack([render(t) for t in texts]).astype(np.uint8)
