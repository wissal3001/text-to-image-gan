"""
shapes_data.py — Dataset for "Text-to-Image Generation of Simple Shapes"
Part: Eva (Data & Evaluation)

Contains:
  * the world definition (colors, shapes, 4 positions = image quadrants)
  * the renderer (draws an image from a structured scene)
  * text generation (canonical + "reordered" templates)
  * the tokenizer / vocabulary shared with the GAN
  * the SYMBOLIC BASELINE: rule-based parser + renderer
  * the dataset builder (train / val / all test suites) -> shapes_dataset.npz

Usage:
  python shapes_data.py --n_train 20000 --n_test 500 --out shapes_dataset.npz
"""
import argparse, json, random, re
import numpy as np
from PIL import Image, ImageDraw

# --------------------------------------------------------------------------- world
IMG = 64
COLORS = {"red": (220, 40, 40), "green": (40, 170, 60),
          "blue": (40, 80, 220), "yellow": (235, 200, 30)}
SHAPES = ["circle", "square", "triangle"]
COLOR_NAMES = list(COLORS)
# quadrant index -> (vertical word, horizontal word)
QUADS = [("top", "left"), ("top", "right"), ("bottom", "left"), ("bottom", "right")]

# Color+shape pairs NEVER shown during GAN training (compositional generalization test).
# Each color and each shape still appears in training, only these pairings are hidden.
HELD_OUT = {("red", "triangle"), ("green", "square"), ("blue", "circle"), ("yellow", "square")}
ALL_PAIRS = [(c, s) for c in COLOR_NAMES for s in SHAPES]
SEEN_PAIRS = [p for p in ALL_PAIRS if p not in HELD_OUT]

# A scene = list of objects (color, shape, quadrant). At most one object per quadrant.

# --------------------------------------------------------------------------- renderer
def render(scene, rng=None, jitter=True):
    """Draw a scene on a white 64x64 canvas. Returns uint8 array (64,64,3)."""
    rng = rng or random.Random()
    im = Image.new("RGB", (IMG, IMG), (255, 255, 255))
    d = ImageDraw.Draw(im)
    half = IMG // 2
    for color, shape, q in scene:
        r, c = divmod(q, 2)
        size = rng.randint(14, 20) if jitter else 18
        cx = c * half + half // 2 + (rng.randint(-3, 3) if jitter else 0)
        cy = r * half + half // 2 + (rng.randint(-3, 3) if jitter else 0)
        x0, y0, x1, y1 = cx - size // 2, cy - size // 2, cx + size // 2, cy + size // 2
        col = COLORS[color]
        if shape == "circle":
            d.ellipse([x0, y0, x1, y1], fill=col)
        elif shape == "square":
            d.rectangle([x0, y0, x1, y1], fill=col)
        else:  # triangle
            d.polygon([(cx, y0), (x0, y1), (x1, y1)], fill=col)
    return np.asarray(im, dtype=np.uint8)

# --------------------------------------------------------------------------- labels
def scene_to_labels(scene):
    """Per-quadrant labels: color id (0=empty,1..4) and shape id (0=empty,1..3)."""
    col = np.zeros(4, np.int64); shp = np.zeros(4, np.int64)
    for color, shape, q in scene:
        col[q] = COLOR_NAMES.index(color) + 1
        shp[q] = SHAPES.index(shape) + 1
    return col, shp

# --------------------------------------------------------------------------- text
def obj_phrase(color, shape, q, template="canonical"):
    v, h = QUADS[q]
    if template == "canonical":          # "red circle top left"
        return f"{color} {shape} {v} {h}"
    if template == "position_first":     # "top left red circle"
        return f"{v} {h} {color} {shape}"
    raise ValueError(template)

def scene_to_text(scene, template="canonical", order="reading"):
    objs = sorted(scene, key=lambda o: o[2])          # reading order: TL, TR, BL, BR
    if order == "reversed":
        objs = objs[::-1]
    return " and ".join(obj_phrase(c, s, q, template) for c, s, q in objs)

# --------------------------------------------------------------------------- tokenizer (shared with GAN)
VOCAB = ["<pad>", "<unk>", "and"] + COLOR_NAMES + SHAPES + ["top", "bottom", "left", "right"]
W2I = {w: i for i, w in enumerate(VOCAB)}
MAX_LEN = 16   # 3 objects * 4 words + 2 "and" = 14 tokens

def tokenize(text, max_len=MAX_LEN):
    ids = [W2I.get(w, W2I["<unk>"]) for w in text.lower().split()][:max_len]
    return np.array(ids + [0] * (max_len - len(ids)), np.int64)

# --------------------------------------------------------------------------- SYMBOLIC BASELINE
_C = "|".join(COLOR_NAMES); _S = "|".join(SHAPES)
_OBJ = rf"({_C}) ({_S}) (top|bottom) (left|right)"
_GRAMMAR = re.compile(rf"^{_OBJ}(?: and {_OBJ})*$")
_OBJ_RE = re.compile(_OBJ)

class ParseError(Exception):
    pass

def symbolic_parse(text):
    """Hand-written grammar: OBJ ('and' OBJ)*, OBJ = COLOR SHAPE VERT HORIZ.
    Anything outside this grammar is rejected (that is the point of the baseline)."""
    t = " ".join(text.lower().split())
    if not _GRAMMAR.match(t):
        raise ParseError(f"cannot parse: '{text}'")
    scene = []
    for c, s, v, h in _OBJ_RE.findall(t):
        scene.append((c, s, QUADS.index((v, h))))
    return scene

def symbolic_generate(texts, seed=0):
    """Symbolic baseline generator: parse with rules, then draw with the renderer.
    On parse failure it returns a blank image (no output)."""
    rng = random.Random(seed)
    out, fails = [], 0
    for t in texts:
        try:
            out.append(render(symbolic_parse(t), rng))
        except ParseError:
            out.append(np.full((IMG, IMG, 3), 255, np.uint8)); fails += 1
    return np.stack(out), fails

# --------------------------------------------------------------------------- scene sampling
def sample_scene(rng, n_obj, pairs, must_include=None):
    quads = rng.sample(range(4), n_obj)
    objs = [rng.choice(pairs) for _ in range(n_obj)]
    if must_include:                       # force at least one held-out pair
        objs[rng.randrange(n_obj)] = rng.choice(must_include)
    return [(c, s, q) for (c, s), q in zip(objs, quads)]

def build_split(rng, n, n_obj_choices, pairs, template="canonical", order="reading",
                must_include=None):
    imgs, toks, texts, cols, shps = [], [], [], [], []
    for _ in range(n):
        scene = sample_scene(rng, rng.choice(n_obj_choices), pairs, must_include)
        text = scene_to_text(scene, template, order)
        c, s = scene_to_labels(scene)
        imgs.append(render(scene, rng)); toks.append(tokenize(text)); texts.append(text)
        cols.append(c); shps.append(s)
    return dict(images=np.stack(imgs), tokens=np.stack(toks), texts=np.array(texts),
                colors=np.stack(cols), shapes=np.stack(shps))

# Test suites used in run_tests.py (name -> builder kwargs)
TEST_SUITES = {
    "seen_1obj":         dict(n_obj_choices=[1], pairs=SEEN_PAIRS),
    "seen_2obj":         dict(n_obj_choices=[2], pairs=SEEN_PAIRS),
    "unseen_combo":      dict(n_obj_choices=[1, 2], pairs=SEEN_PAIRS, must_include=sorted(HELD_OUT)),
    "reordered_objects": dict(n_obj_choices=[2], pairs=SEEN_PAIRS, order="reversed"),
    "position_first":    dict(n_obj_choices=[1, 2], pairs=SEEN_PAIRS, template="position_first"),
    "ood_3obj":          dict(n_obj_choices=[3], pairs=SEEN_PAIRS),
}

def build_dataset(n_train=20000, n_val=1000, n_test=500, seed=42):
    rng = random.Random(seed)
    data = {"train": build_split(rng, n_train, [1, 2], SEEN_PAIRS),
            "val": build_split(rng, n_val, [1, 2], SEEN_PAIRS)}
    for name, kw in TEST_SUITES.items():
        data[f"test_{name}"] = build_split(rng, n_test, **kw)
    return data

def save_dataset(data, path):
    flat = {f"{split}/{k}": v for split, d in data.items() for k, v in d.items()}
    np.savez_compressed(path, **flat)
    meta = dict(vocab=VOCAB, max_len=MAX_LEN, colors=COLOR_NAMES, shapes=SHAPES,
                quadrants=[" ".join(q) for q in QUADS], held_out=sorted(HELD_OUT),
                splits={s: len(d["texts"]) for s, d in data.items()})
    with open(path.replace(".npz", "_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta

def load_dataset(path):
    z = np.load(path)
    data = {}
    for key in z.files:
        split, k = key.split("/")
        data.setdefault(split, {})[k] = z[key]
    return data

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=20000)
    ap.add_argument("--n_val", type=int, default=1000)
    ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--out", default="shapes_dataset.npz")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    meta = save_dataset(build_dataset(a.n_train, a.n_val, a.n_test, a.seed), a.out)
    print(json.dumps(meta["splits"], indent=2))
    # quick preview grid
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    d = load_dataset(a.out)["train"]
    fig, ax = plt.subplots(3, 4, figsize=(10, 8.5))
    for i, a_ in enumerate(ax.flat):
        a_.imshow(d["images"][i]); a_.set_title(d["texts"][i].replace(" and ", "\n"), fontsize=8); a_.set_xticks([]); a_.set_yticks([])
    plt.tight_layout(); plt.savefig("dataset_preview.png", dpi=120)
    print("saved dataset_preview.png")
