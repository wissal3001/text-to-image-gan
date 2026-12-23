"""Runs every test scenario on 4 systems and writes the results table (Eva).

    python evaluate.py   -> figures/results.csv, figures/results.md, figures/results_chart.png

Systems: real images (sanity check of the judge), symbolic baseline, cGAN + attention, cGAN without attention.
Metrics (judged by the evaluator CNN):
  - image accuracy  : all 4 quadrants right (color AND shape AND empty where nothing is asked)
  - color accuracy  : share of objects with the right color at the right place
  - shape accuracy  : share of objects with the right shape at the right place
"""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import importlib.util
import os
import sys
from baseline import generate_symbolic
from wissal_gan import generate, generate_no_attn

# One judge for the whole project: the evaluator of ../data_evaluation (same numbers as run_tests.py)
_JUDGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_evaluation")
sys.path.insert(0, _JUDGE)                                 # evaluator.py imports shapes_data.py from there
_spec = importlib.util.spec_from_file_location("judge", os.path.join(_JUDGE, "evaluator.py"))
judge = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(judge)
_net = judge.load(os.path.join(_JUDGE, "evaluator.pt"))


def predict(imgs):
    return judge.predict(_net, imgs)


SPLITS = {"test_seen_1obj": "1 object", "test_seen_2obj": "2 objects",
          "test_unseen_combo": "Unseen combinations", "test_reordered_objects": "Reordered objects",
          "test_position_first": "Position first", "test_ood_3obj": "3 objects (never seen)"}
SYSTEMS = {"Real images": None, "Symbolic baseline": "sym", "cGAN + attention": generate,
           "cGAN (no attention)": generate_no_attn}

z = np.load("shapes_dataset.npz")

# extra robustness test: same 1-object scenes, phrased with words the models never saw
# ("a red circle in the top left"). The symbolic parser cannot handle them; the GAN maps them to <unk>.
SPLITS["extra_words"] = "Extra words (a ... in the ...)"
_t = [str(t).split() for t in z["test_seen_1obj/texts"]]
EXTRA_TEXTS = np.array([f"a {w[0]} {w[1]} in the {w[2]} {w[3]}" for w in _t])


def load(split):
    if split == "extra_words":
        return (EXTRA_TEXTS, None, z["test_seen_1obj/images"],
                z["test_seen_1obj/colors"], z["test_seen_1obj/shapes"])
    return (z[f"{split}/texts"], z[f"{split}/tokens"], z[f"{split}/images"],
            z[f"{split}/colors"], z[f"{split}/shapes"])


rows = []
for split, label in SPLITS.items():
    texts, tokens, real_imgs, C, S = load(split)
    obj = C > 0
    for name, fn in SYSTEMS.items():
        if fn is None:
            imgs = real_imgs
        elif fn == "sym":
            imgs = generate_symbolic(texts)
        else:
            imgs = fn(texts, tokens)
        c, s = predict(imgs)
        rows.append({"test": label, "system": name,
                     "image_acc": 100 * ((c == C) & (s == S)).all(1).mean(),
                     "color_acc": 100 * (c == C)[obj].mean(),
                     "shape_acc": 100 * (s == S)[obj].mean()})
        print(f"{label:24s} {name:20s} image {rows[-1]['image_acc']:5.1f}%  "
              f"color {rows[-1]['color_acc']:5.1f}%  shape {rows[-1]['shape_acc']:5.1f}%", flush=True)

with open("figures/results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)

# markdown table: image accuracy per test x system
names = list(SYSTEMS)
md = ["| Test | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
for label in SPLITS.values():
    vals = [next(r for r in rows if r["test"] == label and r["system"] == n)["image_acc"] for n in names]
    md.append(f"| {label} | " + " | ".join(f"{v:.1f}%" for v in vals) + " |")
open("figures/results.md", "w").write("Image accuracy (all quadrants correct), judged by the evaluator CNN\n\n" + "\n".join(md) + "\n")

# grouped bar chart: the two GANs (+ symbolic) per test
labels = list(SPLITS.values())
x = np.arange(len(labels)); wdt = 0.27
plt.figure(figsize=(11.5, 4.2))
for k, (n, col) in enumerate([("Symbolic baseline", "#9e9e9e"), ("cGAN (no attention)", "#e39b5b"),
                              ("cGAN + attention", "#3b6fb6")]):
    v = [next(r for r in rows if r["test"] == l and r["system"] == n)["image_acc"] for l in labels]
    bars = plt.bar(x + (k - 1) * wdt, v, wdt, label=n, color=col)
    plt.bar_label(bars, fmt="%.0f", fontsize=7)
plt.xticks(x, [l.replace(" (", "\n(") for l in labels], fontsize=8); plt.ylabel("images fully correct (%)"); plt.ylim(0, 125)
plt.title("Accuracy per test scenario"); plt.legend(fontsize=8, loc="upper center", ncol=3)
plt.tight_layout(); plt.savefig("figures/results_chart.png", dpi=150)
print(open("figures/results.md").read())
