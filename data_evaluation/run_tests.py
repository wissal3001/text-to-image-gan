"""
run_tests.py — Run every test suite on one or several generators and build the results table.
Part: Eva (Data & Evaluation)

A "generator" is any function:   generate(texts: list[str], tokens: np.ndarray) -> uint8 images (N,64,64,3)
Built-in generators:
  * ground_truth : the real rendered images (upper bound / sanity check of the evaluator)
  * random       : random scene, ignores the text (lower bound)
Wissal's GAN plugs in through --gan NAME=module:function (repeat for several models,
e.g. the full model and the ablation without cross-attention).

Optional attention check (--attn module:function): the function returns attention maps
(N, L, H, W) = for every token, its weights over the image grid. For each described object
we measure how much of the attention of its SHAPE word and its COLOR word falls inside the
quadrant where that object must be drawn (chance level = 25%).

Metrics per suite:
  match_acc   : % of images whose whole scene matches the text (main metric)
  object_acc  : % of described objects drawn with correct color AND shape at the correct position
  color_acc / shape_acc : same, color only / shape only
  extra_obj   : % of images with an object in a quadrant the text left empty (hallucination)
  fid_like    : Frechet distance between real and generated images in the evaluator's feature space
                (lower = closer to real; not the official Inception FID)

Usage:
  python run_tests.py --data shapes_dataset.npz --evaluator evaluator.pt
  python run_tests.py --gan full=wissal_gan:generate --gan no_attention=wissal_gan:generate_no_attn \
                      --attn wissal_gan:attention_maps
"""
import argparse, importlib, random
import numpy as np
from scipy import linalg
import evaluator as ev
from shapes_data import (load_dataset, render, ALL_PAIRS, TEST_SUITES)

def fid_like(f1, f2):
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)
    if isinstance(covmean, tuple): covmean = covmean[0]
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean.real))

def score(model, gen_images, split, real_feats):
    pc, ps = ev.predict(model, gen_images)
    C, S = split["colors"], split["shapes"]
    described = C > 0
    color_ok, shape_ok = pc == C, ps == S
    return dict(
        match_acc=float((color_ok & shape_ok).all(1).mean()),
        object_acc=float((color_ok & shape_ok)[described].mean()),
        color_acc=float(color_ok[described].mean()),
        shape_acc=float(shape_ok[described].mean()),
        extra_obj=float(((pc > 0) & ~described).any(1).mean()),
        fid_like=fid_like(real_feats, ev.embed(model, gen_images)),
    )

# --------------------------------------------------------------------------- built-in generators
def gen_ground_truth(split):
    return split["images"]

def gen_random(split, seed=0):
    rng = random.Random(seed)
    out = []
    for _ in split["texts"]:
        k = rng.choice([1, 2])
        out.append(render([(*rng.choice(ALL_PAIRS), q) for q in rng.sample(range(4), k)], rng))
    return np.stack(out)

def load_fn(target):
    mod, fn = target.split(":")
    return getattr(importlib.import_module(mod), fn)

def attention_scores(attn_fn, split):
    """Share of each word's attention that falls in its object's quadrant (chance = 0.25)."""
    from shapes_data import COLOR_NAMES, SHAPES, QUADS
    maps = np.asarray(attn_fn(list(split["texts"]), split["tokens"]), dtype=np.float64)
    shape_hits, color_hits = [], []
    for n, text in enumerate(split["texts"]):
        offset = 0
        for phrase in text.split(" and "):            # one object per phrase, any word order
            pw = phrase.split()
            vi = next(k for k, w in enumerate(pw) if w in ("top", "bottom"))
            q = QUADS.index((pw[vi], pw[vi + 1]))
            H, W = maps.shape[2:]; r, c = divmod(q, 2)
            for k, w in enumerate(pw):
                if w in SHAPES or w in COLOR_NAMES:
                    m = maps[n, offset + k]; m = m / (m.sum() + 1e-12)
                    share = m[r * H // 2:(r + 1) * H // 2, c * W // 2:(c + 1) * W // 2].sum()
                    (shape_hits if w in SHAPES else color_hits).append(share)
            offset += len(pw) + 1                    # +1 for the word "and"
    return dict(attn_shape_word=float(np.mean(shape_hits)), attn_color_word=float(np.mean(color_hits)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/shapes_dataset.npz")
    ap.add_argument("--evaluator", default="evaluator.pt")
    ap.add_argument("--gan", action="append", default=[], help="NAME=module:function (repeatable)")
    ap.add_argument("--attn", default=None, help="module:function returning attention maps (N,L,H,W)")
    ap.add_argument("--out", default="results.csv")
    a = ap.parse_args()

    data = load_dataset(a.data)
    model = ev.load(a.evaluator)
    gens = {"ground_truth": None, "random": None}
    for spec in a.gan:
        name, target = spec.split("=") if "=" in spec else ("gan", spec)
        gens[name] = load_fn(target)

    rows, samples = [], {}
    for suite in TEST_SUITES:
        split = data[f"test_{suite}"]
        real_feats = ev.embed(model, split["images"])
        for name, fn in gens.items():
            if name == "ground_truth":
                imgs = gen_ground_truth(split)
            elif name == "random":
                imgs = gen_random(split)
            else:
                imgs = np.asarray(fn(list(split["texts"]), split["tokens"]), dtype=np.uint8)
            r = dict(suite=suite, generator=name, **score(model, imgs, split, real_feats))
            rows.append(r)
            samples[(suite, name)] = imgs[:4]
            print(f"{suite:18s} {name:13s} match={r['match_acc']:.3f} obj={r['object_acc']:.3f} "
                  f"extra={r['extra_obj']:.3f} fid_like={r['fid_like']:.2f}")

    if a.attn:
        afn = load_fn(a.attn)
        arows = [dict(suite=s_, **attention_scores(afn, data[f"test_{s_}"])) for s_ in TEST_SUITES]
        import pandas as pd
        adf = pd.DataFrame(arows); adf.to_csv(a.out.replace(".csv", "_attention.csv"), index=False)
        print("\nATTENTION IN THE RIGHT QUADRANT (chance = 0.25)\n", adf.round(3))

    import pandas as pd
    df = pd.DataFrame(rows); df.to_csv(a.out, index=False)
    pivot = df.pivot(index="suite", columns="generator", values="match_acc").loc[list(TEST_SUITES)]
    print("\nMATCH ACCURACY (main table for the slides)\n", (pivot * 100).round(1))
    pivot.to_csv(a.out.replace(".csv", "_match_table.csv"))
    plot_results(pivot, samples, data, list(gens))

def plot_results(pivot, samples, data, gens):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ax = (pivot * 100).plot.bar(figsize=(10, 4.5), width=0.8)
    ax.set_ylabel("Match accuracy (%)"); ax.set_xlabel(""); ax.set_ylim(0, 105)
    ax.set_title("Text-image match accuracy per test scenario")
    plt.xticks(rotation=20, ha="right"); plt.tight_layout(); plt.savefig("results_bar.png", dpi=150); plt.close()

    suites = list(pivot.index)
    fig, axes = plt.subplots(len(suites), len(gens), figsize=(2.4 * len(gens), 2.6 * len(suites)))
    for i, s in enumerate(suites):
        for j, g in enumerate(gens):
            a = axes[i, j]; a.imshow(samples[(s, g)][0]); a.set_xticks([]); a.set_yticks([])
            if i == 0: a.set_title(g, fontsize=10)
            if j == 0: a.set_ylabel(s, fontsize=8)
        axes[i, 0].set_xlabel(data[f"test_{s}"]["texts"][0].replace(" and ", "\n"), fontsize=7)
    plt.tight_layout(); plt.savefig("results_samples.png", dpi=130); plt.close()
    print("saved results_bar.png, results_samples.png")

if __name__ == "__main__":
    main()
