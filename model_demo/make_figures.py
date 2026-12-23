"""Figures for the slides.

    python make_figures.py    -> figures/comparison.png, figures/attention_1..3.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wissal_gan import generate, generate_no_attn, attention_maps
from app import attention_figure

os.makedirs("figures", exist_ok=True)
z = np.load("shapes_dataset.npz")

# ---------- 1. side-by-side comparison ----------
prompts = ["red circle top left", "yellow square bottom right",
           "red triangle top left",                                   # unseen combination
           "blue circle top right and green triangle bottom left",
           "green square top left and red circle bottom right",       # unseen combination
           "bottom left yellow triangle"]
a, b = generate(prompts), generate_no_attn(prompts)
fig, ax = plt.subplots(2, len(prompts), figsize=(2.3 * len(prompts), 5))
for i, p in enumerate(prompts):
    ax[0, i].imshow(a[i]); ax[1, i].imshow(b[i])
    ax[0, i].set_title(p.replace(" and ", "\nand "), fontsize=8)
    for r in range(2):
        ax[r, i].set_xticks([]); ax[r, i].set_yticks([])
ax[0, 0].set_ylabel("with attention", fontsize=10); ax[1, 0].set_ylabel("without attention", fontsize=10)
plt.tight_layout(); plt.savefig("figures/comparison.png", dpi=150); plt.close()

# ---------- 2. attention maps ----------
for k, p in enumerate(["red triangle top left", "blue circle top right and green triangle bottom left",
                       "bottom left yellow triangle"]):
    f = attention_figure(p, generate([p])[0], attention_maps([p])[0])
    f.savefig(f"figures/attention_{k + 1}.png", dpi=150); plt.close(f)
