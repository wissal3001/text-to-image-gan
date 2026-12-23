"""Draws the architecture diagram for the slides -> figures/architecture.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(13, 6.2))
ax.set_xlim(0, 13); ax.set_ylim(0, 6.2); ax.axis("off")

def box(x, y, w, h, title, sub="", color="#e8eef7", edge="#3b5b8c", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec=edge, lw=2.2 if bold else 1.3))
    ax.text(x + w / 2, y + h / 2 + (0.14 if sub else 0), title, ha="center", va="center",
            fontsize=10.5, weight="bold")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.2, sub, ha="center", va="center", fontsize=8.5, color="#333")

def arrow(x1, y1, x2, y2, text="", dy=0.12):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.3, color="#444"))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, text, ha="center", fontsize=8, color="#555")

ax.text(0.2, 5.85, "Generator", fontsize=13, weight="bold", color="#3b5b8c")
ax.text(9.0, 1.75, "Discriminator", fontsize=13, weight="bold", color="#8c3b3b")

# text side
box(0.2, 4.6, 1.9, 0.8, '"red circle', 'top left"', "#fff", "#888")
box(2.6, 4.6, 2.1, 0.8, "Text encoder", "embedding + 2 Transformer layers")
arrow(2.1, 5.0, 2.6, 5.0)
box(7.0, 5.2, 1.8, 0.6, "Word vectors", "16 x 128", "#fff4e0", "#c08a2c")
box(5.0, 4.2, 1.8, 0.6, "Sentence vector", "128 (mean)", "#fff4e0", "#c08a2c")
arrow(4.7, 5.2, 7.0, 5.5); arrow(4.7, 4.8, 5.0, 4.5)

# generator path
box(0.2, 2.9, 1.3, 0.8, "Noise z", "100")
box(2.1, 2.9, 1.5, 0.8, "FC", "-> 4x4x256")
arrow(1.5, 3.3, 2.1, 3.3)
arrow(5.9, 4.2, 2.85, 3.7, "concat")
box(4.1, 2.9, 1.6, 0.8, "Upsample x2", "8x8 -> 16x16")
arrow(3.6, 3.3, 4.1, 3.3)
box(6.2, 2.9, 2.0, 0.8, "Cross-attention", "Q = pixels, K/V = words", "#e6f4ea", "#2e7d4f", bold=True)
arrow(5.7, 3.3, 6.2, 3.3)
arrow(7.9, 5.2, 7.5, 3.7)
ax.text(7.85, 4.4, "K, V", fontsize=8, color="#555")
box(8.7, 2.9, 1.6, 0.8, "Upsample x2", "32x32 -> 64x64")
arrow(8.2, 3.3, 8.7, 3.3)
box(10.8, 2.9, 1.9, 0.8, "Generated image", "64x64x3 (tanh)", "#fff", "#888")
arrow(10.3, 3.3, 10.8, 3.3)
ax.text(7.2, 2.6, "attention map per word (16x16)", ha="center", fontsize=8, color="#2e7d4f", style="italic")

# discriminator
box(0.2, 0.55, 2.2, 0.95, "Image + text", "real+right / fake / real+wrong", "#fff", "#888")
box(3.0, 0.95, 2.3, 0.75, "4 conv layers", "spectral norm, 64 -> 4", "#f7e8e8", "#8c3b3b")
box(3.0, 0.05, 2.3, 0.7, "Text encoder (own)", "-> sentence vector", "#f7e8e8", "#8c3b3b")
arrow(2.4, 1.2, 3.0, 1.3, "image"); arrow(2.4, 0.8, 3.0, 0.4, "text", dy=-0.25)
box(6.0, 0.5, 2.4, 0.9, "Projection", "realism + <image, text>", "#f7e8e8", "#8c3b3b")
arrow(5.3, 1.3, 6.0, 1.1); arrow(5.3, 0.4, 6.0, 0.75)
box(9.0, 0.5, 1.6, 0.9, "Score", "hinge loss")
arrow(8.4, 0.95, 9.0, 0.95)
ax.plot([11.75, 11.75, 1.3], [2.9, 2.25, 2.25], ls="--", color="#8c3b3b", lw=1.3)
ax.annotate("", (1.3, 1.5), (1.3, 2.25), arrowprops=dict(arrowstyle="-|>", lw=1.3, color="#8c3b3b", ls="--"))
ax.text(6.5, 2.33, "fake image goes to the discriminator", ha="center", fontsize=8, color="#8c3b3b")

ax.text(6.5, 6.0, "Ablation: same network without the cross-attention block (only the sentence vector is used)",
        ha="center", fontsize=9, color="#555", style="italic")
plt.tight_layout()
plt.savefig(__file__.replace("make_architecture.py", "architecture.png"), dpi=160)
