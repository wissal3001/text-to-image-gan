"""Demo: type a sentence -> generated image (with and without attention) + one attention map per word.

    pip install gradio
    python app.py          # in Colab, share=True gives a public link
"""
import numpy as np
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wissal_gan import generate, generate_no_attn, attention_maps, tokenize, _load

EXAMPLES = ["red circle top left",
            "blue square bottom right",
            "red triangle top left",                             # never seen in training
            "green square top right and yellow circle bottom left",
            "bottom left blue triangle"]


def big(img, s=4):
    return np.kron(img, np.ones((s, s, 1), dtype=np.uint8))       # 64 -> 256, sharp pixels


def attention_figure(text, img, maps):
    words = text.lower().replace(",", " ").split()
    n = len(words)
    fig, ax = plt.subplots(1, n, figsize=(2.1 * n, 2.4))
    ax = np.atleast_1d(ax)
    for i, w in enumerate(words):
        ax[i].imshow(img)
        ax[i].imshow(maps[i], cmap="jet", alpha=0.5, extent=(0, 64, 64, 0), interpolation="bilinear")
        ax[i].set_title(w, fontsize=12); ax[i].axis("off")
    fig.suptitle("Where each word is used in the image", fontsize=11)
    plt.tight_layout()
    return fig


def run(text):
    if not text.strip():
        return None, None, None, ""
    _, vocab, _ = _load("attn")
    unknown = [w for w in text.lower().replace(",", " ").split() if w not in vocab]
    img = generate([text])[0]
    img_na = generate_no_attn([text])[0]
    maps = attention_maps([text])[0]
    note = f"Unknown words (treated as <unk>): {', '.join(unknown)}" if unknown else ""
    return big(img), big(img_na), attention_figure(text, img, maps), note


with gr.Blocks(title="Text to shapes") as demo:
    gr.Markdown("## Text → image with a conditional GAN + cross-attention")
    txt = gr.Textbox(label="Description", value=EXAMPLES[0])
    btn = gr.Button("Generate")
    with gr.Row():
        out1 = gr.Image(label="cGAN + cross-attention")
        out2 = gr.Image(label="cGAN without attention (ablation)")
    att = gr.Plot(label="Attention maps")
    note = gr.Markdown()
    gr.Examples(EXAMPLES, txt)
    btn.click(run, txt, [out1, out2, att, note])
    txt.submit(run, txt, [out1, out2, att, note])

if __name__ == "__main__":
    demo.launch(share=True)
