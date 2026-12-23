"""Interface for Eva's evaluation notebook and for the demo.

    from wissal_gan import generate, generate_no_attn, attention_maps
    imgs = generate(texts, tokens)            # np.uint8 (N, 64, 64, 3), RGB
    imgs = generate_no_attn(texts, tokens)    # same, ablation model
    maps = attention_maps(texts, tokens)      # float (N, 16, 16, 16): token x H x W

`tokens` can be None: the texts are then tokenized with the dataset vocabulary.
Weights are read from runs/attn/G_final.pt and runs/no_attn/G_final.pt
(change WEIGHTS below if you put them elsewhere). z uses a fixed seed: same input -> same image.
"""
import os
import numpy as np
import torch
from models import Generator, Z_DIM

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = {"attn": os.path.join(HERE, "runs/attn/G_final.pt"),
           "no_attn": os.path.join(HERE, "runs/no_attn/G_final.pt")}
SEED = 1234
_dev = "cuda" if torch.cuda.is_available() else "cpu"
_models = {}


def _load(kind):
    if kind not in _models:
        s = torch.load(WEIGHTS[kind], map_location=_dev)
        G = Generator(len(s["vocab"]), s["max_len"], use_attn=s["use_attn"]).to(_dev)
        G.load_state_dict(s["G"]); G.eval()
        _models[kind] = (G, s["vocab"], s["max_len"])
    return _models[kind]


def tokenize(texts, vocab, max_len):
    """'Red circle, top left' -> ids, unknown words -> <unk> (1), padded with 0."""
    idx = {w: i for i, w in enumerate(vocab)}
    out = np.zeros((len(texts), max_len), dtype=np.int64)
    for r, t in enumerate(texts):
        words = t.lower().replace(",", " ").split()[:max_len]
        out[r, :len(words)] = [idx.get(w, 1) for w in words]
    return out


def _run(kind, texts, tokens):
    G, vocab, L = _load(kind)
    if tokens is None:
        tokens = tokenize(texts, vocab, L)
    tok = torch.as_tensor(np.asarray(tokens), dtype=torch.long, device=_dev)
    g = torch.Generator().manual_seed(SEED)
    z = torch.randn(len(tok), Z_DIM, generator=g).to(_dev)
    imgs, maps = [], []
    with torch.no_grad():
        for i in range(0, len(tok), 256):                     # batches of 256
            x = G(z[i:i + 256], tok[i:i + 256])
            imgs.append(((x + 1) * 127.5).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy())
            if G.use_attn:
                maps.append(G.attn.last_attn.cpu().numpy())
    return np.concatenate(imgs), (np.concatenate(maps) if maps else None)


def generate(texts, tokens=None):
    return _run("attn", texts, tokens)[0]


def generate_no_attn(texts, tokens=None):
    return _run("no_attn", texts, tokens)[0]


def attention_maps(texts, tokens=None):
    """Attention of each token over the 16x16 image grid (padding tokens = 0). Each pixel sums to 1 over tokens."""
    return _run("attn", texts, tokens)[1].astype(np.float32)
