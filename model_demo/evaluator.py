"""Evaluator classifier (Eva): a CNN trained on REAL images that predicts, for each of the
4 quadrants, the color (empty/red/green/blue/yellow) and the shape (empty/circle/square/triangle).
It is used as a judge: a generated image is correct if all 4 quadrants match the text.

    python evaluator.py      -> trains, saves runs/evaluator.pt, prints accuracy on real test images
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs/evaluator.pt")


class Evaluator(nn.Module):
    def __init__(self):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True), nn.MaxPool2d(2))
        self.conv = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 128))   # 64 -> 4
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128 * 16, 256), nn.ReLU(True), nn.Dropout(0.2),
                                  nn.Linear(256, 4 * (5 + 4)))

    def forward(self, x):                        # x: uint8 (N,64,64,3) -> color logits (N,4,5), shape logits (N,4,4)
        h = self.head(self.conv(x))
        h = h.view(-1, 4, 9)
        return h[..., :5], h[..., 5:]


def random_drawings(n, rng):
    """Extra training images drawn by rules, covering ALL color x shape combinations (also the ones
    held out of the GAN's training set), with random size and position jitter. No test images are used."""
    from PIL import Image, ImageDraw
    from baseline import COLORS, SHAPES
    cols = list(COLORS.values())
    imgs = np.full((n, 64, 64, 3), 255, np.uint8); C = np.zeros((n, 4), np.int64); S = np.zeros((n, 4), np.int64)
    for i in range(n):
        img = Image.new("RGB", (64, 64), (255, 255, 255)); d = ImageDraw.Draw(img)
        for q in rng.choice(4, rng.integers(1, 4), replace=False):
            c, s, r = rng.integers(4), rng.integers(3), rng.integers(6, 11)
            cx = 16 + 32 * (q % 2) + rng.integers(-5, 6); cy = 16 + 32 * (q // 2) + rng.integers(-5, 6)
            if s == 0: d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=cols[c])
            elif s == 1: d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=cols[c])
            else: d.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=cols[c])
            C[i, q], S[i, q] = c + 1, s + 1
        imgs[i] = np.array(img)
    return imgs, C, S


def to_tensor(imgs):
    return torch.from_numpy(np.ascontiguousarray(imgs)).permute(0, 3, 1, 2).float() / 127.5 - 1


_model = None


def predict(imgs):
    """imgs: uint8 (N,64,64,3) -> (colors (N,4), shapes (N,4)) as ints, same coding as the dataset."""
    global _model
    if _model is None:
        _model = Evaluator(); _model.load_state_dict(torch.load(PATH, map_location="cpu")); _model.eval()
    cs, ss = [], []
    with torch.no_grad():
        for i in range(0, len(imgs), 500):
            c, s = _model(to_tensor(imgs[i:i + 500]))
            cs.append(c.argmax(-1).numpy()); ss.append(s.argmax(-1).numpy())
    return np.concatenate(cs), np.concatenate(ss)


if __name__ == "__main__":
    torch.manual_seed(0)
    z = np.load("shapes_dataset.npz")
    Xd, Cd, Sd = random_drawings(20000, np.random.default_rng(0))
    X = np.concatenate([z["train/images"], Xd])
    C = torch.from_numpy(np.concatenate([z["train/colors"], Cd]))
    S = torch.from_numpy(np.concatenate([z["train/shapes"], Sd]))
    m = Evaluator(); opt = torch.optim.Adam(m.parameters(), 1e-3)
    for epoch in range(2):
        perm = torch.randperm(len(X))
        for b in range(0, len(X), 128):
            idx = perm[b:b + 128].numpy()
            # light noise so the judge is robust to the small artefacts of generated images
            x = to_tensor(X[idx]); x = x + 0.05 * torch.randn_like(x)
            c, s = m(x)
            loss = F.cross_entropy(c.reshape(-1, 5), C[idx].reshape(-1)) + F.cross_entropy(s.reshape(-1, 4), S[idx].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"epoch {epoch + 1}  loss {loss.item():.4f}", flush=True)
    os.makedirs("runs", exist_ok=True)
    torch.save(m.state_dict(), PATH)
    _model = None
    for split in ["val", "test_seen_2obj", "test_unseen_combo", "test_ood_3obj"]:
        c, s = predict(z[f"{split}/images"])
        ok = ((c == z[f"{split}/colors"]) & (s == z[f"{split}/shapes"])).all(1).mean()
        print(f"evaluator on real {split}: {ok * 100:.1f}% images fully correct")
