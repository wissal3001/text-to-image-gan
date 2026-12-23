"""
evaluator.py — "Judge" network: does a generated image match its text?
Part: Eva (Data & Evaluation)

A small CNN predicts, for each of the 4 quadrants, the color (empty/red/green/blue/yellow)
and the shape (empty/circle/square/triangle). An image MATCHES its text when the predicted
scene equals the scene described by the text.

Important design choice: the evaluator is trained on freshly rendered images covering ALL
12 color-shape pairs (including the pairs hidden from the GAN) and 0-4 objects, with
noise/blur augmentation so that it stays reliable on imperfect GAN outputs.
It is a measuring instrument, not the model being tested.

Usage:
  python evaluator.py --n 20000 --epochs 3   (~1 min on Colab GPU, ~10 min on CPU) --out evaluator.pt
"""
import argparse, random
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from shapes_data import render, scene_to_labels, ALL_PAIRS, IMG

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Evaluator(nn.Module):
    def __init__(self):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128))  # 64 -> 8
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(128 * 8 * 8, 256), nn.ReLU(), nn.Dropout(0.2))
        self.color_head = nn.Linear(256, 4 * 5)   # 4 quadrants x 5 classes
        self.shape_head = nn.Linear(256, 4 * 4)   # 4 quadrants x 4 classes

    def embed(self, x):                     # 256-d features (used for the FID-like score)
        return self.fc(self.features(x))

    def forward(self, x):
        h = self.embed(x)
        return self.color_head(h).view(-1, 4, 5), self.shape_head(h).view(-1, 4, 4)

def to_tensor(images):
    """uint8 (N,64,64,3) -> float tensor (N,3,64,64) in [-1,1] (same range as a tanh GAN)."""
    x = torch.as_tensor(np.asarray(images)).float().permute(0, 3, 1, 2)
    return x / 127.5 - 1.0

def augment(x):
    """Make the judge robust to GAN-like artifacts: noise, blur, brightness shift."""
    n = x.shape[0]
    x = x + torch.randn_like(x) * torch.rand(n, 1, 1, 1) * 0.25
    blur = torch.rand(n) < 0.3
    if blur.any():
        k = torch.ones(3, 1, 3, 3) / 9
        x[blur] = F.conv2d(F.pad(x[blur], (1, 1, 1, 1), mode="replicate"), k, groups=3)
    x = x + (torch.rand(n, 1, 1, 1) - 0.5) * 0.3
    return x.clamp(-1, 1)

def make_training_data(n, seed=0):
    rng = random.Random(seed)
    imgs, cols, shps = [], [], []
    for _ in range(n):
        k = rng.choice([0, 1, 1, 2, 2, 3, 4])
        quads = rng.sample(range(4), k)
        scene = [(*rng.choice(ALL_PAIRS), q) for q in quads]
        c, s = scene_to_labels(scene)
        imgs.append(render(scene, rng)); cols.append(c); shps.append(s)
    return np.stack(imgs), np.stack(cols), np.stack(shps)

def train(n=20000, epochs=3, bs=128, lr=2e-3, out="evaluator.pt", seed=0):
    torch.manual_seed(seed)
    X, C, S = make_training_data(n, seed)
    Xv, Cv, Sv = make_training_data(2000, seed + 1)
    X, C, S = to_tensor(X), torch.as_tensor(C), torch.as_tensor(S)
    model = Evaluator().to(DEV)
    print('device:', DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * ((n + bs - 1) // bs))
    history = []
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n); tot = 0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            pc, ps = model(augment(X[idx].clone()).to(DEV))
            loss = F.cross_entropy(pc.reshape(-1, 5), C[idx].reshape(-1).to(DEV)) + \
                   F.cross_entropy(ps.reshape(-1, 4), S[idx].reshape(-1).to(DEV))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(idx)
        acc = scene_accuracy(model, Xv, Cv, Sv)
        history.append(dict(epoch=ep + 1, loss=tot / n, val_scene_acc=acc))
        print(f"epoch {ep+1}: loss={tot/n:.4f}  val scene accuracy={acc:.4f}")
    model.eval(); torch.save(model.state_dict(), out)
    return model, history

@torch.no_grad()
def predict(model, images, bs=256):
    model.eval(); pcs, pss = [], []
    for i in range(0, len(images), bs):
        pc, ps = model(to_tensor(images[i:i + bs]).to(DEV))
        pcs.append(pc.argmax(-1).cpu()); pss.append(ps.argmax(-1).cpu())
    return torch.cat(pcs).numpy(), torch.cat(pss).numpy()

@torch.no_grad()
def embed(model, images, bs=256):
    model.eval()
    return torch.cat([model.embed(to_tensor(images[i:i + bs]).to(DEV)).cpu() for i in range(0, len(images), bs)]).numpy()

def scene_accuracy(model, images, colors, shapes):
    pc, ps = predict(model, images)
    return float(((pc == np.asarray(colors)) & (ps == np.asarray(shapes))).all(1).mean())

def load(path="evaluator.pt"):
    m = Evaluator().to(DEV); m.load_state_dict(torch.load(path, map_location=DEV)); m.eval()
    return m

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--out", default="evaluator.pt")
    a = ap.parse_args()
    _, hist = train(a.n, a.epochs, out=a.out)
    import json; json.dump(hist, open(a.out.replace(".pt", "_history.json"), "w"), indent=2)
