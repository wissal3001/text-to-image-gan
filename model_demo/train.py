"""Train the generator.

  python train.py                 # cGAN + cross-attention  -> runs/attn/
  python train.py --no_attn       # ablation, same settings -> runs/no_attn/
  python train.py --plan_b        # plan B: no discriminator, L1 loss (text -> image decoder)

Re-running the same command resumes from the last saved epoch (useful when Colab disconnects).
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from models import Generator, Discriminator, Z_DIM

p = argparse.ArgumentParser()
p.add_argument("--data", default="shapes_dataset.npz")
p.add_argument("--meta", default="shapes_dataset_meta.json")
p.add_argument("--out", default="runs")
p.add_argument("--no_attn", action="store_true")
p.add_argument("--plan_b", action="store_true")
p.add_argument("--epochs", type=int, default=25)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--max_steps", type=int, default=0, help="stop early (quick test only)")
args = p.parse_args()

name = ("planb_" if args.plan_b else "") + ("no_attn" if args.no_attn else "attn")
out = os.path.join(args.out, name)
os.makedirs(out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42); np.random.seed(42)

# ---------- data: train split only ----------
z = np.load(args.data)
meta = json.load(open(args.meta))
V, L = len(meta["vocab"]), meta["max_len"]
X = torch.from_numpy(z["train/images"]).permute(0, 3, 1, 2).contiguous()   # uint8, scaled per batch
T = torch.from_numpy(z["train/tokens"]).long()
N = len(X)

# fixed sentences for the sample grids (include an unseen combination and position-first wording)
fixed = []
for split, idx in [("test_seen_1obj", 0), ("test_seen_1obj", 1), ("test_seen_2obj", 0), ("test_seen_2obj", 1),
                   ("test_unseen_combo", 0), ("test_unseen_combo", 2), ("test_position_first", 2), ("test_ood_3obj", 0)]:
    fixed.append((str(z[f"{split}/texts"][idx]), z[f"{split}/tokens"][idx]))
fixed_tok = torch.tensor(np.stack([t for _, t in fixed])).long().to(dev)
g = torch.Generator().manual_seed(0)
fixed_z = torch.randn(4, Z_DIM, generator=g).to(dev)          # 4 samples per sentence

# ---------- models ----------
G = Generator(V, L, use_attn=not args.no_attn).to(dev)
D = Discriminator(V, L).to(dev)
optG = torch.optim.Adam(G.parameters(), args.lr, betas=(0.5, 0.999))
optD = torch.optim.Adam(D.parameters(), args.lr, betas=(0.5, 0.999))
hist = {"G": [], "D": []}
start = 0
ck = os.path.join(out, "checkpoint.pt")
if os.path.exists(ck):
    s = torch.load(ck, map_location=dev)
    G.load_state_dict(s["G"]); D.load_state_dict(s["D"])
    optG.load_state_dict(s["optG"]); optD.load_state_dict(s["optD"])
    hist, start = s["hist"], s["epoch"]
    print(f"resumed from epoch {start}")


def save_grid(epoch):
    G.eval()
    with torch.no_grad():
        n = len(fixed)
        imgs = G(fixed_z.repeat(n, 1), fixed_tok.repeat_interleave(4, 0))
    G.train()
    imgs = ((imgs + 1) * 127.5).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    fig, ax = plt.subplots(n, 4, figsize=(6, 1.6 * n))
    for i in range(n):
        for j in range(4):
            ax[i, j].imshow(imgs[i * 4 + j]); ax[i, j].axis("off")
        ax[i, 0].set_title(fixed[i][0], fontsize=7, loc="left")
    fig.suptitle(f"{name} - epoch {epoch}", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(out, f"samples_epoch{epoch:02d}.png"), dpi=110); plt.close()


def save_curves():
    plt.figure(figsize=(6, 3.5))
    plt.plot(range(1, len(hist["G"]) + 1), hist["G"], label="Generator")
    if not args.plan_b:
        plt.plot(range(1, len(hist["D"]) + 1), hist["D"], label="Discriminator")
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.title(f"Training losses ({name})"); plt.legend()
    plt.tight_layout(); plt.savefig(os.path.join(out, "loss_curves.png"), dpi=130); plt.close()


step = 0
for epoch in range(start + 1, args.epochs + 1):
    t0, perm = time.time(), torch.randperm(N)
    sG = sD = 0.0; nb = 0
    for b in range(0, N - args.batch + 1, args.batch):
        idx = perm[b:b + args.batch]
        real = (X[idx].float().to(dev) / 127.5) - 1
        tok = T[idx].to(dev)
        noise = torch.randn(len(idx), Z_DIM, device=dev)

        if args.plan_b:                                   # plan B: plain L1 reconstruction
            lossG = F.l1_loss(G(noise, tok), real)
            optG.zero_grad(); lossG.backward(); optG.step()
            lossD = torch.tensor(0.0)
        else:
            # --- D step (hinge loss): real+right text = real; fake, and real+wrong text = fake ---
            fake = G(noise, tok).detach()
            wrong = tok.roll(1, 0)                          # text of another image in the batch
            lossD = (F.relu(1 - D(real, tok)).mean()
                     + 0.5 * F.relu(1 + D(fake, tok)).mean()
                     + 0.5 * F.relu(1 + D(real, wrong)).mean())
            optD.zero_grad(); lossD.backward(); optD.step()
            # --- G step ---
            lossG = -D(G(noise, tok), tok).mean()
            optG.zero_grad(); lossG.backward(); optG.step()

        sG += lossG.item(); sD += lossD.item(); nb += 1; step += 1
        if args.max_steps and step >= args.max_steps:
            break

    hist["G"].append(sG / nb); hist["D"].append(sD / nb)
    print(f"epoch {epoch:02d}  G {sG/nb:.3f}  D {sD/nb:.3f}  ({time.time()-t0:.0f}s)", flush=True)
    if epoch in (1, 5, 10, 20) or epoch == args.epochs or args.max_steps:
        save_grid(epoch)
    save_curves()
    torch.save({"G": G.state_dict(), "D": D.state_dict(), "optG": optG.state_dict(),
                "optD": optD.state_dict(), "hist": hist, "epoch": epoch}, ck)
    torch.save({"G": G.state_dict(), "use_attn": not args.no_attn, "vocab": meta["vocab"], "max_len": L},
               os.path.join(out, "G_final.pt"))
    json.dump(hist, open(os.path.join(out, "losses.json"), "w"))
    if args.max_steps and step >= args.max_steps:
        break
print("done ->", out)
