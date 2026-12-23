# Text-to-Image Generation of Simple Shapes with a Conditional GAN and Cross-Attention

Intro to AI — Assignment 2 · Wissal Ramdani & Eva Zinkovskaya

Type a sentence such as `red circle top left and blue square bottom right` and the model draws a 64×64 image.
We built and trained our own conditional GAN, added a cross-attention layer, and compared it with
the same GAN without attention and with a hand-written symbolic baseline.

## Results

Share of images fully correct (every quadrant has the right color and shape), judged by an evaluator CNN:

| Test | Symbolic baseline | cGAN + attention | cGAN (no attention) |
|---|---|---|---|
| 1 object | 100.0% | 96.2% | 100.0% |
| 2 objects | 100.0% | 32.4% | 27.8% |
| Unseen color–shape combinations | 100.0% | **54.6%** | 44.2% |
| Reordered objects | 100.0% | 27.4% | 24.8% |
| Position first ("bottom left red circle") | 100.0% | 60.8% | 63.4% |
| 3 objects (never seen in training) | 100.0% | 1.8% | 2.4% |
| Extra words ("a red circle in the top left") | **0.0%** | **95.4%** | 84.4% |

- Attention helps most on unseen combinations (+10 points) and on extra words (+11 points).
- The symbolic baseline is perfect on the exact sentence format but fails on any word it does not know.
- Main limitation: with several objects the GAN often binds a color to the wrong object (see `figures/attention_2.png`).

![results](figures/results_chart.png)

## Files

| File | Owner | What it does |
|---|---|---|
| `shapes_dataset.npz`, `shapes_dataset_meta.json` | Eva | Synthetic dataset: 20k training images + captions, 6 test sets |
| `baseline.py` | Eva | Symbolic baseline: rule-based parser + renderer |
| `evaluator.py` | Eva | CNN judge: predicts color and shape in each quadrant |
| `evaluate.py` | Eva | Runs all tests on all systems → `figures/results.*` |
| `models.py` | Wissal | Text encoder, generator with cross-attention, discriminator |
| `train.py` | Wissal | GAN training (`--no_attn` = ablation, `--plan_b` = L1 decoder) |
| `wissal_gan.py` | Wissal | `generate`, `generate_no_attn`, `attention_maps` |
| `make_figures.py`, `figures/make_architecture.py` | Wissal | Figures for the slides |
| `app.py` | Wissal | Gradio demo |
| `notebooks/train_colab.ipynb` | Wissal | Train on a Colab GPU |
| `runs/` | — | Trained weights, loss curves, sample grids |
| `HOW_IT_WORKS.md` | — | Explanation of the project + slide plan |
| `VIDEO_SCRIPT.md` | — | Demo video script |

## How to run

```bash
pip install -r requirements.txt
python app.py              # demo (uses the trained weights in runs/)
python evaluate.py         # recompute the results table
python make_figures.py     # recompute the figures
python train.py            # retrain the GAN with attention (resumes if runs/attn/checkpoint.pt exists)
python train.py --no_attn  # retrain the ablation
python evaluator.py        # retrain the evaluator
```

Trained 5 epochs per GAN on CPU (Adam 2e-4, batch 64, hinge loss). Training longer on a GPU should improve the 2-object results.
