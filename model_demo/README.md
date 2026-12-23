# Text-to-Image Generation of Simple Shapes with a Conditional GAN and Cross-Attention

Intro to AI — Assignment 2 · Wissal Ramdani & Eva Zinkovskaya

Type a sentence such as `red circle top left and blue square bottom right` and the model draws a 64×64 image.
We built and trained our own conditional GAN, added a cross-attention layer, and compared it with
the same GAN without attention and with a hand-written symbolic baseline.

## Results

Share of images fully correct (every quadrant has the right color and shape), judged by the evaluator CNN of `../data_evaluation`:

| Test | Symbolic baseline | cGAN + attention | cGAN (no attention) |
|---|---|---|---|
| 1 object | 100.0% | 100.0% | 100.0% |
| 2 objects | 100.0% | 31.0% | 30.2% |
| Unseen combinations | 100.0% | 56.8% | 26.8% |
| Reordered objects | 100.0% | 31.6% | 31.8% |
| Position first | 100.0% | 68.2% | 67.6% |
| 3 objects (never seen) | 100.0% | 2.2% | 2.6% |
| Extra words (a ... in the ...) | 0.0% | 96.2% | 97.0% |

- Attention helps on unseen combinations: +30 points (57% vs 27%). On the other tests the two GANs are within 1 point of each other.
- The symbolic baseline is perfect on the exact sentence format but fails on any word it does not know.
- Main limitation: with two objects only about 30% of images are fully correct (see `figures/attention_2.png`).

![results](figures/results_chart.png)

## Files

| File | Owner | What it does |
|---|---|---|
| `shapes_dataset.npz`, `shapes_dataset_meta.json` | Eva | Synthetic dataset: 20k training images + captions, 6 test sets |
| `baseline.py` | Wissal | Symbolic baseline: rule-based parser + renderer |
| `evaluator.py` | Wissal | First version of the CNN judge (no longer used for the results) |
| `evaluate.py` | Wissal | Runs all tests on all systems with Eva's judge (`../data_evaluation/evaluator.pt`) → `figures/results.*` |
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
```

Trained 25 epochs per GAN on a Colab GPU (Adam 2e-4, batch 64, hinge loss), one run per model. Compared with a first 5-epoch run, images are cleaner but the 2-object accuracy did not improve.
