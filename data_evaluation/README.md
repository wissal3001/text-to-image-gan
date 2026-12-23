# Data & Evaluation (Eva)

Dataset, evaluator and test suites for **Text-to-Image Generation of Simple Shapes** (conditional GAN + cross-attention).

## Contents
| File | What it does |
|---|---|
| `shapes_data.py` | World definition (4 colours × 3 shapes × 4 positions), renderer, text templates, tokenizer, dataset builder |
| `evaluator.py` | CNN "judge": predicts colour and shape in each quadrant; an image matches when the whole scene equals the text |
| `run_tests.py` | Runs every generator on the 6 test suites and writes the results table and figures |
| `Eva_Data_and_Evaluation.ipynb` | Colab notebook that runs everything end to end |
| `evaluator.pt` | Trained evaluator (100% validation scene accuracy) |
| `data/` | `shapes_dataset.npz` (train / val / 6 test suites) and `shapes_dataset_meta.json` (vocab, max length 16) |
| `results/`, `figures/` | Current results and figures for the slides |

## Dataset
- 20,000 training pairs (1–2 objects), 1,000 validation, 500 per test suite; images 64×64, white background.
- Held-out colour–shape pairs never seen in training: red triangle, green square, blue circle, yellow square.
- Regenerate (deterministic, seed 42): `python shapes_data.py --n_train 20000 --n_test 500 --out data/shapes_dataset.npz`

## Test suites
| Suite | Tests |
|---|---|
| `seen_1obj`, `seen_2obj` | Normal case, 1 or 2 objects |
| `unseen_combo` | Colour–shape pairs hidden from training (compositional generalisation) |
| `reordered_objects` | Objects listed in reverse order |
| `position_first` | New wording: "top left red circle" |
| `ood_3obj` | 3 objects (training had at most 2) |

Metrics: match accuracy (main), object / colour / shape accuracy, extra objects (hallucination), FID-like distance in the evaluator's feature space, and an attention check (share of each colour/shape word's attention inside its object's quadrant; chance = 25%).

## Usage
```bash
pip install -r requirements.txt
export PYTHONPATH=../model_demo
python run_tests.py --data data/shapes_dataset.npz --evaluator evaluator.pt
# with the GAN (wissal_gan.py is in ../model_demo):
python run_tests.py --data data/shapes_dataset.npz --evaluator evaluator.pt \
  --gan full=wissal_gan:generate --gan no_attention=wissal_gan:generate_no_attn \
  --attn wissal_gan:attention_maps --out results/results_with_gan.csv
```

## Current results (match accuracy, %)
| Suite | Real images (upper bound) | Random generator (lower bound) |
|---|---|---|
| seen_1obj | 100.0 | 0.2 |
| seen_2obj | 100.0 | 0.4 |
| unseen_combo | 100.0 | 0.6 |
| reordered_objects | 100.0 | 0.0 |
| position_first | 100.0 | 0.2 |
| ood_3obj | 100.0 | 0.0 |

## GAN results (match accuracy, %)
25 epochs per model on a Colab GPU. Full tables: `results/results_with_gan*.csv`.

| Suite | cGAN + cross-attention | cGAN without attention |
|---|---|---|
| seen_1obj | 100.0 | 100.0 |
| seen_2obj | 31.0 | 30.2 |
| unseen_combo | **56.8** | 26.8 |
| reordered_objects | 31.6 | 31.8 |
| position_first | 68.2 | 67.6 |
| ood_3obj | 2.2 | 2.6 |

Attention check, one object: 86% of the color word's attention and 41% of the shape word's attention fall in the object's quadrant (chance = 25%).
