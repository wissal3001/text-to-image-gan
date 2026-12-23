**Intro to AI — Assignment 2 · HUST · Wissal Ramdani & Eva Zinkovskaia**

Type a short description such as `red circle top left and blue square bottom right` and the model draws a 64×64 image.
We built and trained our own conditional GAN, added a cross-attention layer so each region of the image can use the right words,
and compared it with the same GAN without attention and with a rule-based symbolic baseline.

## Project structure

| Folder | Author | Content |
|---|---|---|
| [`data_evaluation/`](data_evaluation) | Eva Zinkovskaia | Synthetic dataset (20k images + captions, 6 test sets), evaluator, test suites, results |
| [`model_demo/`](model_demo) | Wissal Ramdani | Cross-attention cGAN, ablation without attention, training, Gradio demo, figures |

## Key results

- With **one object**, the GAN produces correct images in 96–100% of cases.
- **Cross-attention helps generalisation:** on color–shape combinations never seen in training, 55% of images are correct with attention vs 44% without.
- **Deep learning is more flexible than rules:** with sentences containing unknown words ("a red circle in the top left"), the symbolic baseline fails (0%) while the GAN with attention stays at 95%.
- **Main limitation:** with several objects, the model often binds a color to the wrong object, which the attention maps make visible.

Full tables and figures: `model_demo/figures/` and `data_evaluation/`.

## Run the demo

```bash
cd model_demo
pip install -r requirements.txt
python app.py
```

Details on the model and the code: [`model_demo/README.md`](model_demo/README.md) and [`model_demo/HOW_IT_WORKS.md`](model_demo/HOW_IT_WORKS.md).
