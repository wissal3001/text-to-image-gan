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

- With **one object** and familiar color–shape pairs, both GANs draw the correct image in 100% of the 500 tests.
- **Cross-attention helps generalisation:** on color–shape combinations never seen in training, 57% of images are correct with attention vs 27% without. With a single object it is 94% vs 48%.
- **Deep learning is more flexible than rules:** with sentences containing unknown words ("a red circle in the top left"), the symbolic baseline fails (0%) while both GANs stay above 96%.
- **Main limitation:** with two objects only about 30% of images are fully correct, with or without attention. The model mixes up colors, shapes and places. Training 25 epochs instead of 5 did not fix this.

Full tables and figures: `model_demo/figures/` and `data_evaluation/`.

## Run the demo

```bash
cd model_demo
pip install -r requirements.txt
python app.py
```

Details on the model and the code: [`model_demo/README.md`](model_demo/README.md) and [`model_demo/HOW_IT_WORKS.md`](model_demo/HOW_IT_WORKS.md).
