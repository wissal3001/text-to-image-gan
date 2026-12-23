# Demo video script (about 4 minutes)

Record the screen (QuickTime: File > New Screen Recording) with the Gradio app open in the browser.
Before recording: run the app, test each prompt once, zoom the browser to 125%.
Read the text in English, calmly. Each scene can be recorded separately and joined afterwards.

---

## Scene 1 — Introduction (0:00–0:30)
**Screen:** title slide, then the Gradio app.

> Hello, we are Wissal Ramdani and Eva Zinkovskaya. Our project is a small text-to-image model.
> You type a short description, like "red circle top left", and the model draws the image.
> We did not use an existing model: we built our own conditional GAN with a cross-attention layer,
> and we trained it from scratch on a synthetic dataset of shapes.

## Scene 2 — Data (0:30–0:55)
**Screen:** a few training images with their captions (from Eva's notebook).

> Our dataset has 20,000 images of 64 by 64 pixels. Each image contains one or two shapes:
> a circle, a square or a triangle, in four colors and four positions, with a sentence that describes it.
> We removed four color-shape combinations from training, for example "red triangle",
> to test whether the model can generalise to combinations it has never seen.

## Scene 3 — Model and training (0:55–1:50)
**Screen:** `architecture.png`, then `loss_curves.png`, then the sample grids at epoch 1 and epoch 25.

> The sentence is first encoded by a small Transformer, which gives one vector per word.
> The generator starts from random noise and the sentence vector, and upsamples to a 64 by 64 image.
> In the middle, at 16 by 16, we added cross-attention: each pixel looks at the words
> and takes the information it needs, for example the color for this region.
> The discriminator receives an image and a sentence. It must say if the image is real
> and if it matches the sentence. We also give it real images with the wrong sentence,
> so it learns to check the text, not only realism.
> Here are the training losses, and the images after the first epoch and after 25 epochs.

## Scene 4 — Live demo (1:50–3:00)
**Screen:** Gradio app. Type each prompt and click Generate (the seed is fixed, so you get the same images as in `figures/`).

1. `red circle top left` — "A simple case: the color, the shape and the position are correct."
2. `yellow square bottom right` — "This combination was never seen during training: yellow squares were removed from the data. The model with attention still draws it correctly. On the right is the same GAN without attention: it draws a red square."
3. `red triangle top left` — "Another combination it has never seen. Here both models are correct."
4. `bottom left yellow triangle` — "Here the position comes first, a word order that was never in the training data, and it still works."

For prompt 3, show the attention maps:
> These maps show where each word is used in the image. The word "red" is concentrated on the shape itself:
> the model uses the color word exactly where it paints the object.
> This is how we can look inside the reasoning of the model.

## Scene 5 — Results and limitations (3:00–3:50)
**Screen:** `figures/results_chart.png`, then the failure case `blue circle top right and green triangle bottom left` with its attention maps (`figures/attention_2.png`).

> To measure quality, we trained a separate CNN that checks every generated image against its sentence.
> With one object and familiar combinations, both GANs are correct on all 500 test sentences.
> Attention helps to generalise: on combinations never seen in training,
> 57% of the images are fully correct with attention, against 27% without.
> With two objects, both models are correct only about 30% of the time, so attention does not solve this.
> Our symbolic baseline, a hand-written parser and renderer, is perfect on these sentences,
> but if we add words it does not know, like "a red circle in the top left", it fails completely: 0%.
> The GAN with attention still gets 96% right. This is the main advantage of learning from data: flexibility.
> Here is a failure case: "blue circle top right and green triangle bottom left".
> The model draws two green circles. In the attention map, the word "green" covers both objects:
> the model does not bind each color to the right object. With three objects, never seen in training,
> accuracy falls to 2%. Our limitations: a toy world, one training run per model,
> unstable GAN training, and attention maps that help understanding but are not a full explanation.

## Scene 6 — End (3:50–4:00)
> Thank you for watching.

---
All numbers come from figures/results.md (evaluator CNN of data_evaluation).
