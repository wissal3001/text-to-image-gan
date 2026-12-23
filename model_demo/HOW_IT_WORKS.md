# How the project works

## 1. The pipeline in one picture

```
sentence ──► text encoder ──► word vectors ─────────────┐
                         └──► sentence vector ──┐       │ (keys, values)
noise z ────────────────────────────────────────┴► FC ► upsample ► CROSS-ATTENTION ► upsample ► image 64×64
                                                                                                  │
                                          discriminator: is it real? does it match the sentence? ◄┘
```
Diagram for the slides: `figures/architecture.png`.

## 2. The parts

**Dataset (Eva).** 20,000 synthetic 64×64 images with 1 or 2 shapes (circle, square, triangle; red, green, blue,
yellow; 4 quadrants) and a sentence each. Four color–shape pairs (blue circle, green square, red triangle,
yellow square) never appear in training: they test whether the model can compose new combinations.

**Text encoder.** Each word becomes a 128-number vector (embedding), plus a position vector.
Two Transformer layers let words look at each other ("red" next to "circle"). Output: one vector per word,
and their average = the sentence vector.

**Generator.** Starts from random noise (100 numbers) + the sentence vector, makes a 4×4 feature map,
then doubles the size 4 times up to 64×64. At 16×16 it applies **cross-attention**:
each of the 256 pixels asks "which word is useful for me?" (query = pixel, key = word) and receives a mix of
the word vectors weighted by that answer (value). The attention weights are the maps we show in the demo.

**Discriminator.** Judges an image + a sentence. It is trained to say "real" for a real image with its own
sentence, and "fake" for a generated image **or** for a real image with someone else's sentence.
That second case forces it to check the text, so the generator must follow the text, not only draw nice shapes.
Its score = realism + similarity between image features and sentence (projection discriminator).

**Training.** The two networks play against each other (hinge loss): D learns to spot fakes, G learns to fool D.
Adam, learning rate 0.0002, batch 64, 25 epochs per model on a Colab GPU.
Curves: `runs/attn/loss_curves.png`. Progress: `runs/attn/samples_epoch01.png` → `samples_epoch25.png`.

**Ablation.** The exact same GAN without the cross-attention block: the generator only sees the sentence vector.
Same settings, same number of epochs. The difference = the contribution of attention.

**Symbolic baseline.** A parser reads color, shape and position with fixed rules and draws them.
Perfect on the known format, but any unknown word breaks it.

**Evaluator (Eva).** A separate CNN trained on real images (and rule-drawn images of every combination)
that predicts the color and shape in each quadrant. It is 100% correct on real test images, so we use it as
a judge: a generated image is correct if all 4 quadrants match the sentence.

## 3. What the results say

- 1 object, familiar pairs: everything works (100%).
- Attention helps on **unseen combinations** (57% vs 27%; with one object 94% vs 48%). A likely reason:
  each pixel can use the color word directly. On all other tests the two GANs are within 1 point.
- **Binding** is the main weakness: with 2 objects only about 30% of images are fully right; the model mixes
  up colors, shapes and places. In about a quarter of the images both objects are right but in the wrong places.
  In `figures/attention_2.png`, the word "green" covers both shapes. Going from 5 to 25 epochs did not help, so
  the limit is probably in the design: the discriminator sums its features over the whole image, so it gets
  little information about which object is where (we did not test this).
- 3 objects never appear in training → 2%: the model does not extrapolate to more objects.
- Symbolic vs Deep Learning: rules are exact but rigid (0% with extra words); the network is flexible (96%)
  but less exact on complex scenes.

## 4. Slide plan (7 slides)

| # | Slide | Figures |
|---|---|---|
| 1 | Problem: text → image, our two questions (generalisation, does attention help?) | example from `figures/comparison.png` |
| 2 | Dataset: vocabulary, examples, held-out combinations | 2–3 dataset images |
| 3 | Method: architecture, cross-attention, discriminator with wrong-text negatives | `figures/architecture.png` |
| 4 | Training: losses, quality over epochs | `runs/attn/loss_curves.png`, `samples_epoch01/05/25.png` |
| 5 | Results: table + chart, attention vs no attention vs symbolic | `figures/results_chart.png`, `figures/comparison.png` |
| 6 | Explaining the model: attention maps + failure case | `figures/attention_1.png`, `figures/attention_2.png` |
| 7 | Role, contribution, limitations of Deep Learning + conclusion | — |
