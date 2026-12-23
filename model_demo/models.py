"""Text-to-image cGAN with cross-attention (Wissal's part).

Text encoder -> Generator (noise + sentence, cross-attention at 16x16) -> Discriminator (projection).
Setting use_attn=False gives the ablation: the generator only sees the sentence vector.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm as SN

EMB = 128      # word / sentence vector size
Z_DIM = 100    # noise size


class TextEncoder(nn.Module):
    """Embedding + position + 2 Transformer layers -> one vector per word + one sentence vector."""

    def __init__(self, vocab_size, max_len=16, dim=EMB, layers=2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(1, max_len, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, nhead=4, dim_feedforward=2 * dim,
                                           dropout=0.0, batch_first=True)
        self.tr = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def forward(self, tokens):
        mask = tokens == 0                                   # True = padding
        words = self.tr(self.emb(tokens) + self.pos[:, :tokens.size(1)], src_key_padding_mask=mask)
        keep = (~mask).unsqueeze(-1).float()
        sent = (words * keep).sum(1) / keep.sum(1).clamp(min=1)   # mean over real words
        return words, sent, mask


class CrossAttention(nn.Module):
    """Image features (queries) attend over word vectors (keys/values). Padding words are masked out."""

    def __init__(self, ch, word_dim=EMB, d=64):
        super().__init__()
        self.q = nn.Conv2d(ch, d, 1)
        self.k = nn.Linear(word_dim, d)
        self.v = nn.Linear(word_dim, ch)
        self.out = nn.Conv2d(ch, ch, 1)
        self.norm = nn.BatchNorm2d(ch)
        self.scale = d ** -0.5
        self.last_attn = None                               # (B, n_words, H, W), for visualisation

    def forward(self, feat, words, mask):
        B, C, H, W = feat.shape
        q = self.q(feat).flatten(2).transpose(1, 2)          # (B, HW, d)
        k = self.k(words)                                    # (B, L, d)
        v = self.v(words)                                    # (B, L, C)
        att = (q @ k.transpose(1, 2)) * self.scale           # (B, HW, L)
        att = att.masked_fill(mask.unsqueeze(1), float("-inf")).softmax(-1)
        ctx = (att @ v).transpose(1, 2).reshape(B, C, H, W)  # words injected at each pixel
        self.last_attn = att.transpose(1, 2).reshape(B, -1, H, W).detach()
        return F.relu(self.norm(feat + self.out(ctx)))


def up(cin, cout):
    return nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv2d(cin, cout, 3, padding=1),
                         nn.BatchNorm2d(cout), nn.ReLU(True))


class Generator(nn.Module):
    def __init__(self, vocab_size, max_len=16, use_attn=True):
        super().__init__()
        self.use_attn = use_attn
        self.text = TextEncoder(vocab_size, max_len)
        self.fc = nn.Sequential(nn.Linear(Z_DIM + EMB, 256 * 4 * 4), nn.BatchNorm1d(256 * 4 * 4), nn.ReLU(True))
        self.up1 = up(256, 256)   # 8x8
        self.up2 = up(256, 128)   # 16x16
        self.attn = CrossAttention(128) if use_attn else None
        self.up3 = up(128, 64)    # 32x32
        self.up4 = up(64, 32)     # 64x64
        self.to_rgb = nn.Sequential(nn.Conv2d(32, 3, 3, padding=1), nn.Tanh())

    def forward(self, z, tokens):
        words, sent, mask = self.text(tokens)
        h = self.fc(torch.cat([z, sent], 1)).view(-1, 256, 4, 4)
        h = self.up2(self.up1(h))
        if self.use_attn:
            h = self.attn(h, words, mask)
        return self.to_rgb(self.up4(self.up3(h)))


class Discriminator(nn.Module):
    """Projection discriminator: score = realism(image) + <image features, sentence vector>.
    The second term is what checks that the image matches the text."""

    def __init__(self, vocab_size, max_len=16):
        super().__init__()
        self.text = TextEncoder(vocab_size, max_len)
        def down(cin, cout):
            return nn.Sequential(SN(nn.Conv2d(cin, cout, 4, 2, 1)), nn.LeakyReLU(0.2, True))
        self.conv = nn.Sequential(down(3, 64), down(64, 128), down(128, 256), down(256, 512))  # 64 -> 4
        self.lin = SN(nn.Linear(512, 1))
        self.proj = SN(nn.Linear(EMB, 512))

    def forward(self, img, tokens):
        _, sent, _ = self.text(tokens)
        h = self.conv(img).sum([2, 3])                       # (B, 512)
        return self.lin(h).squeeze(1) + (self.proj(sent) * h).sum(1)
