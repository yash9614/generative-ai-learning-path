"""
Starter 08 - A tiny encoder-decoder Transformer built from scratch in PyTorch.

Inspired by the from-scratch Transformer exercise in Sunny Savita's
Full-Stack GenAI Bootcamp (Assignment-02). This is an independent implementation:
a small character-level translation model trained on a built-in toy dataset, so it
runs on a CPU in well under a minute and needs no downloads.

What it shows:
  - token + sinusoidal positional embeddings
  - scaled dot-product multi-head attention (self, masked self, cross)
  - padding masks and causal (look-ahead) masks
  - encoder and decoder stacks with residual connections and LayerNorm
  - label smoothing, teacher forcing, greedy decoding, and a held-out accuracy check

Usage (from the repo root, with the finetune extra installed):
    uv run --extra finetune python starter-templates/08_tiny_transformer_from_scratch.py --self-test
    uv run --extra finetune python starter-templates/08_tiny_transformer_from_scratch.py --epochs 60
    uv run --extra finetune python starter-templates/08_tiny_transformer_from_scratch.py --translate "three blue birds"
"""
from __future__ import annotations

import argparse
import math
import random
import sys

import torch
from torch import nn
from torch.nn import functional as F

PAD, BOS, EOS = 0, 1, 2
SPECIALS = ["<pad>", "<bos>", "<eos>"]

# Toy parallel corpus: English -> "reversed words, each word reversed".
# Small enough for CPU training, structured enough that attention must learn alignment.
NUMBERS = ["one", "two", "three", "four", "five"]
COLORS = ["red", "blue", "green"]
NOUNS = ["cat", "dog", "bird", "fish"]


def target_of(sentence: str) -> str:
    return " ".join(word[::-1] for word in reversed(sentence.split()))


def build_corpus() -> list[tuple[str, str]]:
    pairs = []
    for n in NUMBERS:
        for c in COLORS:
            for noun in NOUNS:
                src = f"{n} {c} {noun}"
                pairs.append((src, target_of(src)))
    for c in COLORS:
        for noun in NOUNS:
            src = f"{c} {noun}"
            pairs.append((src, target_of(src)))
    return pairs


class Vocab:
    def __init__(self, texts: list[str]):
        chars = sorted({ch for t in texts for ch in t})
        self.itos = SPECIALS + chars
        self.stoi = {ch: i for i, ch in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str, bos: bool = False, eos: bool = False) -> list[int]:
        ids = [self.stoi[ch] for ch in text]
        return ([BOS] if bos else []) + ids + ([EOS] if eos else [])

    def decode(self, ids: list[int]) -> str:
        out = []
        for i in ids:
            if i == EOS:
                break
            if i not in (PAD, BOS):
                out.append(self.itos[i])
        return "".join(out)


def pad_batch(seqs: list[list[int]]) -> torch.Tensor:
    width = max(len(s) for s in seqs)
    return torch.tensor([s + [PAD] * (width - len(s)) for s in seqs], dtype=torch.long)


def positional_encoding(max_len: int, d_model: int) -> torch.Tensor:
    pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
    pe = torch.zeros(max_len, d_model)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, heads: int):
        super().__init__()
        if d_model % heads:
            raise ValueError("d_model must be divisible by heads")
        self.heads = heads
        self.d_head = d_model // heads
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)

    def split(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.heads, self.d_head).transpose(1, 2)

    def forward(self, query, key, value, mask=None):
        q, k, v = self.split(self.q(query)), self.split(self.k(key)), self.split(self.v(value))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)  # [B, H, Tq, Tk]
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        weights = scores.softmax(dim=-1)
        ctx = (weights @ v).transpose(1, 2).contiguous()
        b, t, _, _ = ctx.shape
        return self.out(ctx.view(b, t, self.heads * self.d_head)), weights


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))

    def forward(self, x):
        return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, heads, d_ff, dropout):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, heads)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.n1, self.n2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        h, _ = self.attn(x, x, x, src_mask)
        x = self.n1(x + self.drop(h))
        return self.n2(x + self.drop(self.ff(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d_model, heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, heads)
        self.cross_attn = MultiHeadAttention(d_model, heads)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.n1, self.n2, self.n3 = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_mask, src_mask):
        h, _ = self.self_attn(x, x, x, tgt_mask)
        x = self.n1(x + self.drop(h))
        h, cross = self.cross_attn(x, memory, memory, src_mask)
        x = self.n2(x + self.drop(h))
        return self.n3(x + self.drop(self.ff(x))), cross


class TinyTransformer(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model=64, heads=4, layers=2, d_ff=128, dropout=0.1, max_len=64):
        super().__init__()
        self.d_model = d_model
        self.src_emb = nn.Embedding(src_vocab, d_model, padding_idx=PAD)
        self.tgt_emb = nn.Embedding(tgt_vocab, d_model, padding_idx=PAD)
        self.register_buffer("pe", positional_encoding(max_len, d_model))
        self.encoder = nn.ModuleList(EncoderLayer(d_model, heads, d_ff, dropout) for _ in range(layers))
        self.decoder = nn.ModuleList(DecoderLayer(d_model, heads, d_ff, dropout) for _ in range(layers))
        self.generator = nn.Linear(d_model, tgt_vocab)

    def embed(self, ids, emb):
        return emb(ids) * math.sqrt(self.d_model) + self.pe[: ids.size(1)].unsqueeze(0)

    @staticmethod
    def padding_mask(ids):
        return (ids != PAD)[:, None, None, :]  # [B, 1, 1, T]

    @staticmethod
    def causal_mask(length, device):
        return torch.tril(torch.ones(length, length, dtype=torch.bool, device=device))[None, None]

    def encode(self, src):
        src_mask = self.padding_mask(src)
        x = self.embed(src, self.src_emb)
        for layer in self.encoder:
            x = layer(x, src_mask)
        return x, src_mask

    def decode(self, tgt_in, memory, src_mask):
        t = tgt_in.size(1)
        tgt_mask = self.padding_mask(tgt_in) & self.causal_mask(t, tgt_in.device)
        x = self.embed(tgt_in, self.tgt_emb)
        cross = None
        for layer in self.decoder:
            x, cross = layer(x, memory, tgt_mask, src_mask)
        return self.generator(x), cross

    def forward(self, src, tgt_in):
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)


def make_batches(pairs, src_vocab, tgt_vocab, batch_size, shuffle=True):
    order = list(range(len(pairs)))
    if shuffle:
        random.shuffle(order)
    for i in range(0, len(order), batch_size):
        chunk = [pairs[j] for j in order[i : i + batch_size]]
        src = pad_batch([src_vocab.encode(s) for s, _ in chunk])
        tgt_in = pad_batch([tgt_vocab.encode(t, bos=True) for _, t in chunk])
        tgt_out = pad_batch([tgt_vocab.encode(t, eos=True) for _, t in chunk])
        yield src, tgt_in, tgt_out


@torch.no_grad()
def greedy_decode(model, src_vocab, tgt_vocab, sentence, max_len=40) -> str:
    model.eval()
    src = pad_batch([src_vocab.encode(sentence)])
    memory, src_mask = model.encode(src)
    ys = torch.tensor([[BOS]])
    for _ in range(max_len):
        logits, _ = model.decode(ys, memory, src_mask)
        nxt = int(logits[0, -1].argmax())
        ys = torch.cat([ys, torch.tensor([[nxt]])], dim=1)
        if nxt == EOS:
            break
    return tgt_vocab.decode(ys[0].tolist())


def train(epochs=60, seed=7, quiet=False):
    random.seed(seed)
    torch.manual_seed(seed)
    corpus = build_corpus()
    random.shuffle(corpus)
    held_out = corpus[:8]
    train_pairs = corpus[8:]
    src_vocab = Vocab([s for s, _ in corpus])
    tgt_vocab = Vocab([t for _, t in corpus])
    model = TinyTransformer(len(src_vocab), len(tgt_vocab))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for src, tgt_in, tgt_out in make_batches(train_pairs, src_vocab, tgt_vocab, 16):
            logits, _ = model(src, tgt_in)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
            n += 1
        history.append(total / n)
        if not quiet and (epoch == 1 or epoch % 10 == 0):
            print(f"epoch {epoch:3d}  loss {history[-1]:.4f}")
    correct = 0
    for s, t in held_out:
        pred = greedy_decode(model, src_vocab, tgt_vocab, s)
        correct += pred == t
        if not quiet:
            print(f"  {s!r} -> {pred!r}  (expected {t!r})")
    return model, src_vocab, tgt_vocab, history, correct / len(held_out)


@torch.no_grad()
def check_masks_and_shapes() -> list[tuple[str, bool, str]]:
    torch.manual_seed(0)
    model = TinyTransformer(20, 20)
    model.eval()
    src = torch.tensor([[5, 6, 7, PAD]])
    tgt = torch.tensor([[BOS, 4, 5]])
    logits, cross = model(src, tgt)
    results = [("logits shape is [batch, target_len, vocab]", tuple(logits.shape) == (1, 3, 20), str(tuple(logits.shape)))]
    pad_weight = float(cross[0, :, :, 3].abs().max())
    results.append(("cross-attention ignores source padding", pad_weight < 1e-6, f"max weight {pad_weight:.2e}"))

    # Causal check: changing a later target token must not change earlier outputs.
    tgt_changed = torch.tensor([[BOS, 4, 9]])
    a, _ = model(src, tgt)
    b, _ = model(src, tgt_changed)
    same_prefix = torch.allclose(a[:, :2], b[:, :2], atol=1e-6)
    results.append(("decoder is causal (future tokens do not leak)", same_prefix, ""))
    causal = TinyTransformer.causal_mask(4, torch.device("cpu"))[0, 0]
    results.append(("causal mask is lower triangular", bool(torch.equal(causal, torch.tril(torch.ones(4, 4, dtype=torch.bool)))), ""))
    return results


def self_test() -> int:
    failures = 0
    for name, ok, detail in check_masks_and_shapes():
        failures += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
    _, _, _, history, acc = train(epochs=60, quiet=True)
    checks = [
        ("training loss decreases", history[-1] < history[0] * 0.5, f"{history[0]:.3f} -> {history[-1]:.3f}"),
        ("held-out exact-match accuracy >= 0.75", acc >= 0.75, f"accuracy {acc:.2f}"),
    ]
    for name, ok, detail in checks:
        failures += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name} - {detail}")
    print("ALL OFFLINE TESTS PASSED" if not failures else f"{failures} CHECK(S) FAILED")
    return 1 if failures else 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-test", action="store_true", help="run offline checks (masks, shapes, training)")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--translate", metavar="TEXT", help="train, then greedily decode this source sentence")
    args = p.parse_args()
    if args.self_test:
        return self_test()
    model, src_vocab, tgt_vocab, _, acc = train(epochs=args.epochs)
    print(f"held-out exact-match accuracy: {acc:.2f}")
    if args.translate:
        unknown = sorted({ch for ch in args.translate if ch not in src_vocab.stoi})
        if unknown:
            print(f"Cannot translate {args.translate!r}: characters not in the toy vocabulary: {unknown}")
            print("The toy corpus only uses lowercase words such as 'three blue bird'.")
            return 2
        print(f"{args.translate!r} -> {greedy_decode(model, src_vocab, tgt_vocab, args.translate)!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
