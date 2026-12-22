"""The transformer, in PyTorch. The same shape as GPT-2, so real GPT-2 weights can check it."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    vocab: int
    context: int = 256  # the longest text it can see at once, in tokens
    width: int = 256  # how many numbers describe one token
    heads: int = 8
    layers: int = 6


class Attention(nn.Module):
    """Every token looks at itself and the tokens before it, and takes what it needs."""

    def __init__(self, c: Config) -> None:
        super().__init__()
        self.heads = c.heads
        self.qkv = nn.Linear(c.width, 3 * c.width)
        self.out = nn.Linear(c.width, c.width)
        past = torch.ones(c.context, c.context, dtype=torch.bool).tril()
        self.register_buffer("past", past, persistent=False)
        self.past: Tensor

    def forward(self, x: Tensor) -> Tensor:
        batch, time, width = x.shape
        q, k, v = (
            part.view(batch, time, self.heads, width // self.heads).transpose(1, 2)
            for part in self.qkv(x).split(width, dim=2)
        )
        scores = q @ k.transpose(-2, -1) / (width // self.heads) ** 0.5
        # A score of minus infinity becomes a share of zero: the future cannot be seen.
        scores = scores.masked_fill(~self.past[:time, :time], float("-inf"))
        mixed: Tensor = scores.softmax(dim=-1) @ v
        out: Tensor = self.out(mixed.transpose(1, 2).reshape(batch, time, width))
        return out


class Block(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.norm1, self.attention = nn.LayerNorm(c.width), Attention(c)
        self.norm2 = nn.LayerNorm(c.width)
        self.up, self.down = nn.Linear(c.width, 4 * c.width), nn.Linear(4 * c.width, c.width)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attention(self.norm1(x))  # look around
        out: Tensor = x + self.down(F.gelu(self.up(self.norm2(x)), approximate="tanh"))  # think
        return out


class GPT(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.config = c
        self.token = nn.Embedding(c.vocab, c.width)
        self.place = nn.Embedding(c.context, c.width)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = nn.LayerNorm(c.width)
        for name, p in self.named_parameters():
            if p.dim() == 2:
                # Each block adds to the running sum twice, so its last layers start smaller.
                last = name.endswith(("attention.out.weight", "down.weight"))
                nn.init.normal_(p, std=0.02 / ((2 * c.layers) ** 0.5 if last else 1))
            elif name.endswith("bias"):
                nn.init.zeros_(p)

    def forward(self, tokens: Tensor) -> Tensor:
        """For every position, one score for each token that could come next."""
        time = tokens.shape[1]
        if time > self.config.context:
            raise ValueError(f"{time} tokens, but the model sees at most {self.config.context}")
        x = self.token(tokens) + self.place(torch.arange(time, device=tokens.device))
        for block in self.blocks:
            x = block(x)
        # The table that reads tokens also writes them. It saves weights and works better.
        scores: Tensor = self.norm(x) @ self.token.weight.T
        return scores


def loss(scores: Tensor, targets: Tensor) -> Tensor:
    """How surprised the model was by the real next token. Zero means never."""
    return F.cross_entropy(scores.flatten(0, 1), targets.flatten())


def from_gpt2(theirs: dict[str, Tensor], heads: int) -> GPT:
    """Read weights that use the names and shapes of the original GPT-2."""
    get = {k.removeprefix("transformer."): v for k, v in theirs.items()}
    vocab, width = get["wte.weight"].shape
    layers = 1 + max(int(k.split(".")[1]) for k in get if k.startswith("h."))
    model = GPT(Config(vocab, get["wpe.weight"].shape[0], width, heads, layers))
    ours = {"token.weight": get["wte.weight"], "place.weight": get["wpe.weight"]}
    names = {"norm1": "ln_1", "norm2": "ln_2", "attention.qkv": "attn.c_attn"}
    names |= {"attention.out": "attn.c_proj", "up": "mlp.c_fc", "down": "mlp.c_proj"}
    for kind in ("weight", "bias"):
        ours[f"norm.{kind}"] = get[f"ln_f.{kind}"]
        for i in range(layers):
            for mine, old in names.items():
                w = get[f"h.{i}.{old}.{kind}"]
                # GPT-2 stored these tables the other way round.
                ours[f"blocks.{i}.{mine}.{kind}"] = w.T if w.dim() == 2 else w
    model.load_state_dict(ours)
    return model
