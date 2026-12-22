"""Load OpenAI's real GPT-2 (124 million weights) into this model, and compare the scores.

uv run python benchmarks/gpt2.py      # downloads about 550 MB the first time
"""

import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from llm_from_scratch.engine import Engine
from llm_from_scratch.model import from_gpt2

theirs = GPT2LMHeadModel.from_pretrained("gpt2")
theirs.train(False)
words = GPT2TokenizerFast.from_pretrained("gpt2")
ids = words("Kathmandu is the capital of Nepal. The highest mountain in the world is")["input_ids"]
ours = from_gpt2(theirs.state_dict(), heads=12)
with torch.no_grad():
    a, b = theirs(torch.tensor([ids])).logits, ours(torch.tensor([ids]))
print(f"largest difference in {a.numel():,} scores: {(a - b).abs().max():.6f}")
del theirs, a, b
engine = Engine({k: v.numpy() for k, v in ours.state_dict().items()}, heads=12)
del ours
print("the NumPy engine continues:", repr(words.decode(engine.generate(ids, 12))))
