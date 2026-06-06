"""
utils/__init__.py
=================
Shared utilities: seeding, timing, pretty printing, training helpers.
"""

import time
import random
import numpy as np
import torch
from contextlib import contextmanager


def set_seed(seed: int = 42):
    """Reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextmanager
def timer(label: str):
    start = time.time()
    yield
    elapsed = time.time() - start
    print(f"[timer] {label}: {elapsed:.2f}s")


def count_parameters(model: torch.nn.Module) -> str:
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    elif n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def print_section(title: str, char: str = "─", width: int = 55):
    print(f"\n{char * width}")
    print(f"  {title}")
    print(f"{char * width}")


def make_batch(texts: list[str], tokenizer, max_length: int, device: str = "cpu"):
    """Convert a list of texts to a padded batch tensor."""
    pad_id = tokenizer.vocab[tokenizer.PAD]
    encoded = [tokenizer.encode(t, add_special_tokens=True)[:max_length] for t in texts]
    max_len = max(len(e) for e in encoded)
    padded = [e + [pad_id] * (max_len - len(e)) for e in encoded]
    return torch.tensor(padded, dtype=torch.long, device=device)
