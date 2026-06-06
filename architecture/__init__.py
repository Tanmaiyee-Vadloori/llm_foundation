"""
architecture/__init__.py
========================
GPT-style Transformer Architecture (PyTorch)

Covers:
- Multi-head causal self-attention
- Feed-forward network with GELU activation
- Transformer block (pre-norm, like GPT-2)
- Full GPT model with positional embeddings
- Model configs inspired by GPT, DeepSeek (MoE placeholder), Gemma (RMSNorm)
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class GPTConfig:
    vocab_size: int = 1000
    context_length: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1
    use_rms_norm: bool = False   # True → Gemma/LLaMA-style RMSNorm


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Root Mean Square Normalization — used in Gemma, LLaMA, Qwen."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).sqrt()
        return self.weight * (x / rms)


def _make_norm(use_rms: bool, dim: int) -> nn.Module:
    return RMSNorm(dim) if use_rms else nn.LayerNorm(dim)


class CausalSelfAttention(nn.Module):
    """
    Multi-head causal (masked) self-attention.
    Key, Query, Value projections are fused into one linear layer for efficiency.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.n_embd = config.n_embd

        # Fused QKV projection
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.attn_drop = nn.Dropout(config.dropout)
        self.resid_drop = nn.Dropout(config.dropout)

        # Causal mask (lower-triangular)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(config.context_length, config.context_length))
            .view(1, 1, config.context_length, config.context_length),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        # Compute Q, K, V and split heads
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # B, nh, T, hd
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention with causal mask
        scale = 1.0 / math.sqrt(self.head_dim)
        att = (q @ k.transpose(-2, -1)) * scale                    # B, nh, T, T
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)

        out = att @ v                                               # B, nh, T, hd
        out = out.transpose(1, 2).contiguous().view(B, T, C)       # B, T, C
        return self.resid_drop(self.c_proj(out))


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network with GELU activation.
    4× expansion, matching GPT-2 / GPT-3 design.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.fc2 = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class TransformerBlock(nn.Module):
    """
    Pre-norm Transformer block (GPT-2 style):
        x = x + Attention(Norm(x))
        x = x + FFN(Norm(x))
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln1 = _make_norm(config.use_rms_norm, config.n_embd)
        self.ln2 = _make_norm(config.use_rms_norm, config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


# ---------------------------------------------------------------------------
# Full GPT Model
# ---------------------------------------------------------------------------

class GPT(nn.Module):
    """
    GPT-family language model.

    Architecture mirrors GPT-2 with optional RMSNorm for Gemma/LLaMA flavour.
    DeepSeek-style MoE and Qwen-style tied embeddings noted as extensions.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte  = nn.Embedding(config.vocab_size, config.n_embd),      # token embeddings
            wpe  = nn.Embedding(config.context_length, config.n_embd),  # position embeddings
            drop = nn.Dropout(config.dropout),
            h    = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)]),
            ln_f = _make_norm(config.use_rms_norm, config.n_embd),
        ))
        # Language model head (weight-tied to token embeddings — Qwen / GPT-2 style)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.transformer.wte.weight  # weight tying

        self._init_weights()
        n_params = sum(p.numel() for p in self.parameters())
        print(f"[architecture] GPT model: {n_params:,} parameters")

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = input_ids.shape
        assert T <= self.config.context_length, f"Sequence too long: {T}"

        pos = torch.arange(T, device=input_ids.device)
        x = self.transformer.drop(
            self.transformer.wte(input_ids) + self.transformer.wpe(pos)
        )
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)   # B, T, vocab_size

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def get_next_token_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return logits for the next token only (for generation)."""
        logits, _ = self(input_ids[:, -self.config.context_length:])
        return logits[:, -1, :]   # B, vocab_size


# ---------------------------------------------------------------------------
# Preset configs (GPT-family sizes)
# ---------------------------------------------------------------------------

def tiny_gpt(vocab_size: int) -> GPT:
    return GPT(GPTConfig(vocab_size=vocab_size, n_layer=2, n_head=2, n_embd=64, context_length=64))

def small_gpt(vocab_size: int) -> GPT:
    return GPT(GPTConfig(vocab_size=vocab_size, n_layer=4, n_head=4, n_embd=128, context_length=128))

def gemma_style_gpt(vocab_size: int) -> GPT:
    """RMSNorm variant — Gemma / LLaMA / Qwen flavour."""
    return GPT(GPTConfig(vocab_size=vocab_size, n_layer=4, n_head=4, n_embd=128,
                         context_length=128, use_rms_norm=True))
