# LLM Foundation

> An end-to-end Large Language Model pipeline built from scratch in Python — covering every stage from raw data collection to a working conversational chatbot.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?style=flat-square&logo=pytorch)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![Level](https://img.shields.io/badge/Level-Intermediate-orange?style=flat-square)

---

## Table of Contents

- [Overview](#overview)
- [Pipeline at a Glance](#pipeline-at-a-glance)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Module Reference](#module-reference)
  - [data/ — Pre-Training Data Pipeline](#data----pre-training-data-pipeline)
  - [tokenization/ — Byte-Pair Encoding](#tokenization----byte-pair-encoding)
  - [architecture/ — GPT-Style Transformer](#architecture----gpt-style-transformer)
  - [generation/ — Text Generation Strategies](#generation----text-generation-strategies)
  - [posttraining/ — SFT + RLHF Pipeline](#posttraining----sft--rlhf-pipeline)
  - [evaluation/ — Evaluation Suite](#evaluation----evaluation-suite)
  - [chatbot/ — Conversational Interface](#chatbot----conversational-interface)
  - [utils/ — Shared Helpers](#utils----shared-helpers)
- [Dependencies](#dependencies)
- [Extending the Project](#extending-the-project)
- [Key Concepts for Interviews](#key-concepts-for-interviews)
- [License](#license)

---

## Overview

**LLM Foundation** is a modular, intermediate-level Python project that implements the complete lifecycle of a Large Language Model — from raw data collection through tokenization, architecture, training, alignment, and evaluation, to a working conversational chatbot.

Every module maps directly to a core concept in modern LLM research and engineering:

- **Real implementations** are used wherever pedagogically meaningful — the BPE tokenizer, Transformer architecture, and all four generation strategies are built from scratch.
- **Simulated interfaces** are used for RLHF and evaluation — they have the correct structure and APIs without requiring days of GPU compute.

The project is designed for learning and portfolio use. After completing it, you will be able to explain how every stage of an LLM pipeline works — from data heuristics to Elo leaderboards — with code to back it up.

---

## Pipeline at a Glance

| Stage | Module | Concepts Covered | Implementation |
|---|---|---|---|
| 1 — Pre-training data | `data/` | Web crawling, Common Crawl, RefinedWeb / Dolma / FineWeb cleaning heuristics | Real |
| 2 — Tokenization | `tokenization/` | Byte-Pair Encoding (BPE) from scratch, encode / decode, vocabulary | Real |
| 3 — Architecture | `architecture/` | Transformer blocks, causal self-attention, GPT family, RMSNorm (Gemma/Qwen), weight tying | Real (PyTorch) |
| 4 — Text generation | `generation/` | Greedy search, beam search, top-k sampling, top-p (nucleus) sampling, temperature, repetition penalty | Real |
| 5 — Post-training | `posttraining/` | Supervised Fine-Tuning (SFT), reward modelling, PPO / RLHF loop | SFT real · RLHF simulated |
| 6 — Evaluation | `evaluation/` | BLEU, ROUGE-L, perplexity, MMLU-style benchmarks, Elo leaderboard (Chatbot Arena) | Simulated |
| 7 — Chatbot | `chatbot/` | Multi-turn conversation, sliding window context, runtime strategy switching | Real |

---

## Quick Start

### Prerequisites

- Python 3.10 or higher (3.12 recommended)
- A virtual environment (`venv` or `conda`)
- 4 GB RAM minimum — no GPU required

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/llm-foundation.git
cd llm-foundation

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

# 3. Install dependencies
python -m pip install -r requirements.txt

# 4. Run the full pipeline
python main.py

# 5. Launch interactive chat
python main.py --interactive
```

### Expected output

```
🚀  LLM Foundation Pipeline  |  device=cpu

─────────────────────────────────────────────────────
  1. Pre-Training Data Pipeline
─────────────────────────────────────────────────────
[data] Collected 100 docs → 17 after cleaning

─────────────────────────────────────────────────────
  2. BPE Tokenizer Training
─────────────────────────────────────────────────────
[tokenizer] Vocabulary size: 223

  ...

  ✅  Full pipeline complete!
```

---

## Project Structure

```
llm_foundation/
├── main.py                  # Full pipeline runner (entry point)
├── requirements.txt         # Python dependencies
├── README.md
│
├── data/                    # Stage 1 — Pre-training data
│   └── __init__.py          #   WebCrawler, CommonCrawlSimulator, DataCleaner
│
├── tokenization/            # Stage 2 — Tokenization
│   └── __init__.py          #   BPETokenizer (train, encode, decode, save, load)
│
├── architecture/            # Stage 3 — Model architecture
│   └── __init__.py          #   GPT, CausalSelfAttention, RMSNorm, preset configs
│
├── generation/              # Stage 4 — Text generation
│   └── __init__.py          #   TextGenerator, greedy / beam / top-k / top-p
│
├── posttraining/            # Stage 5 — Post-training alignment
│   └── __init__.py          #   SFTTrainer, RewardModel, RLHFSimulator
│
├── evaluation/              # Stage 6 — Evaluation
│   └── __init__.py          #   BLEU, ROUGE-L, perplexity, BenchmarkRunner, EloLeaderboard
│
├── chatbot/                 # Stage 7 — Chatbot
│   └── __init__.py          #   Chatbot, Conversation, multi-turn loop
│
├── chatbot_gpt2.py          # Drop-in GPT-2 chatbot (HuggingFace)
└── utils/                   # Shared helpers
    └── __init__.py          #   set_seed, timer, count_parameters, make_batch
```

---

## Module Reference

### `data/` — Pre-Training Data Pipeline

Implements both stages of real-world LLM data preparation: collection and cleaning.

#### Data Collection

| Class | Description |
|---|---|
| `WebCrawler` | Visits seed URLs, extracts body text, follows same-domain links. Simulates manual corpus curation. |
| `CommonCrawlSimulator` | Streams documents from a mock Common Crawl shard. In production, this would read real WARC files from S3. |
| `Document` | Dataclass holding URL, cleaned text, source label, word count, and MD5 fingerprint. |

#### Data Cleaning — RefinedWeb / Dolma / FineWeb heuristics

| Filter | Description | Real-world reference |
|---|---|---|
| Min / max word count | Removes documents that are too short (boilerplate) or too long (concatenated files) | Gopher quality signals |
| Mean word length | Removes documents where average word length is outside [3, 10] — filters garbled text | RefinedWeb |
| Symbol-to-word ratio | Removes documents with excessive punctuation or code fragments | Dolma |
| Duplicate line fraction | Removes documents where >30% of lines are repeated — filters SEO spam | FineWeb |
| Exact deduplication | MD5 fingerprint deduplication across the full corpus | C4 / MassiveText |

> **Interview tip:** Data quality matters more than data quantity. A 1T token dataset with 30% noise trains worse than a 300B token clean dataset. This is the core insight behind FineWeb, Dolma, and RefinedWeb.

---

### `tokenization/` — Byte-Pair Encoding

Implements BPE from first principles — the same algorithm used in GPT-2, GPT-4, and LLaMA tokenizers.

#### Algorithm

**Training:**
1. Pre-tokenize text into words using a GPT-2-style regex.
2. Represent each word as a tuple of characters with an end-of-word marker: `transform → (t, r, a, n, s, f, o, r, m, </w>)`
3. Count all adjacent character pairs across the corpus.
4. Merge the most frequent pair into a new token. Repeat until vocabulary size is reached.

**Inference:**
- Apply learned merge rules greedily to new text.
- Look up each resulting subword in the vocabulary. Unknown subwords map to `<unk>`.

#### Key API

```python
from tokenization import BPETokenizer

# Train from scratch
tokenizer = BPETokenizer(vocab_size=500).train(corpus)

# Encode and decode
ids     = tokenizer.encode("the transformer uses self-attention")
text    = tokenizer.decode(ids)

# Save and reload
tokenizer.save("tokenizer.json")
tokenizer = BPETokenizer.load("tokenizer.json")
```

> **Interview tip:** BPE is a compression algorithm repurposed for tokenization. The vocabulary size is a hyperparameter — too small means more tokens per word (slower inference); too large means rare tokens that are never seen during training. GPT-4 uses ~100,000 tokens.

---

### `architecture/` — GPT-Style Transformer (PyTorch)

Implements the full GPT architecture in PyTorch, with optional design choices from Gemma, Qwen, and LLaMA.

#### Components

| Class | Description | Design reference |
|---|---|---|
| `CausalSelfAttention` | Multi-head causal self-attention. Fused QKV projection. Lower-triangular causal mask. Scaled dot-product. | GPT-2 / GPT-3 |
| `FeedForward` | Two-layer MLP with GELU activation and 4× hidden dimension expansion. | GPT-2 |
| `RMSNorm` | Root Mean Square Normalisation — numerically simpler than LayerNorm, no mean subtraction. | Gemma, LLaMA, Qwen |
| `TransformerBlock` | Pre-norm block: `x = x + Attn(Norm(x))`, `x = x + FFN(Norm(x))`. | GPT-2 (pre-norm) |
| `GPT` | Full model: token embeddings + positional embeddings + N blocks + final norm + LM head. Weight-tied. | GPT-2 / Qwen |

#### Architecture diagram

```
Input tokens
     │
     ▼
Token Embeddings + Positional Embeddings
     │
     ▼  ┌─────────────────────────────────┐
     │  │  TransformerBlock × N           │
     │  │                                 │
     │  │  x = x + Attention(LayerNorm(x))│
     │  │  x = x + FFN(LayerNorm(x))      │
     │  └─────────────────────────────────┘
     │
     ▼
Final LayerNorm
     │
     ▼
LM Head (Linear → vocab logits)
     │
     ▼
Next token probabilities
```

#### Preset configurations

| Config | Layers | Heads | Embedding dim | Parameters |
|---|---|---|---|---|
| `tiny_gpt()` | 2 | 2 | 64 | ~50K |
| `small_gpt()` | 4 | 4 | 128 | ~834K |
| `gemma_style_gpt()` | 4 | 4 | 128 | ~833K (RMSNorm) |

> **Interview tip:** Weight tying shares weights between the input embedding matrix and the output LM head. This reduces parameters and regularises training. The intuition: a token likely to appear as input is also likely to appear as output. Used in GPT-2, PaLM, and Qwen.

---

### `generation/` — Text Generation Strategies

All four major decoding algorithms are implemented from scratch in `TextGenerator`.

#### Strategy comparison

| Strategy | How it works | Best for | Drawback |
|---|---|---|---|
| Greedy search | Always picks the highest-probability next token. | Speed, deterministic output | Repetitive — gets stuck in loops |
| Beam search | Maintains N candidate sequences; picks the highest-scoring complete sequence. | Translation, summarisation | Slow; can be overly generic |
| Top-k sampling | Samples randomly from the top K tokens by probability. | Creative text | Fixed cutoff — may include bad tokens or miss good ones |
| Top-p (nucleus) | Samples from the smallest set of tokens whose cumulative probability ≥ p. | Chatbots, dialogue | Slightly more complex; p requires tuning |

#### Usage

```python
from generation import TextGenerator, GenerationConfig

generator = TextGenerator(model, tokenizer)

# Greedy
output = generator.generate("the attention mechanism",
    GenerationConfig(strategy="greedy", max_new_tokens=30))

# Top-p with temperature
output = generator.generate("the attention mechanism",
    GenerationConfig(strategy="top_p", max_new_tokens=50,
                     temperature=0.8, top_p=0.9, repetition_penalty=1.2))

# Beam search
output = generator.generate("the attention mechanism",
    GenerationConfig(strategy="beam", max_new_tokens=30, num_beams=4))
```

> **Interview tip:** Top-p is preferred over top-k in production because the nucleus size adapts dynamically. When the model is confident, the nucleus is small (1–2 tokens). When uncertain, it expands. Top-k always considers exactly K candidates regardless of the distribution's shape.

---

### `posttraining/` — SFT + RLHF Pipeline

Post-training teaches a pre-trained model to follow instructions and align with human preferences.

#### Supervised Fine-Tuning (SFT) — real implementation

`SFTDataset` formats instruction-response pairs as:

```
<bos> ### Instruction: {instruction} ### Response: {response} <eos>
```

Loss is **masked** — computed only on response tokens, not the instruction. This prevents the model from optimising prompt memorisation.

```python
from posttraining import SFTTrainer, InstructionSample

samples = [
    InstructionSample("What is tokenization?",
                      "Tokenization converts text into subword tokens using BPE."),
    InstructionSample("Explain self-attention.",
                      "Self-attention allows every token to attend to every other token."),
]

trainer = SFTTrainer(model, tokenizer, lr=3e-4, batch_size=4, epochs=3)
losses  = trainer.train(samples)
```

#### Reward Model — simulated

In production, a reward model is a fine-tuned LM trained on human preference pairs (chosen vs rejected) using a Bradley-Terry ranking loss. This implementation uses heuristic signals as a proxy:

- Response length preference (20–80 words is optimal)
- Informative keyword presence (`because`, `therefore`, `specifically`…)
- Negative pattern penalty (`idk`, `lol`, `whatever`…)
- Prompt-response keyword overlap (relevance proxy)

#### RLHF / PPO Loop — simulated

The real PPO-RLHF loop (InstructGPT / ChatGPT):

```
Sample prompt → Generate response → Score with reward model
    → Update policy to maximise (reward − β · KL(policy ∥ reference))
```

This project simulates the loop with the correct interfaces, mocking the gradient update step.

> **Interview tip:** The KL penalty prevents reward hacking — the policy cannot drift so far from the supervised pre-trained model that it produces high-reward but incoherent text. This constraint is why RLHF produces aligned responses rather than degenerate outputs.

---

### `evaluation/` — Evaluation Suite

#### Traditional metrics

| Metric | What it measures | Formula | Limitation |
|---|---|---|---|
| BLEU | N-gram precision overlap between hypothesis and reference | Geometric mean of 1–4 gram precisions × brevity penalty | Doesn't capture semantics; penalises valid paraphrases |
| ROUGE-L | Recall-oriented overlap via longest common subsequence | F1 of LCS / reference length and LCS / hypothesis length | Surface-level only |
| Perplexity | How surprised the model is by a sequence | `exp(cross-entropy loss)` | Lower is better but doesn't measure helpfulness |

#### Task-specific benchmarks

`BenchmarkRunner` simulates MMLU / HellaSwag / TruthfulQA-style multiple-choice evaluation. In production the model would compare log-probabilities of each answer choice. The runner reports overall accuracy and per-category breakdown.

#### Elo leaderboard

`EloLeaderboard` implements the Elo rating system used by [Chatbot Arena (LMSYS)](https://chat.lmsys.org). Models update after each pairwise comparison:

```
Δ rating = K × (outcome − expected_outcome)
expected = 1 / (1 + 10^((rating_B − rating_A) / 400))
```

> **Interview tip:** Traditional metrics like BLEU are cheap but weakly correlated with human preference. The field has moved toward LLM-as-judge (using a strong model to score outputs) and Elo-based human evaluation — both are more expensive but far more reliable.

---

### `chatbot/` — Conversational Interface

Orchestrates the full pipeline into a usable chatbot.

| Component | Responsibility |
|---|---|
| `Conversation` | Stores turn history. Applies a sliding window (last 3 exchanges) to fit the model's context length. |
| `Chatbot.chat()` | Formats history → generates response → scores with reward model → returns text. |
| `Chatbot.set_strategy()` | Swaps generation strategy at runtime without restarting the session. |
| `Chatbot.run_interactive()` | Terminal REPL. Commands: `quit`, `reset`, `strategy <name>`. |

```python
from chatbot import Chatbot
from generation import GenerationConfig

bot = Chatbot(model, tokenizer,
              generation_config=GenerationConfig(strategy="top_p", max_new_tokens=80))

response = bot.chat("What is a language model?", verbose_scores=True)
# [quality] reward=0.720  bleu=0.031  rouge_l=0.058

bot.set_strategy("beam", max_new_tokens=40, num_beams=4)
bot.reset()
```

> **Note:** Because the model is tiny and trained on minimal data, responses will be incoherent. The architecture is correct — coherent output requires a pre-trained backbone. See [chatbot_gpt2.py](#swap-in-a-pre-trained-model-gpt-2) for GPT-2 integration.

---

### `utils/` — Shared Helpers

| Function | Description |
|---|---|
| `set_seed(seed)` | Fixes random seeds for Python, NumPy, and PyTorch for reproducible experiments. |
| `timer(label)` | Context manager that prints elapsed time for any code block. |
| `count_parameters(model)` | Returns a human-readable parameter count string (`833.7K`, `1.2M`). |
| `print_section(title)` | Draws a section header in the terminal. |
| `make_batch(texts, tokenizer, max_length)` | Tokenises and pads a list of texts into a batch tensor. |

---

## Dependencies

| Package | Version | Used by | Purpose |
|---|---|---|---|
| `torch` | ≥ 2.0 | architecture, generation, posttraining | Neural network framework |
| `numpy` | ≥ 2.0 | utils, generation | Numerical array operations |
| `regex` | ≥ 2023 | tokenization | GPT-2-style pre-tokenization regex |
| `requests` | ≥ 2.31 | data | HTTP client for web crawler |
| `beautifulsoup4` | ≥ 4.12 | data | HTML parsing for text extraction |
| `tqdm` | ≥ 4.66 | all | Progress bars |
| `rich` | ≥ 13 | all | Colourful terminal output |

> **Compatibility note:** Use `numpy>=2.0.0`. NumPy 2.x has ABI changes that conflict with packages compiled against NumPy 1.x. If you see a NumPy compatibility warning, ensure all packages are installed into an isolated virtual environment with `python -m pip install -r requirements.txt`.

---

## Extending the Project

### Swap in a Pre-Trained Model (GPT-2)

The project ships with `chatbot_gpt2.py` — a drop-in replacement using HuggingFace GPT-2 through the same `TextGenerator`, `RewardModel`, and `Chatbot` interfaces. No changes to any other module required.

```bash
pip install transformers
python chatbot_gpt2.py
```

Available model sizes:

| Model | Parameters | Quality |
|---|---|---|
| `gpt2` | 117M | Good for demo |
| `gpt2-medium` | 345M | Noticeably better |
| `gpt2-large` | 774M | Best of the GPT-2 family |

Change the model name at the bottom of `chatbot_gpt2.py`:

```python
chatbot = GPT2Chatbot(model_name="gpt2-medium")
```

### Use a Real Dataset

```python
from datasets import load_dataset
import itertools

ds     = load_dataset("allenai/c4", "en", split="train", streaming=True)
corpus = [row["text"] for row in itertools.islice(ds, 10_000)]
```

Replace the simulated corpus in `main.py` with real C4, OpenWebText, or FineWeb data. The tokenizer and model are already compatible.

### Scale the Model

Edit `GPTConfig` in `architecture/__init__.py`:

| Config | Layers | Heads | Dim | Comparable to |
|---|---|---|---|---|
| tiny | 2 | 2 | 64 | Research toy |
| small (default) | 4 | 4 | 128 | Custom |
| GPT-2 scale | 12 | 12 | 768 | GPT-2 (117M) |
| GPT-2 Medium scale | 24 | 16 | 1024 | GPT-2 Medium (345M) |

---

## Key Concepts for Interviews

### Pre-training vs fine-tuning

Pre-training learns general language patterns from massive unlabelled corpora by predicting the next token. Fine-tuning adapts the model to a specific behaviour using labelled instruction pairs. SFT is the first fine-tuning step; RLHF refines alignment further.

### Why BPE?

BPE balances coverage (rare words get split into known subwords) with efficiency (common words stay as single tokens). Character-level models are too slow; word-level models cannot handle unseen words. BPE sits in between and is the dominant approach in all major LLMs.

### Why causal masking?

The model must only attend to past tokens during training — it cannot see the future. The lower-triangular mask enforces this, ensuring the model learns to predict token `t+1` from tokens `0..t` without cheating.

### Why top-p over top-k?

Top-p adapts the nucleus size to the model's confidence at each step. When the model is confident, the nucleus is small. When uncertain, it expands. Top-k always considers exactly K candidates regardless of how concentrated or spread out the probability distribution is.

### Why is BLEU insufficient?

BLEU measures surface-level n-gram overlap. Two responses with identical meaning but different wording can score 0. Modern evaluation uses semantic similarity models, LLM-as-judge, or human preference collected via Elo — all more expensive but far more reliable signal.

### Why does RLHF need a KL penalty?

Without the KL divergence penalty between the policy and the reference model, the model can exploit the reward model — producing text that scores high on the reward metric but is nonsensical or harmful. The KL term keeps the policy close enough to the original pre-trained distribution to remain coherent.

---

## License

MIT License — free to use, modify, and distribute for any purpose.

---

*Built as a learning project covering the full LLM curriculum — from raw data collection to a conversational chatbot.*
