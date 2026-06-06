"""
posttraining/__init__.py
========================
Post-Training Pipeline (SFT + RLHF)

- Supervised Fine-Tuning (SFT): real training loop on instruction pairs
- Reward Model: simulated scorer for preference learning
- PPO / RLHF: simulated policy optimisation loop
"""

import random
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from architecture import GPT, GPTConfig
from tokenization import BPETokenizer


# ---------------------------------------------------------------------------
# SFT Dataset
# ---------------------------------------------------------------------------

@dataclass
class InstructionSample:
    instruction: str
    response: str


class SFTDataset(Dataset):
    """
    Turns instruction-response pairs into (input_ids, target_ids) tensors
    for causal language model fine-tuning.

    The model sees: <bos> instruction <sep> response <eos>
    Loss is computed only on the response tokens (masked loss).
    """

    SEP = " ### Response: "

    def __init__(
        self,
        samples: list[InstructionSample],
        tokenizer: BPETokenizer,
        max_length: int = 128,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = self._build(samples)

    def _build(self, samples: list[InstructionSample]) -> list[dict]:
        records = []
        for s in samples:
            prompt = f"### Instruction: {s.instruction}{self.SEP}"
            full = prompt + s.response
            prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            full_ids   = self.tokenizer.encode(full,  add_special_tokens=True)

            # Truncate / pad
            full_ids = full_ids[: self.max_length]
            pad_id = self.tokenizer.vocab[self.tokenizer.PAD]
            padding = [pad_id] * (self.max_length - len(full_ids))
            padded = full_ids + padding

            # Create labels: -100 for prompt tokens (no loss), token ids for response
            labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
            labels = labels[: self.max_length]
            labels += [-100] * (self.max_length - len(labels))

            records.append({
                "input_ids": torch.tensor(padded, dtype=torch.long),
                "labels":    torch.tensor(labels, dtype=torch.long),
            })
        return records

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


# ---------------------------------------------------------------------------
# SFT Trainer
# ---------------------------------------------------------------------------

class SFTTrainer:
    """Supervised fine-tuning on instruction-response pairs."""

    def __init__(
        self,
        model: GPT,
        tokenizer: BPETokenizer,
        lr: float = 3e-4,
        batch_size: int = 4,
        epochs: int = 3,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.optimizer = optim.AdamW(model.parameters(), lr=lr)
        self.batch_size = batch_size
        self.epochs = epochs

    def train(self, samples: list[InstructionSample]) -> list[float]:
        dataset = SFTDataset(samples, self.tokenizer, max_length=self.model.config.context_length)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        losses = []

        print(f"[sft] Fine-tuning on {len(dataset)} samples for {self.epochs} epochs …")
        self.model.train()
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for batch in loader:
                input_ids = batch["input_ids"]
                labels    = batch["labels"]

                # Shift targets for causal LM
                logits, _ = self.model(input_ids)
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()

                loss = nn.CrossEntropyLoss(ignore_index=-100)(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                )
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                epoch_loss += loss.item()

            avg = epoch_loss / max(len(loader), 1)
            losses.append(avg)
            print(f"  Epoch {epoch + 1}/{self.epochs} — loss: {avg:.4f}")

        return losses


# ---------------------------------------------------------------------------
# Reward Model (Simulated)
# ---------------------------------------------------------------------------

class RewardModel:
    """
    Simulated reward model for preference learning.

    In a real system this would be a fine-tuned LM trained on human preference
    pairs (chosen vs rejected) using a ranking / Bradley-Terry loss.

    This simulation uses heuristic signals:
    - response length (not too short, not too long)
    - keyword quality (presence of informative words)
    - avoidance of harmful patterns
    """

    POSITIVE_KEYWORDS = [
        "because", "therefore", "specifically", "for example",
        "in summary", "the reason", "this means", "importantly",
    ]
    NEGATIVE_PATTERNS = ["idk", "dunno", "whatever", "...", "lol"]

    def score(self, prompt: str, response: str) -> float:
        score = 0.5  # baseline
        words = response.split()
        n = len(words)

        # Length preference: ~20–80 words is ideal
        if 20 <= n <= 80:
            score += 0.2
        elif n < 5:
            score -= 0.3
        elif n > 150:
            score -= 0.1

        # Informative keywords
        for kw in self.POSITIVE_KEYWORDS:
            if kw in response.lower():
                score += 0.05

        # Negative patterns
        for pat in self.NEGATIVE_PATTERNS:
            if pat in response.lower():
                score -= 0.15

        # Relevance: does response share keywords with prompt?
        prompt_words = set(prompt.lower().split())
        response_words = set(response.lower().split())
        overlap = len(prompt_words & response_words) / max(len(prompt_words), 1)
        score += min(overlap * 0.2, 0.2)

        return round(max(0.0, min(1.0, score)), 4)

    def compare(self, prompt: str, response_a: str, response_b: str) -> str:
        """Return 'A' or 'B' — the preferred response."""
        score_a = self.score(prompt, response_a)
        score_b = self.score(prompt, response_b)
        return "A" if score_a >= score_b else "B"


# ---------------------------------------------------------------------------
# RLHF / PPO Simulation
# ---------------------------------------------------------------------------

@dataclass
class RLHFStep:
    step: int
    prompt: str
    generated_response: str
    reward: float
    policy_loss: float   # simulated


class RLHFSimulator:
    """
    Simulates a PPO-based RLHF training loop.

    Real PPO-RLHF (as in InstructGPT / ChatGPT):
    1. Sample prompts from dataset
    2. Generate responses with the current policy (LM)
    3. Score with reward model
    4. Update policy to maximise reward − KL(policy ∥ reference)

    This simulation keeps the architecture intact while mocking the reward
    signal and the policy gradient update for pedagogical clarity.
    """

    def __init__(self, reward_model: RewardModel, kl_coeff: float = 0.1):
        self.rm = reward_model
        self.kl_coeff = kl_coeff

    def _simulate_policy_loss(self, reward: float, step: int) -> float:
        """Simulate PPO loss decreasing as reward increases."""
        base = max(0.0, 1.0 - reward)
        noise = random.gauss(0, 0.05)
        decay = 0.95 ** step
        return round(base * decay + noise, 4)

    def run(
        self,
        prompts: list[str],
        generate_fn,   # callable: (prompt) → response str
        n_steps: int = 5,
    ) -> list[RLHFStep]:
        print(f"[rlhf] Running simulated PPO for {n_steps} steps …")
        history: list[RLHFStep] = []
        for step in range(n_steps):
            prompt = random.choice(prompts)
            response = generate_fn(prompt)
            reward = self.rm.score(prompt, response)
            policy_loss = self._simulate_policy_loss(reward, step)
            record = RLHFStep(
                step=step + 1,
                prompt=prompt,
                generated_response=response,
                reward=reward,
                policy_loss=policy_loss,
            )
            history.append(record)
            print(f"  Step {step + 1}: reward={reward:.3f}  policy_loss={policy_loss:.4f}")
        return history
