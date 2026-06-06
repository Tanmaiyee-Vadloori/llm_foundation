"""
generation/__init__.py
======================
Text Generation Strategies

Real implementations of all major decoding algorithms:
- Greedy search
- Beam search
- Top-k sampling
- Top-p (nucleus) sampling
- Temperature scaling
"""

import torch
import torch.nn.functional as F
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from architecture import GPT
    from tokenization import BPETokenizer


@dataclass
class GenerationConfig:
    max_new_tokens: int = 50
    strategy: str = "greedy"       # greedy | beam | top_k | top_p
    temperature: float = 1.0
    top_k: int = 50
    top_p: float = 0.9
    num_beams: int = 4             # only for beam search
    repetition_penalty: float = 1.0


class TextGenerator:
    """
    Wraps a GPT model and applies the requested decoding strategy.
    """

    def __init__(self, model: "GPT", tokenizer: "BPETokenizer"):
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _apply_temperature(self, logits: torch.Tensor, temperature: float) -> torch.Tensor:
        if temperature == 1.0:
            return logits
        return logits / max(temperature, 1e-8)

    def _apply_repetition_penalty(
        self, logits: torch.Tensor, generated: list[int], penalty: float
    ) -> torch.Tensor:
        if penalty == 1.0 or not generated:
            return logits
        for token_id in set(generated):
            if logits[0, token_id] < 0:
                logits[0, token_id] *= penalty
            else:
                logits[0, token_id] /= penalty
        return logits

    # ------------------------------------------------------------------
    # Greedy search
    # ------------------------------------------------------------------

    def greedy_search(self, input_ids: torch.Tensor, config: GenerationConfig) -> list[int]:
        """Always pick the highest-probability next token."""
        generated = input_ids[0].tolist()
        for _ in range(config.max_new_tokens):
            ids = torch.tensor([generated], device=self.device)
            logits = self.model.get_next_token_logits(ids)
            logits = self._apply_repetition_penalty(logits.unsqueeze(0), generated, config.repetition_penalty).squeeze(0)
            next_token = logits.argmax(dim=-1).item()
            generated.append(next_token)
            if next_token == self.tokenizer.vocab.get(self.tokenizer.EOS, -1):
                break
        return generated[len(input_ids[0]):]

    # ------------------------------------------------------------------
    # Beam search
    # ------------------------------------------------------------------

    def beam_search(self, input_ids: torch.Tensor, config: GenerationConfig) -> list[int]:
        """
        Maintain `num_beams` candidate sequences ranked by cumulative log-prob.
        More expensive than greedy but produces higher-quality completions.
        """
        eos_id = self.tokenizer.vocab.get(self.tokenizer.EOS, -1)
        beam_size = config.num_beams
        # Each beam: (score, token_ids)
        beams: list[tuple[float, list[int]]] = [(0.0, input_ids[0].tolist())]
        completed: list[tuple[float, list[int]]] = []

        for _ in range(config.max_new_tokens):
            candidates: list[tuple[float, list[int]]] = []
            for score, seq in beams:
                ids = torch.tensor([seq], device=self.device)
                logits = self.model.get_next_token_logits(ids)
                log_probs = F.log_softmax(logits, dim=-1)
                top_log_probs, top_tokens = log_probs.topk(beam_size)
                for lp, tok in zip(top_log_probs[0].tolist(), top_tokens[0].tolist()):
                    candidates.append((score + lp, seq + [tok]))

            # Keep top beam_size
            candidates.sort(key=lambda x: x[0], reverse=True)
            beams = []
            for score, seq in candidates[:beam_size]:
                if seq[-1] == eos_id:
                    completed.append((score / len(seq), seq))  # length-normalize
                else:
                    beams.append((score, seq))
            if not beams:
                break

        if completed:
            best = max(completed, key=lambda x: x[0])[1]
        else:
            best = max(beams, key=lambda x: x[0])[1]
        return best[len(input_ids[0]):]

    # ------------------------------------------------------------------
    # Top-k sampling
    # ------------------------------------------------------------------

    def top_k_sampling(self, input_ids: torch.Tensor, config: GenerationConfig) -> list[int]:
        """Sample from the k highest-probability tokens."""
        generated = input_ids[0].tolist()
        eos_id = self.tokenizer.vocab.get(self.tokenizer.EOS, -1)

        for _ in range(config.max_new_tokens):
            ids = torch.tensor([generated], device=self.device)
            logits = self.model.get_next_token_logits(ids)
            logits = self._apply_temperature(logits, config.temperature)
            logits = self._apply_repetition_penalty(
                logits.unsqueeze(0), generated, config.repetition_penalty
            ).squeeze(0)

            # Zero out all but top-k
            top_k = min(config.top_k, logits.size(-1))
            values, _ = logits.topk(top_k)
            threshold = values[..., -1, None]
            logits = logits.masked_fill(logits < threshold, float("-inf"))

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).item()
            generated.append(next_token)
            if next_token == eos_id:
                break

        return generated[len(input_ids[0]):]

    # ------------------------------------------------------------------
    # Top-p (nucleus) sampling
    # ------------------------------------------------------------------

    def top_p_sampling(self, input_ids: torch.Tensor, config: GenerationConfig) -> list[int]:
        """
        Sample from the smallest set of tokens whose cumulative probability ≥ p.
        More adaptive than top-k as it adjusts the candidate set dynamically.
        """
        generated = input_ids[0].tolist()
        eos_id = self.tokenizer.vocab.get(self.tokenizer.EOS, -1)

        for _ in range(config.max_new_tokens):
            ids = torch.tensor([generated], device=self.device)
            logits = self.model.get_next_token_logits(ids).squeeze(0)  # [vocab]
            logits = self._apply_temperature(logits, config.temperature)
            logits = self._apply_repetition_penalty(
                logits.unsqueeze(0), generated, config.repetition_penalty
            ).squeeze(0)  # [vocab]

            sorted_logits, sorted_indices = logits.sort(descending=True)
            cumulative_probs = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)

            # Remove tokens once cumulative probability exceeds p (keep first token always)
            remove_mask = cumulative_probs > config.top_p
            remove_mask[0] = False   # always keep highest prob token
            sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))

            # Scatter back to original ordering
            logits = torch.full_like(sorted_logits, float("-inf"))
            logits.scatter_(0, sorted_indices, sorted_logits)

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).item()
            generated.append(next_token)
            if next_token == eos_id:
                break

        return generated[len(input_ids[0]):]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(self, prompt: str, config: GenerationConfig | None = None) -> str:
        config = config or GenerationConfig()
        self.model.eval()

        input_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        input_tensor = torch.tensor([input_ids], device=self.device)

        strategy_map = {
            "greedy": self.greedy_search,
            "beam":   self.beam_search,
            "top_k":  self.top_k_sampling,
            "top_p":  self.top_p_sampling,
        }
        fn = strategy_map.get(config.strategy, self.greedy_search)
        new_token_ids = fn(input_tensor, config)
        return self.tokenizer.decode(new_token_ids)
