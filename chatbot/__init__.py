"""
chatbot/__init__.py
===================
Chatbot Orchestrator

Ties together the full pipeline:
data → tokenization → architecture → generation → posttraining → evaluation

Provides an interactive multi-turn chat loop.
"""

from dataclasses import dataclass, field
from typing import Callable

import torch

from architecture import GPT, small_gpt
from tokenization import BPETokenizer
from generation import TextGenerator, GenerationConfig
from posttraining import RewardModel
from evaluation import bleu_score, rouge_l, perplexity


# ---------------------------------------------------------------------------
# Conversation memory
# ---------------------------------------------------------------------------

@dataclass
class Turn:
    role: str   # "user" | "assistant"
    content: str


@dataclass
class Conversation:
    turns: list[Turn] = field(default_factory=list)
    system_prompt: str = (
        "You are a helpful AI assistant. Answer clearly and concisely."
    )

    def add(self, role: str, content: str):
        self.turns.append(Turn(role=role, content=content))

    def format_prompt(self) -> str:
        """Format conversation history into a single string for the LM."""
        lines = [f"System: {self.system_prompt}"]
        for t in self.turns[-6:]:   # last 3 exchanges (sliding window)
            lines.append(f"{t.role.capitalize()}: {t.content}")
        lines.append("Assistant:")
        return "\n".join(lines)

    def last_assistant_response(self) -> str | None:
        for t in reversed(self.turns):
            if t.role == "assistant":
                return t.content
        return None


# ---------------------------------------------------------------------------
# Chatbot
# ---------------------------------------------------------------------------

class Chatbot:
    """
    Full chatbot pipeline with:
    - Multi-turn conversation memory
    - Configurable generation strategy
    - Live quality scoring (reward model + BLEU/ROUGE)
    - Optional response streaming simulation
    """

    DESIGN_NOTE = """
    Overall Chatbot Design:
    ┌─────────────┐    ┌──────────────┐    ┌──────────────┐
    │  User Input │ →  │  Tokenizer   │ →  │   GPT Model  │
    └─────────────┘    └──────────────┘    └──────────────┘
                                                   │
                              ┌────────────────────▼──────────────┐
                              │  Generation Strategy               │
                              │  (greedy / beam / top-k / top-p)  │
                              └────────────────────┬──────────────┘
                                                   │
                       ┌───────────────────────────▼──────────────┐
                       │  Post-Processing + Quality Scoring        │
                       │  (Reward Model, BLEU, ROUGE, Perplexity) │
                       └───────────────────────────────────────────┘
    """

    def __init__(
        self,
        model: GPT,
        tokenizer: BPETokenizer,
        generation_config: GenerationConfig | None = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.generator = TextGenerator(model, tokenizer)
        self.gen_config = generation_config or GenerationConfig(
            strategy="top_p", max_new_tokens=60, temperature=0.8, top_p=0.9
        )
        self.reward_model = RewardModel()
        self.conversation = Conversation()

    def _generate_response(self, prompt: str) -> str:
        return self.generator.generate(prompt, self.gen_config)

    def _score_response(self, user_input: str, response: str) -> dict:
        reward = self.reward_model.score(user_input, response)
        # Use the user input as a loose "reference" for BLEU/ROUGE
        bleu = bleu_score(user_input, response)
        rouge = rouge_l(user_input, response)
        return {"reward": reward, "bleu": bleu, "rouge_l": rouge}

    def chat(self, user_input: str, verbose_scores: bool = False) -> str:
        self.conversation.add("user", user_input)
        prompt = self.conversation.format_prompt()
        response = self._generate_response(prompt)

        if not response.strip():
            response = "I'm not sure how to respond to that."

        self.conversation.add("assistant", response)

        if verbose_scores:
            scores = self._score_response(user_input, response)
            print(
                f"  [quality] reward={scores['reward']:.3f}  "
                f"bleu={scores['bleu']:.3f}  rouge_l={scores['rouge_l']:.3f}"
            )
        return response

    def reset(self):
        self.conversation = Conversation()

    def set_strategy(self, strategy: str, **kwargs):
        """Swap generation strategy at runtime."""
        self.gen_config = GenerationConfig(strategy=strategy, **kwargs)

    def run_interactive(self):
        """Launch an interactive chat session in the terminal."""
        print("\n" + "═" * 55)
        print("  LLM Foundation Chatbot")
        print("  Type 'quit' to exit | 'reset' to clear history")
        print("  'strategy <name>' to switch decoding strategy")
        print("═" * 55)

        while True:
            try:
                user_input = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break

            if not user_input:
                continue
            if user_input.lower() == "quit":
                print("Goodbye!")
                break
            if user_input.lower() == "reset":
                self.reset()
                print("[Conversation reset]")
                continue
            if user_input.lower().startswith("strategy "):
                name = user_input.split(maxsplit=1)[1].strip()
                if name in ("greedy", "beam", "top_k", "top_p"):
                    self.set_strategy(name)
                    print(f"[Strategy switched to {name}]")
                else:
                    print("[Unknown strategy. Options: greedy, beam, top_k, top_p]")
                continue

            response = self.chat(user_input, verbose_scores=True)
            print(f"\nAssistant: {response}")
