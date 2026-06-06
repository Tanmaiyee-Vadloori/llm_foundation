"""
evaluation/__init__.py
======================
LLM Evaluation Suite

Covers:
- Traditional metrics: BLEU, ROUGE-L, perplexity
- Task-specific benchmarks: QA accuracy, instruction following
- Human evaluation simulation: Elo-style leaderboard
"""

import math
import random
from collections import Counter
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Traditional Metrics
# ---------------------------------------------------------------------------

def bleu_score(reference: str, hypothesis: str, max_n: int = 4) -> float:
    """
    Corpus-level BLEU score (simplified, single reference).
    Uses geometric mean of n-gram precisions with brevity penalty.
    """
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()

    if not hyp_tokens:
        return 0.0

    # Brevity penalty
    bp = min(1.0, math.exp(1 - len(ref_tokens) / max(len(hyp_tokens), 1)))

    precisions = []
    for n in range(1, max_n + 1):
        if len(hyp_tokens) < n:
            break
        hyp_ngrams = Counter(
            tuple(hyp_tokens[i: i + n]) for i in range(len(hyp_tokens) - n + 1)
        )
        ref_ngrams = Counter(
            tuple(ref_tokens[i: i + n]) for i in range(len(ref_tokens) - n + 1)
        )
        clipped = sum(min(cnt, ref_ngrams[ng]) for ng, cnt in hyp_ngrams.items())
        total = sum(hyp_ngrams.values())
        precisions.append(clipped / max(total, 1))

    if not precisions or all(p == 0 for p in precisions):
        return 0.0

    log_avg = sum(math.log(p + 1e-10) for p in precisions) / len(precisions)
    return round(bp * math.exp(log_avg), 4)


def rouge_l(reference: str, hypothesis: str) -> float:
    """
    ROUGE-L F1 score based on Longest Common Subsequence.
    """
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()
    m, n = len(ref_tokens), len(hyp_tokens)

    if m == 0 or n == 0:
        return 0.0

    # LCS dynamic programming
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_tokens[i - 1] == hyp_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[m][n]

    precision = lcs / n
    recall    = lcs / m
    if precision + recall == 0:
        return 0.0
    return round(2 * precision * recall / (precision + recall), 4)


def perplexity(loss: float) -> float:
    """Convert cross-entropy loss to perplexity."""
    return round(math.exp(loss), 2)


# ---------------------------------------------------------------------------
# Task-Specific Benchmarks (Simulated)
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkQuestion:
    question: str
    choices: list[str]
    correct_index: int   # 0-based
    category: str = "general"


class BenchmarkRunner:
    """
    Simulates MMLU / HellaSwag / TruthfulQA-style evaluation.

    In production, each question would be formatted and sent to the model,
    which would then pick the best answer based on log-probs.
    This simulation mimics that process with a probabilistic correctness model.
    """

    def __init__(self, model_accuracy: float = 0.65):
        """model_accuracy: simulated overall correct answer rate."""
        self.model_accuracy = model_accuracy

    def _simulate_model_answer(self, question: BenchmarkQuestion) -> int:
        """Simulate model choosing an answer index."""
        if random.random() < self.model_accuracy:
            return question.correct_index
        wrong = [i for i in range(len(question.choices)) if i != question.correct_index]
        return random.choice(wrong)

    def run(self, questions: list[BenchmarkQuestion]) -> dict:
        results_by_category: dict[str, list[bool]] = {}
        for q in questions:
            predicted = self._simulate_model_answer(q)
            correct = predicted == q.correct_index
            results_by_category.setdefault(q.category, []).append(correct)

        overall = []
        category_scores = {}
        for cat, results in results_by_category.items():
            acc = sum(results) / len(results)
            category_scores[cat] = round(acc, 3)
            overall.extend(results)

        return {
            "overall_accuracy": round(sum(overall) / max(len(overall), 1), 3),
            "per_category": category_scores,
            "n_questions": len(questions),
        }


# ---------------------------------------------------------------------------
# Human Evaluation & Elo Leaderboard
# ---------------------------------------------------------------------------

@dataclass
class ModelEntry:
    name: str
    elo: float = 1000.0
    wins: int = 0
    losses: int = 0
    draws: int = 0

    @property
    def games(self) -> int:
        return self.wins + self.losses + self.draws


class EloLeaderboard:
    """
    Elo-rating system for head-to-head model comparisons,
    mirroring LMSYS Chatbot Arena methodology.
    """

    K = 32   # Elo K-factor

    def __init__(self):
        self.models: dict[str, ModelEntry] = {}

    def add_model(self, name: str, initial_elo: float = 1000.0):
        self.models[name] = ModelEntry(name=name, elo=initial_elo)

    def _expected(self, elo_a: float, elo_b: float) -> float:
        return 1.0 / (1.0 + 10 ** ((elo_b - elo_a) / 400))

    def record_result(self, model_a: str, model_b: str, outcome: str):
        """
        outcome: 'A' (model A wins), 'B' (model B wins), 'draw'
        """
        a = self.models[model_a]
        b = self.models[model_b]
        ea = self._expected(a.elo, b.elo)
        eb = 1 - ea

        if outcome == "A":
            sa, sb = 1.0, 0.0
            a.wins += 1; b.losses += 1
        elif outcome == "B":
            sa, sb = 0.0, 1.0
            b.wins += 1; a.losses += 1
        else:
            sa, sb = 0.5, 0.5
            a.draws += 1; b.draws += 1

        a.elo += self.K * (sa - ea)
        b.elo += self.K * (sb - eb)

    def rankings(self) -> list[ModelEntry]:
        return sorted(self.models.values(), key=lambda m: m.elo, reverse=True)

    def print_leaderboard(self):
        print("\n╔══════════════════════════════════════════╗")
        print("║           LLM Leaderboard (Elo)          ║")
        print("╠══════════════════════════════════════════╣")
        for rank, m in enumerate(self.rankings(), 1):
            win_rate = m.wins / max(m.games, 1)
            print(f"║ #{rank:<2} {m.name:<20} Elo={m.elo:>6.0f}  WR={win_rate:.0%} ║")
        print("╚══════════════════════════════════════════╝")


# ---------------------------------------------------------------------------
# Convenience: sample benchmark questions
# ---------------------------------------------------------------------------

SAMPLE_QUESTIONS = [
    BenchmarkQuestion(
        "What is the primary purpose of the attention mechanism in Transformers?",
        ["Speed up training", "Allow tokens to attend to each other", "Reduce memory usage", "Add positional info"],
        correct_index=1, category="architecture",
    ),
    BenchmarkQuestion(
        "Which algorithm is Byte-Pair Encoding?",
        ["A compression algorithm", "A sorting algorithm", "A subword tokenisation algorithm", "A hashing algorithm"],
        correct_index=2, category="tokenization",
    ),
    BenchmarkQuestion(
        "What does RLHF stand for?",
        ["Recursive Learning from Human Feedback", "Reinforcement Learning from Human Feedback",
         "Reward Learning for Human Features", "Rapid Learning from Human Facts"],
        correct_index=1, category="posttraining",
    ),
    BenchmarkQuestion(
        "Top-p sampling selects from tokens until:",
        ["k tokens are selected", "cumulative probability reaches p", "temperature drops to p", "entropy exceeds p"],
        correct_index=1, category="generation",
    ),
    BenchmarkQuestion(
        "Which is NOT a data cleaning heuristic used in FineWeb/RefinedWeb?",
        ["Min word count filter", "Symbol-to-word ratio", "Gradient clipping", "Duplicate line removal"],
        correct_index=2, category="data",
    ),
]
