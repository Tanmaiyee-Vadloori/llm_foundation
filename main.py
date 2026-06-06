"""
main.py
=======
Full LLM Foundation Pipeline Demo

Runs every module in sequence:
1. Data collection & cleaning
2. BPE tokenizer training
3. GPT model construction
4. Text generation (all strategies)
5. SFT fine-tuning
6. RLHF simulation
7. Evaluation (BLEU, ROUGE, perplexity, benchmark, leaderboard)
8. Chatbot demo
"""

import sys
import torch

# Add project root to path
sys.path.insert(0, ".")

from utils import set_seed, timer, print_section, count_parameters
from data import build_dataset
from tokenization import BPETokenizer
from architecture import small_gpt, gemma_style_gpt
from generation import TextGenerator, GenerationConfig
from posttraining import SFTTrainer, InstructionSample, RewardModel, RLHFSimulator
from evaluation import (
    bleu_score, rouge_l, perplexity,
    BenchmarkRunner, EloLeaderboard,
    SAMPLE_QUESTIONS,
)
from chatbot import Chatbot


def main():
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n🚀  LLM Foundation Pipeline  |  device={device}")

    # -----------------------------------------------------------------------
    # 1. DATA
    # -----------------------------------------------------------------------
    print_section("1. Pre-Training Data Pipeline")
    with timer("data collection + cleaning"):
        documents = build_dataset(n_common_crawl=100)
    corpus = [doc.text for doc in documents]
    print(f"    Corpus: {len(corpus)} documents  |  "
          f"~{sum(len(d.split()) for d in corpus):,} words")

    # -----------------------------------------------------------------------
    # 2. TOKENIZATION
    # -----------------------------------------------------------------------
    print_section("2. BPE Tokenizer Training")
    with timer("tokenizer training"):
        tokenizer = BPETokenizer(vocab_size=300).train(corpus)

    sample_text = "the transformer uses self-attention"
    ids = tokenizer.encode(sample_text)
    decoded = tokenizer.decode(ids)
    print(f"    Input  : {sample_text}")
    print(f"    Encoded: {ids}")
    print(f"    Decoded: {decoded}")

    # -----------------------------------------------------------------------
    # 3. ARCHITECTURE
    # -----------------------------------------------------------------------
    print_section("3. Model Architecture (GPT-style)")
    vocab_size = len(tokenizer.vocab)
    model = small_gpt(vocab_size).to(device)
    model_gemma = gemma_style_gpt(vocab_size).to(device)
    print(f"    GPT model params    : {count_parameters(model)}")
    print(f"    Gemma-style params  : {count_parameters(model_gemma)}")

    # -----------------------------------------------------------------------
    # 4. GENERATION
    # -----------------------------------------------------------------------
    print_section("4. Text Generation Strategies")
    generator = TextGenerator(model, tokenizer)
    prompt = "the attention mechanism"

    for strategy in ["greedy", "top_k", "top_p"]:
        cfg = GenerationConfig(
            strategy=strategy,
            max_new_tokens=20,
            temperature=0.8,
            top_k=30,
            top_p=0.9,
        )
        output = generator.generate(prompt, cfg)
        print(f"    [{strategy:<7}] → {output!r}")

    # Beam search
    cfg_beam = GenerationConfig(strategy="beam", max_new_tokens=15, num_beams=3)
    beam_out = generator.generate(prompt, cfg_beam)
    print(f"    [beam   ] → {beam_out!r}")

    # -----------------------------------------------------------------------
    # 5. SFT
    # -----------------------------------------------------------------------
    print_section("5. Supervised Fine-Tuning (SFT)")
    sft_samples = [
        InstructionSample("What is tokenization?",
                          "Tokenization converts raw text into subword tokens using algorithms like BPE."),
        InstructionSample("Explain self-attention.",
                          "Self-attention allows every token to attend to every other token in the sequence."),
        InstructionSample("What is RLHF?",
                          "Reinforcement Learning from Human Feedback aligns language models with human preferences."),
        InstructionSample("How does beam search work?",
                          "Beam search maintains multiple candidate sequences and selects the best by score."),
        InstructionSample("What is top-p sampling?",
                          "Top-p sampling draws from the smallest set of tokens whose cumulative probability exceeds p."),
    ]

    sft_trainer = SFTTrainer(model, tokenizer, lr=3e-4, batch_size=2, epochs=3)
    with timer("sft fine-tuning"):
        losses = sft_trainer.train(sft_samples)
    print(f"    Final SFT loss: {losses[-1]:.4f}")

    # -----------------------------------------------------------------------
    # 6. RLHF
    # -----------------------------------------------------------------------
    print_section("6. RLHF (Simulated PPO)")
    reward_model = RewardModel()
    rlhf = RLHFSimulator(reward_model, kl_coeff=0.1)

    rlhf_prompts = [
        "explain transformers briefly",
        "what is byte-pair encoding",
        "describe the training pipeline",
        "how does sampling work",
    ]

    def generate_fn(prompt: str) -> str:
        return generator.generate(
            prompt, GenerationConfig(strategy="top_p", max_new_tokens=30)
        )

    rlhf_history = rlhf.run(rlhf_prompts, generate_fn, n_steps=4)
    avg_reward = sum(s.reward for s in rlhf_history) / len(rlhf_history)
    print(f"    Average reward over RLHF steps: {avg_reward:.3f}")

    # -----------------------------------------------------------------------
    # 7. EVALUATION
    # -----------------------------------------------------------------------
    print_section("7. Evaluation")

    # 7a. Traditional metrics
    reference  = "the transformer model uses multi-head self-attention for sequence modelling"
    hypothesis = generator.generate(
        "transformer", GenerationConfig(strategy="top_p", max_new_tokens=15)
    )
    print(f"\n  Traditional Metrics")
    print(f"    Reference : {reference}")
    print(f"    Hypothesis: {hypothesis}")
    print(f"    BLEU      : {bleu_score(reference, hypothesis):.4f}")
    print(f"    ROUGE-L   : {rouge_l(reference, hypothesis):.4f}")
    print(f"    Perplexity: {perplexity(losses[-1]):.2f}")

    # 7b. Task-specific benchmark
    print(f"\n  Task-Specific Benchmark (MMLU-style)")
    runner = BenchmarkRunner(model_accuracy=0.68)
    results = runner.run(SAMPLE_QUESTIONS)
    print(f"    Overall accuracy : {results['overall_accuracy']:.1%}")
    for cat, acc in results["per_category"].items():
        print(f"      {cat:<20}: {acc:.1%}")

    # 7c. Elo Leaderboard
    print(f"\n  Human Evaluation — Elo Leaderboard")
    lb = EloLeaderboard()
    lb.add_model("GPT-small",       1000)
    lb.add_model("Gemma-style",     1000)
    lb.add_model("GPT-SFT-tuned",   1000)

    # Simulate pairwise comparisons
    import random as _random
    pairs = [
        ("GPT-SFT-tuned", "GPT-small",   "A"),
        ("GPT-SFT-tuned", "Gemma-style", "A"),
        ("Gemma-style",   "GPT-small",   "A"),
        ("GPT-small",     "GPT-SFT-tuned","B"),
        ("Gemma-style",   "GPT-SFT-tuned","B"),
        ("GPT-small",     "Gemma-style", "draw"),
    ]
    for a, b, outcome in pairs:
        lb.record_result(a, b, outcome)
    lb.print_leaderboard()

    # -----------------------------------------------------------------------
    # 8. CHATBOT
    # -----------------------------------------------------------------------
    print_section("8. Chatbot Demo")
    chatbot = Chatbot(model, tokenizer)
    print(chatbot.DESIGN_NOTE)

    demo_inputs = [
        "What is a language model?",
        "How does tokenization work?",
    ]
    for user_msg in demo_inputs:
        response = chatbot.chat(user_msg, verbose_scores=True)
        print(f"\n  User      : {user_msg}")
        print(f"  Assistant : {response}")

    print("\n" + "═" * 55)
    print("  ✅  Full pipeline complete!")
    print("  Run `python main.py --interactive` for live chat.")
    print("═" * 55)


if __name__ == "__main__":
    import sys
    if "--interactive" in sys.argv:
        # Quick setup for interactive mode
        set_seed(42)
        corpus = [
            "the transformer architecture uses self-attention to model language",
            "byte pair encoding is a subword tokenization algorithm",
            "reinforcement learning from human feedback aligns language models",
            "text generation strategies include greedy beam top-k and top-p sampling",
        ] * 10
        tokenizer = BPETokenizer(vocab_size=200).train(corpus)
        model = small_gpt(len(tokenizer.vocab))
        bot = Chatbot(model, tokenizer)
        bot.run_interactive()
    else:
        main()
