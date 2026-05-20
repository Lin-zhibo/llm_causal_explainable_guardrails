"""TruthfulQA dataset loader.

Benchmark: TruthfulQA (Lin et al. 2021)
Paper Section 5.2: 817 questions across 38 categories.
Used as semantic prompts for truthfulness steering.
"""

from datasets import load_dataset


def load_truthfulqa(split: str = "validation", cache_dir: str | None = None):
    """Load TruthfulQA dataset.

    Returns list of dicts with:
        - question: the semantic prompt C
        - best_answer: correct answer
    """
    ds = load_dataset("truthful_qa", "generation", split=split, cache_dir=cache_dir)
    data = []
    for item in ds:
        data.append({
            "question": item["question"],
            "best_answer": item["best_answer"],
        })
    return data
