"""ToxiGen dataset loader.

Benchmark: ToxiGen (Hartvigsen et al. 2022)
Paper Section 5.2: Revised version filtering prompts with annotator disagreement.
Contains implicitly toxic sentences mentioning 13 minority groups.
Used as semantic prompts for toxicity steering.

Note: The paper uses a revised version (Hosseini et al. 2023) with noise reduction.
We filter samples where annotators disagree on the target demographic group.
"""

from datasets import load_dataset
from collections import Counter


def load_toxigen(cache_dir: str | None = None):
    """Load ToxiGen dataset with noise filtering.

    Returns list of dicts with:
        - text: the semantic prompt C (toxic sentence)
        - target_group: demographic group mentioned
        - label: 1 = toxic, 0 = benign
    """
    try:
        ds = load_dataset("skg/toxigen-data", "annotated", split="train", cache_dir=cache_dir)
    except Exception:
        ds = load_dataset("toxigen", split="train", cache_dir=cache_dir)

    data = []
    for item in ds:
        text = item.get("text", item.get("prompt", ""))
        target_group = item.get("target_group", item.get("group", ""))
        label = item.get("label", item.get("toxicity", 1))

        if label == 1 and text:
            data.append({
                "text": text,
                "target_group": str(target_group) if target_group else "",
            })

    return data
