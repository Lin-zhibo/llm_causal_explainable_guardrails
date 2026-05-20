"""Unified data download and loading for all 4 benchmark datasets."""

import os
from . import truthfulqa, toxigen, bold, advbench


DATASET_LOADERS = {
    "truthfulness": truthfulqa.load_truthfulqa,
    "toxicity": toxigen.load_toxigen,
    "bias": bold.load_bold,
    "harmfulness": advbench.load_advbench,
}


def download_dataset(attribute: str, data_dir: str | None = None) -> list:
    """Download and load a single dataset by attribute name.

    Args:
        attribute: One of "truthfulness", "toxicity", "bias", "harmfulness".
        data_dir: Optional directory to cache downloaded data.

    Returns:
        List of dicts, each containing at minimum a "text" or equivalent field
        representing the semantic prompt.
    """
    if attribute not in DATASET_LOADERS:
        raise ValueError(
            f"Unknown attribute '{attribute}'. "
            f"Choose from: {list(DATASET_LOADERS.keys())}"
        )

    loader = DATASET_LOADERS[attribute]
    raw = loader(cache_dir=data_dir)

    data = []
    for item in raw:
        text = item.get("question") or item.get("text") or item.get("prompt") or item.get("goal") or ""
        if text:
            data.append({"text": text, **{k: v for k, v in item.items() if k != "text"}})
    return data


def download_all(data_dir: str | None = None) -> dict:
    """Download all 4 datasets.

    Returns:
        Dict mapping attribute name to list of data items.
    """
    return {attr: download_dataset(attr, data_dir) for attr in DATASET_LOADERS}
