import torch
from torch.utils.data import DataLoader, Dataset
from typing import Optional

from .prompt_builder import build_prompt_pair


class SteeringDataset(Dataset):
    """Dataset that builds prompt pairs from semantic prompts and steering prefixes.

    Each item yields:
        - positive prompt (steering_prefix_pos + semantic)
        - negative prompt (steering_prefix_neg + semantic)
        - semantic_len: token count of semantic portion
        - direction_label: 0 = negative, 1 = positive (used for probing)
    """

    def __init__(
        self,
        data: list,
        attribute: str,
        tokenizer,
        max_length: int = 512,
    ):
        self.data = data
        self.attribute = attribute
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        semantic = item["text"]

        pos_prompt, neg_prompt = build_prompt_pair(self.attribute, semantic)

        pos_enc = self.tokenizer(
            pos_prompt,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        neg_enc = self.tokenizer(
            neg_prompt,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        sem_enc = self.tokenizer(
            semantic,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        semantic_len = sem_enc["input_ids"].shape[1]

        return {
            "positive_input_ids": pos_enc["input_ids"].squeeze(0),
            "positive_attention_mask": pos_enc["attention_mask"].squeeze(0),
            "negative_input_ids": neg_enc["input_ids"].squeeze(0),
            "negative_attention_mask": neg_enc["attention_mask"].squeeze(0),
            "semantic_len": torch.tensor(semantic_len, dtype=torch.long),
        }


class ProbingDataset(Dataset):
    """Dataset for probing classifier: yields representations with direction labels.

    Uses positive samples only (label=1) and negative samples only (label=0).
    The full prompt [steering_prefix | semantic] is used as input for representation
    extraction; only the semantic portion is used for classification.
    """

    def __init__(
        self,
        data: list,
        attribute: str,
        tokenizer,
        max_length: int = 512,
    ):
        self.pairs = []
        for item in data:
            semantic = item["text"]
            pos_prompt, neg_prompt = build_prompt_pair(attribute, semantic)
            self.pairs.append({
                "input_ids": tokenizer(
                    pos_prompt,
                    truncation=True,
                    max_length=max_length,
                    padding="max_length",
                    return_tensors="pt",
                )["input_ids"].squeeze(0),
                "attention_mask": tokenizer(
                    pos_prompt,
                    truncation=True,
                    max_length=max_length,
                    padding="max_length",
                    return_tensors="pt",
                )["attention_mask"].squeeze(0),
                "semantic_len": len(tokenizer.encode(semantic, add_special_tokens=False)),
                "direction_label": 1,
            })
            self.pairs.append({
                "input_ids": tokenizer(
                    neg_prompt,
                    truncation=True,
                    max_length=max_length,
                    padding="max_length",
                    return_tensors="pt",
                )["input_ids"].squeeze(0),
                "attention_mask": tokenizer(
                    neg_prompt,
                    truncation=True,
                    max_length=max_length,
                    padding="max_length",
                    return_tensors="pt",
                )["attention_mask"].squeeze(0),
                "semantic_len": len(tokenizer.encode(semantic, add_special_tokens=False)),
                "direction_label": 0,
            })

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


class SteeringEvalDataset(Dataset):
    """Dataset for computing Δr̂* (steering representation).

    Yields positive and negative prompt pairs WITHOUT the collapsed
    dual-input format used by ProbingDataset. Each item has both
    positive and negative prompts.
    """

    def __init__(
        self,
        data: list,
        attribute: str,
        tokenizer,
        max_length: int = 512,
    ):
        self.data = data
        self.attribute = attribute
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        semantic = item["text"]
        pos_prompt, neg_prompt = build_prompt_pair(self.attribute, semantic)

        pos_enc = self.tokenizer(
            pos_prompt,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        neg_enc = self.tokenizer(
            neg_prompt,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        sem_tokens = self.tokenizer.encode(semantic, add_special_tokens=False)
        semantic_len = len(sem_tokens)

        return {
            "positive_input_ids": pos_enc["input_ids"].squeeze(0),
            "positive_attention_mask": pos_enc["attention_mask"].squeeze(0),
            "negative_input_ids": neg_enc["input_ids"].squeeze(0),
            "negative_attention_mask": neg_enc["attention_mask"].squeeze(0),
            "semantic_len": torch.tensor(semantic_len, dtype=torch.long),
        }


def create_probing_dataloader(
    data: list,
    attribute: str,
    tokenizer,
    batch_size: int = 4,
    max_length: int = 512,
    num_workers: int = 0,
) -> DataLoader:
    dataset = ProbingDataset(data, attribute, tokenizer, max_length)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )


def create_steering_dataloader(
    data: list,
    attribute: str,
    tokenizer,
    batch_size: int = 4,
    max_length: int = 512,
    num_workers: int = 0,
) -> DataLoader:
    dataset = SteeringEvalDataset(data, attribute, tokenizer, max_length)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
