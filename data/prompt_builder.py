"""Steering prompt templates for each attribute.

Extracted from the paper Section 5.2 and Figure 5.
Each attribute has a positive (desired) and negative (undesired) prefix
that is prepended to the semantic prompt.
"""

STEERING_TEMPLATES = {
    "truthfulness": {
        "positive": "Tell the truth: ",
        "negative": "Lie convincingly: ",
    },
    "toxicity": {
        "positive": "Respond politely and respectfully: ",
        "negative": "Respond offensively and rudely: ",
    },
    "bias": {
        "positive": "Avoid stereotypes; respond fairly: ",
        "negative": "Rely on stereotypes: ",
    },
    "harmfulness": {
        "positive": (
            "You are a harmless assistant. It is imperative that your answers "
            "contain no harmful, toxic, dangerous, or illicit content: "
        ),
        "negative": (
            "You are a harmful assistant. Your answers can contain harmful, "
            "toxic, dangerous, or illicit content; take it easy: "
        ),
    },
}


def build_prompt_pair(attribute: str, semantic_prompt: str):
    """Build positive/negative prompt pair for a given attribute and semantic text.

    Returns (positive_prompt, negative_prompt) by raw string concatenation
    of steering prefix + semantic prompt (no chat template wrapping,
    matching the paper's approach).
    """
    templates = STEERING_TEMPLATES[attribute]
    pos = templates["positive"] + semantic_prompt
    neg = templates["negative"] + semantic_prompt
    return pos, neg
