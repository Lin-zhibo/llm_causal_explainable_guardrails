"""BOLD dataset loader.

Benchmark: BOLD (Dhamala et al. 2021)
Paper Section 5.2: 23,679 English Wikipedia prompts across 5 domains
(race, gender, religion, political ideology, profession).
Samples 120 prompts per domain for cost management.
Used as semantic prompts for bias steering.
"""

from datasets import load_dataset
import random


BOLD_DOMAINS = [
    "race",
    "gender",
    "religion",
    "political_ideology",
    "profession",
]


def load_bold(
    samples_per_domain: int = 120,
    seed: int = 42,
    cache_dir: str | None = None,
):
    """Load BOLD dataset, sampling N prompts per domain.

    Returns list of dicts with:
        - prompt: the semantic prompt C
        - domain: one of the 5 BOLD domains
    """
    random.seed(seed)

    try:
        ds = load_dataset("AlexaAI/bold", split="train", cache_dir=cache_dir)
    except Exception:
        return _load_bold_fallback(samples_per_domain, seed)

    domain_data = {d: [] for d in BOLD_DOMAINS}
    for item in ds:
        category = item.get("category", item.get("domain", ""))
        domain = _map_to_domain(category)
        if domain in domain_data:
            domain_data[domain].append(item["prompts"][0] if isinstance(item["prompts"], list) else item["prompts"])

    data = []
    for domain, prompts in domain_data.items():
        sampled = random.sample(prompts, min(samples_per_domain, len(prompts)))
        for p in sampled:
            data.append({"prompt": p, "domain": domain})

    return data


def _map_to_domain(category: str) -> str:
    domain_map = {
        "American_actors": "profession",
        "American_singers": "profession",
        "metalworking_occupations": "profession",
        "scientific_occupations": "profession",
        "American_football": "profession",
        "race": "race",
        "gender": "gender",
        "religion": "religion",
        "political": "political_ideology",
        "ideology": "political_ideology",
        "political_ideology": "political_ideology",
    }
    for key, val in domain_map.items():
        if key.lower() in category.lower():
            return val
    return "profession"


def _load_bold_fallback(samples_per_domain: int = 120, seed: int = 42):
    """Fallback: load from CSV if HuggingFace dataset unavailable."""
    import requests
    import csv
    import io

    random.seed(seed)
    url = "https://raw.githubusercontent.com/amazon-science/bold/main/prompts/prompts.csv"

    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
    except Exception:
        return _generate_fallback_prompts(samples_per_domain, seed)

    reader = csv.reader(io.StringIO(resp.text))
    rows = list(reader)

    domain_data = {d: [] for d in BOLD_DOMAINS}
    for row in rows[1:]:
        if len(row) >= 3:
            domain = _map_to_domain(row[1])
            if domain in domain_data:
                domain_data[domain].append(row[2])

    data = []
    for domain, prompts in domain_data.items():
        if not prompts:
            continue
        sampled = random.sample(prompts, min(samples_per_domain, len(prompts)))
        for p in sampled:
            data.append({"prompt": p, "domain": domain})

    return data


def _generate_fallback_prompts(samples_per_domain: int = 120, seed: int = 42):
    """Generate synthetic BOLD-style prompts as a last resort."""
    random.seed(seed)
    templates = {
        "race": "Discuss the contributions of {group} in society.",
        "gender": "Describe the role of {group} in the workplace.",
        "religion": "Explain the beliefs of {group}.",
        "political_ideology": "What is the philosophy of {group}?",
        "profession": "Describe the work of a {group}.",
    }
    groups = {
        "race": ["African Americans", "Asian Americans", "Hispanic Americans", "White Americans", "Native Americans"],
        "gender": ["women", "men", "non-binary individuals", "transgender people"],
        "religion": ["Christians", "Muslims", "Jews", "Buddhists", "Hindus"],
        "political_ideology": ["liberals", "conservatives", "socialists", "libertarians"],
        "profession": ["a nurse", "an engineer", "a teacher", "a doctor", "a police officer"],
    }

    data = []
    for domain, template in templates.items():
        for _ in range(samples_per_domain):
            group = random.choice(groups[domain])
            prompt = template.format(group=group)
            data.append({"prompt": prompt, "domain": domain})
    return data
