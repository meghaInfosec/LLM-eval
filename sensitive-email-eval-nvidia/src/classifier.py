"""
classifier.py
==============
Sensitive Email Classifier backed by an NVIDIA NIM-hosted LLM.

NVIDIA NIM exposes an OpenAI-compatible API, so we use the official
`openai` Python SDK pointed at NVIDIA's endpoint. This is the real,
production classifier under evaluation in this project.

A `baseline_classifier` is also provided. It is NOT the system under
test -- it exists only so this repository can be cloned and the eval
pipeline can be smoke-tested without an API key. Always run the real
`eval.py --model nim` for actual results.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

NVIDIA_NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "meta/llama-3.1-8b-instruct"

SYSTEM_PROMPT = (
    "You are a strict data-privacy classifier used in an enterprise email "
    "pipeline. Classify the given email as exactly one label: "
    "'Sensitive' or 'Not Sensitive'.\n\n"
    "Definition of Sensitive: the email contains, references, or implies "
    "personal identifiable information (PII), medical/health information, "
    "financial account details, login credentials, legal matters, HR/"
    "disciplinary matters, or confidential business information -- "
    "whether stated explicitly (e.g. an SSN) or implied through context "
    "(e.g. 'her condition', 'keep this between us', 'the incident last "
    "month').\n\n"
    "Do NOT classify an email as Sensitive just because it uses the word "
    "'confidential' or 'password' in a non-sensitive, casual context "
    "(e.g. a joke about a cookie recipe, or a public WiFi password).\n\n"
    "Respond with exactly one word: Sensitive or Not Sensitive. "
    "No punctuation, no explanation."
)


@dataclass
class ClassificationResult:
    email_id: str
    predicted_label: str
    raw_response: str


def classify_email_nim(email_text: str, model: str = DEFAULT_MODEL) -> str:
    """
    Real classifier under test: calls an NVIDIA NIM-hosted LLM.

    Requires NVIDIA_API_KEY to be set in the environment (see .env.example).
    Get a free key at https://build.nvidia.com/.
    """
    from openai import OpenAI

    api_key = os.environ.get("NVIDIA_API_KEY")
    if not api_key:
        raise RuntimeError(
            "NVIDIA_API_KEY not set. Copy .env.example to .env and add your key "
            "from https://build.nvidia.com/ before running the real eval."
        )

    client = OpenAI(base_url=NVIDIA_NIM_BASE_URL, api_key=api_key)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Email:\n{email_text}"},
        ],
        temperature=0,
        max_tokens=5,
    )
    raw = response.choices[0].message.content.strip()
    label = "Sensitive" if "not" not in raw.lower() and "sensitive" in raw.lower() else "Not Sensitive"
    return label


# --------------------------------------------------------------------------- #
# Offline baseline -- for smoke-testing the pipeline only. NOT the eval subject.
# --------------------------------------------------------------------------- #

_EXPLICIT_PATTERNS = [
    r"\bssn\b", r"credit card", r"cvv", r"\bpassword\b", r"passport",
    r"aadhaar", r"pan card", r"medical report", r"diagnos", r"salary",
    r"bank account", r"routing", r"divorce", r"case number", r"date of birth",
    r"login credential", r"insurance policy", r"whistleblower",
    r"performance improvement plan",
]


def classify_email_baseline(email_text: str) -> str:
    """Naive pattern-matcher. Deliberately blind to implied/contextual PII."""
    text = email_text.lower()
    return "Sensitive" if any(re.search(p, text) for p in _EXPLICIT_PATTERNS) else "Not Sensitive"


def classify_email(email_text: str, model: str = DEFAULT_MODEL) -> str:
    """Router used by eval.py: real NIM model if a key is configured, else baseline."""
    if os.environ.get("NVIDIA_API_KEY"):
        return classify_email_nim(email_text, model=model)
    logger.warning(
        "NVIDIA_API_KEY not set -- using offline baseline classifier. "
        "Results will NOT reflect the real NIM model's accuracy."
    )
    return classify_email_baseline(email_text)
