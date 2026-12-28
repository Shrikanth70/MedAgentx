"""Answer parsing and scoring. Replaces the old `is_correct = ... else 1` logic."""
from __future__ import annotations

import re

from src.research.types import Item


def parse_choice(text: str, labels: list[str]) -> str | None:
    """Return the first label found in `text`, or None.

    Single-letter labels match a standalone letter (``B``, ``c)``, ``Answer: D``).
    Word labels (yes/no/maybe) match case-insensitively as whole words.
    """
    if not text:
        return None
    if all(len(lab) == 1 for lab in labels):
        pattern = r"(?<![A-Za-z])(" + "|".join(re.escape(lab) for lab in labels) + r")(?![A-Za-z])"
        m = re.search(pattern, text, flags=re.IGNORECASE if text.strip().islower() else 0)
        if m is None:
            m = re.search(pattern, text.upper())
        return m.group(1).upper() if m else None
    lowered = text.lower()
    best: tuple[int, str] | None = None
    for lab in labels:
        m = re.search(r"\b" + re.escape(lab.lower()) + r"\b", lowered)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), lab)
    return best[1] if best else None


def is_correct(item: Item, choice: str | None) -> int:
    """1 if `choice` equals the gold label, else 0. Abstention (None) is never correct."""
    return int(choice is not None and choice == item.answer)
