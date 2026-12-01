"""Frozen complete-response label parsers for the v5 validity test."""
from __future__ import annotations

import re

# A strict answer is a single choice, optionally in the prompt's answer form.
STRICT = re.compile(
    r"\s*(?:(?:the\s+best\s+option\s+is|option)\s*)?"
    r"(?:<\s*([A-T])\s*>|([A-T]))\s*[.!]?\s*",
    flags=re.IGNORECASE,
)
EXPLICIT = re.compile(r"<\s*([A-T])\s*>", flags=re.IGNORECASE)


def parse(text: str, candidate_count: int) -> dict:
    if not 1 <= candidate_count <= 20:
        raise ValueError("candidate_count must be 1..20")
    match = STRICT.fullmatch(text)
    strict = (match.group(1) or match.group(2)).upper() if match else None
    explicit = [x.upper() for x in EXPLICIT.findall(text)]
    distinct = sorted(set(explicit))
    secondary = distinct[0] if len(explicit) == 1 else None
    max_letter = chr(64 + candidate_count)
    if strict is not None and strict > max_letter:
        strict = None
    if secondary is not None and secondary > max_letter:
        secondary = None
    choice = strict if strict is not None else secondary
    return {"choice_label": choice, "strict_label": strict, "secondary_label": secondary,
            "explicit_mentions": explicit,
            "ambiguous_explicit": len(explicit) > 1,
            "out_of_set_explicit": any(x > max_letter for x in explicit)}


def test() -> None:
    cases = [
        ("A", 10, "A", None, "A"), ("<B>", 10, "B", "B", "B"),
        ("The best option is <J>.", 10, "J", "J", "J"),
        ("Option C", 10, "C", None, "C"),
        ("The best option is <K>", 10, None, None, None),
        ("I choose <A> because it fits.", 10, None, "A", "A"),
        ("<A> or <B>", 10, None, None, None),
        ("The best option is <A>. Another is <B>.", 10, None, None, None),
    ]
    for answer, k, expected_strict, expected_secondary, expected_choice in cases:
        result = parse(answer, k)
        assert result["strict_label"] == expected_strict, (answer, result)
        assert result["secondary_label"] == expected_secondary, (answer, result)
        assert result["choice_label"] == expected_choice, (answer, result)


if __name__ == "__main__":
    test()
    print("PASS: frozen complete-answer parser fixtures")
