"""Validate a generated answer without using a second model call."""

from __future__ import annotations

import json
import re


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON constant {value}")


def _payload(raw, *keys):
    """Accept a single JSON object, optionally enclosed in a Markdown fence."""
    if not isinstance(raw, str):
        raise ValueError("Expected JSON text")
    fenced = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", raw, re.I | re.S)
    body = fenced.group(1) if fenced else raw
    obj = json.loads(body, object_pairs_hook=_unique, parse_constant=_invalid_constant)
    if not isinstance(obj, dict) or set(obj) != set(keys):
        raise ValueError(f"Expected exactly these JSON fields: {keys}")
    return obj


def _string(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected non-empty text")
    return value.strip()


def _fold(text):
    return " ".join(text.casefold().split())


def _pair(c, subject):
    """Screen for a minimal contrast. Semantic validity still needs dev review."""
    try:
        pos = _string(c.get("positive"))
        neg = _string(c.get("negative"))
    except ValueError:
        return None, None
    name = _fold(subject)
    prefix, suffix = name + " ", " " + name
    phrases = [_fold(t).strip(" .!?") for t in (pos, neg)]
    if phrases[0] == phrases[1]:
        return None, None
    # A contrast can be either "background in blue" vs "background in red"
    # or "blue background" vs "red background". Both must describe the same subject.
    if all(t.startswith(prefix) for t in phrases):
        predicates = [t[len(prefix) :] for t in phrases]
    elif all(t.endswith(suffix) for t in phrases):
        predicates = [t[: -len(suffix)] for t in phrases]
    else:
        return None, None
    for predicate in predicates:
        if not predicate or re.search(r"[,;.!?]|\b(?:and|or|also|alongside)\b", predicate):
            return None, None
    return pos, neg


def parse_initial(raw: str, instruction: str) -> tuple[str, list[dict]]:
    """Freeze grounded requirements C, retaining those without a usable pair in C."""
    obj = _payload(raw, "q0", "conditions")
    q0 = _string(obj["q0"])
    if not isinstance(obj["conditions"], list):
        raise ValueError("Expected a list of conditions")
    conditions, seen = [], set()
    for item in obj["conditions"]:
        if not isinstance(item, dict):
            continue
        try:
            c = {
                key: _string(item.get(key)) for key in ("id", "object", "attribute", "role", "evidence")
            }
        except ValueError:
            continue
        if c["role"] not in {"keep", "add", "remove"}:
            continue
        if _fold(c["evidence"]) not in _fold(instruction):
            continue
        if c["id"] in seen:
            raise ValueError("Duplicate condition id")
        seen.add(c["id"])
        c["positive"], c["negative"] = _pair(item, c["object"])
        conditions.append(c)
    return q0, conditions


def parse_rewrite(raw: str) -> str:
    return _string(_payload(raw, "q1")["q1"])


def parse_verdict(raw: str, conditions: list[dict]) -> dict[str, str]:
    labels = _payload(raw, "verdicts")["verdicts"]
    ids = [c["id"] for c in conditions]
    if not isinstance(labels, dict) or set(labels) != set(ids) or len(labels) != len(ids):
        raise ValueError("Verdict ids differ from locked condition ids")
    if any(label not in ("pass", "fail", "unclear") for label in labels.values()):
        raise ValueError("Expected pass, fail or unclear")
    return {key: labels[key] for key in ids}


def parse_caption(raw: str) -> str:
    return _string(_payload(raw, "caption")["caption"])


def parse_gmixer(raw: str) -> tuple[str, list[str], list[str]]:
    obj = _payload(raw, "description", "include", "exclude")
    if not all(isinstance(obj[k], list) for k in ("include", "exclude")):
        raise ValueError("Expected two lists of G-MIXER phrases")
    return (
        _string(obj["description"]),
        [_string(t) for t in obj["include"]],
        [_string(t) for t in obj["exclude"]],
    )
