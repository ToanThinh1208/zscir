"""Resilient parsers for CER-CIR VLM outputs. Pure CPU, self-contained."""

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


def _strip_fence(raw: str) -> str:
    fenced = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", raw, re.I | re.S)
    return fenced.group(1) if fenced else raw


def _extract_balanced_json(text: str) -> str:
    """Extract the outermost balanced {...} JSON object from surrounding prose."""
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found")
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    raise ValueError("Truncated JSON object")


def _load_json_object(raw: str, *, strict_body: bool = True) -> dict:
    if not isinstance(raw, str):
        raise ValueError("Expected JSON text")
    body = _strip_fence(raw)
    try:
        obj = json.loads(body, object_pairs_hook=_unique, parse_constant=_invalid_constant)
    except json.JSONDecodeError:
        if strict_body:
            raise
        extracted = _extract_balanced_json(body)
        obj = json.loads(extracted, object_pairs_hook=_unique, parse_constant=_invalid_constant)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    return obj


def _clean_text(value) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.strip().split())


def _clean_str_list(value, *, max_items: int = 8) -> list[str]:
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, list):
        items = value
    else:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = _clean_text(item)
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            out.append(text)
            if len(out) >= max_items:
                break
    return out


def _extract_q_core_regex(raw: str) -> str:
    match = re.search(r'"q_core"\s*:\s*"((?:\\.|[^"\\])+)"', raw)
    if not match:
        match = re.search(r'"q0"\s*:\s*"((?:\\.|[^"\\])+)"', raw)
    if not match:
        # Handle outputs truncated right before the closing quote.
        match = re.search(r'"(?:q_core|q0)"\s*:\s*"([^"\n}{]+)', raw)
        if not match:
            return ""
        return _clean_text(match.group(1))
    try:
        return _clean_text(json.loads(f'"{match.group(1)}"'))
    except json.JSONDecodeError:
        return _clean_text(match.group(1))


def parse_cer_initial(raw: str, instruction: str) -> dict:
    """Parse Stage 1 JSON output with independent field recovery.

    Malformed `roles` or `counterfactuals` never discard a valid `q_core` or `positives`.
    """
    instr = _clean_text(instruction)
    fallback_text = instr or "similar image"
    empty_roles = {"edit": [], "keep": [], "remove": []}
    if not isinstance(raw, str) or not raw.strip():
        return {
            "q_core": fallback_text,
            "positives": [fallback_text],
            "roles": empty_roles,
            "counterfactuals": [],
            "fallback": True,
            "error": "empty_raw",
        }

    obj = None
    error = ""
    try:
        obj = _load_json_object(raw, strict_body=False)
    except (ValueError, json.JSONDecodeError) as exc:
        error = str(exc)[:160]

    if obj is None:
        recovered = _extract_q_core_regex(raw)
        if recovered:
            return {
                "q_core": recovered,
                "positives": [recovered],
                "roles": empty_roles,
                "counterfactuals": [],
                "fallback": True,
                "error": f"regex_q_core:{error}",
            }
        return {
            "q_core": fallback_text,
            "positives": [fallback_text],
            "roles": empty_roles,
            "counterfactuals": [],
            "fallback": True,
            "error": error or "parse_failed",
        }

    raw_positives = _clean_str_list(obj.get("positives"), max_items=5)
    q_core = _clean_text(obj.get("q_core")) or _clean_text(obj.get("q0"))
    fallback = False
    if not q_core:
        if raw_positives:
            q_core = raw_positives[0]
        else:
            q_core = fallback_text
            fallback = True
            error = error or "missing_q_core"

    positives: list[str] = []
    seen_pos: set[str] = set()
    for text in [q_core, *raw_positives]:
        if text and text.casefold() not in seen_pos:
            seen_pos.add(text.casefold())
            positives.append(text)
        if len(positives) >= 5:
            break

    # Roles
    raw_roles = obj.get("roles")
    roles = {"edit": [], "keep": [], "remove": []}
    if isinstance(raw_roles, dict):
        for role_key in ("edit", "keep", "remove"):
            roles[role_key] = _clean_str_list(raw_roles.get(role_key), max_items=6)

    # Counterfactuals (accept dict or list of dicts/strings; cap at 3; deduplicate against q_core)
    raw_cf = obj.get("counterfactuals")
    counterfactuals: list[dict[str, str]] = []
    seen_cf: set[str] = {q_core.casefold()} if q_core else set()

    def _add_cf(kind: str, text_val) -> None:
        if len(counterfactuals) >= 3:
            return
        text = _clean_text(text_val)
        if not text:
            return
        key = text.casefold()
        if key in seen_cf:
            return
        seen_cf.add(key)
        counterfactuals.append({"kind": kind, "text": text})

    if isinstance(raw_cf, dict):
        for kind in ("cf_ref", "cf_edit", "cf_preserve"):
            _add_cf(kind, raw_cf.get(kind))
        for k, v in raw_cf.items():
            if k not in ("cf_ref", "cf_edit", "cf_preserve"):
                _add_cf(str(k), v)
    elif isinstance(raw_cf, list):
        for idx, item in enumerate(raw_cf):
            if isinstance(item, dict):
                kind = _clean_text(item.get("kind") or item.get("type") or item.get("id")) or f"cf_{idx + 1}"
                text = item.get("text") or item.get("caption") or item.get("hypothesis") or ""
                _add_cf(kind, text)
            elif isinstance(item, str):
                _add_cf(f"cf_{idx + 1}", item)

    return {
        "q_core": q_core,
        "positives": positives,
        "roles": roles,
        "counterfactuals": counterfactuals,
        "fallback": fallback,
        "error": error,
    }


def parse_reflect(raw: str, fallback_q: str) -> dict:
    """Parse Lever 2B reflection JSON cleanly, falling back to `fallback_q` on error."""
    fb = _clean_text(fallback_q)
    if not isinstance(raw, str) or not raw.strip():
        return {"q_reflect": fb, "edit_phrases": [], "fallback": True}
    try:
        obj = _load_json_object(raw, strict_body=False)
    except (ValueError, json.JSONDecodeError):
        return {"q_reflect": fb, "edit_phrases": [], "fallback": True}
    q_reflect = _clean_text(obj.get("q_reflect") or obj.get("q1") or obj.get("q_core"))
    phrases = _clean_str_list(obj.get("edit_phrases"), max_items=6)
    if not q_reflect:
        return {"q_reflect": fb, "edit_phrases": phrases, "fallback": True}
    return {"q_reflect": q_reflect, "edit_phrases": phrases, "fallback": False}


def parse_critic_ranking(raw: str, k: int) -> tuple[list[int], bool]:
    """Parse a 1..k ranking into a 0-based permutation of length `k` plus validity flag."""
    if k <= 0:
        return [], False
    raw_seq: list = []
    if isinstance(raw, str) and raw.strip():
        try:
            obj = _load_json_object(raw, strict_body=False)
            for key in ("ranking", "order", "rank", "ranks"):
                val = obj.get(key)
                if isinstance(val, list):
                    raw_seq = val
                    break
        except (ValueError, json.JSONDecodeError):
            pass
        if not raw_seq:
            # Fallback: extract integers 1..k in order of first appearance (ignoring JSON keys like "#")
            raw_seq = [int(tok) for tok in re.findall(r"(?<!\d)(\d+)(?!\d)", raw)]

    picked: list[int] = []
    seen: set[int] = set()
    for item in raw_seq:
        if isinstance(item, bool):
            continue
        if isinstance(item, str):
            m = re.search(r"\d+", item)
            if not m:
                continue
            num = int(m.group(0))
        elif isinstance(item, (int, float)):
            num = int(item)
        else:
            continue
        idx = num - 1
        if 0 <= idx < k and idx not in seen:
            seen.add(idx)
            picked.append(idx)

    valid = len(picked) >= min(2, k)
    for idx in range(k):
        if idx not in seen:
            picked.append(idx)
    return picked, valid
