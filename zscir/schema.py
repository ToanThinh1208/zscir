"""Validate generated answers with resilient initial parsing and strict verifier contracts."""

from __future__ import annotations

import json
import math
import re


_ARTICLES = ("the ", "an ", "a ")
_IRREGULAR_PLURALS = {
    "person": "people",
    "man": "men",
    "woman": "women",
    "child": "children",
    "foot": "feet",
    "tooth": "teeth",
    "mouse": "mice",
}
_IRREGULAR_SINGULARS = {v: k for k, v in _IRREGULAR_PLURALS.items()}
_MULTI_CLAUSE_RE = re.compile(r"[,;.!?]|\b(?:and|or|also|alongside)\b")
_ROLE_MAP = {
    "keep": "keep",
    "preserve": "keep",
    "retain": "keep",
    "maintain": "keep",
    "same": "keep",
    "unchanged": "keep",
    "add": "add",
    "change": "add",
    "modify": "add",
    "replace": "add",
    "update": "add",
    "set": "add",
    "new": "add",
    "remove": "remove",
    "delete": "remove",
    "exclude": "remove",
    "absent": "remove",
    "omit": "remove",
    "without": "remove",
}
_EVIDENCE_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "by", "for", "with", "from", "into",
    "onto", "and", "or", "but", "that", "this", "these", "those", "it",
    "its", "they", "them", "their", "there", "here", "has", "have",
    "had", "as", "make", "made", "change", "changed", "show", "shows",
    "showing", "shown", "image", "picture", "photo", "scene", "object",
    "add", "added", "adding", "keep", "kept", "keeping", "replace", "replaced",
    "replacing", "put", "set", "turn", "turned", "become", "becomes", "must",
    "should", "need", "needs", "also", "now", "more", "very", "visible",
    "visibly", "appear", "appears", "appearing", "include", "includes",
    "including", "contain", "contains", "containing", "feature", "features",
    "featuring", "instead",
})
_NEGATION_TOKENS = frozenset({"no", "not", "without", "none", "absent", "remove", "removed", "missing"})
_ABSTRACT_SUBJECTS = frozenset({
    "color", "colour", "brightness", "lighting", "location", "viewpoint",
    "angle", "perspective", "setting", "style", "composition", "position",
    "count", "number", "visibility", "appearance",
})
_PAIR_FRAME_STOPWORDS = _EVIDENCE_STOPWORDS - frozenset({"image", "picture", "photo", "scene", "object"})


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


def _payload(raw, *keys):
    """Accept a single JSON object, optionally enclosed in a Markdown fence."""
    obj = _load_json_object(raw, strict_body=True)
    if set(obj) != set(keys):
        raise ValueError(f"Expected exactly these JSON fields: {keys}")
    return obj


def _string(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected non-empty text")
    return value.strip()


def _fold(text):
    return " ".join(text.casefold().split())


def _fold_loose(text: str) -> str:
    cleaned = re.sub(r"[^\w\s]", " ", text.casefold())
    return " ".join(cleaned.split())


def _strip_article(text: str) -> str:
    for art in _ARTICLES:
        if text.startswith(art):
            return text[len(art) :].strip()
    return text


def _subject_variants(subject: str) -> set[str]:
    base = _strip_article(_fold(subject).strip(" .!?"))
    if not base:
        return set()
    variants = {base}
    words = base.split()
    last = words[-1]
    alt_last = {last}
    if last in _IRREGULAR_PLURALS:
        alt_last.add(_IRREGULAR_PLURALS[last])
    if last in _IRREGULAR_SINGULARS:
        alt_last.add(_IRREGULAR_SINGULARS[last])
    if last.endswith("ies") and len(last) > 3:
        alt_last.add(last[:-3] + "y")
    elif last.endswith("es") and len(last) > 2:
        alt_last.add(last[:-2])
    elif last.endswith("s") and len(last) > 1:
        alt_last.add(last[:-1])
    else:
        alt_last.add(last + "s")
        alt_last.add(last + "es")
        if last.endswith("y") and len(last) > 1:
            alt_last.add(last[:-1] + "ies")
    prefix = " ".join(words[:-1])
    for w in alt_last:
        variants.add(f"{prefix} {w}".strip() if prefix else w)
    return variants


def _strip_common_frame(first: str, second: str) -> tuple[str, str, list[str]]:
    """Strip matching outer word tokens and also return stripped context tokens."""
    w1, w2 = first.split(), second.split()
    stripped: list[str] = []
    # Strip common suffix words first (e.g. "green car on road" vs "black car on road")
    while len(w1) > 1 and len(w2) > 1 and w1[-1] == w2[-1]:
        stripped.append(w1.pop())
        w2.pop()
    # Strip common prefix words (e.g. "standing near blue door" vs "standing near red door")
    while len(w1) > 1 and len(w2) > 1 and w1[0] == w2[0]:
        stripped.append(w1.pop(0))
        w2.pop(0)
    return " ".join(w1), " ".join(w2), stripped


def _match_subject_predicates(p1: str, p2: str, variants: set[str]) -> tuple[str, str] | None:
    for v in variants:
        prefix = v + " "
        if p1.startswith(prefix):
            for v2 in variants:
                prefix2 = v2 + " "
                if p2.startswith(prefix2):
                    return p1[len(prefix) :].strip(), p2[len(prefix2) :].strip()
        suffix = " " + v
        if p1.endswith(suffix):
            for v2 in variants:
                suffix2 = " " + v2
                if p2.endswith(suffix2):
                    return p1[: -len(suffix)].strip(), p2[: -len(suffix2)].strip()
    return None


def _match_with_variants(phrases: list[str], variants: set[str]) -> tuple[str, str] | None:
    predicates = _match_subject_predicates(phrases[0], phrases[1], variants)
    if predicates is not None:
        return predicates
    # Handle mid-phrase subject with identical outer frame, e.g.:
    # "green car on road" vs "black car on road" -> stripped contains "car", diff is ("green", "black").
    t1, t2, stripped = _strip_common_frame(phrases[0], phrases[1])
    predicates = _match_subject_predicates(t1, t2, variants)
    if predicates is None and t1 and t2:
        stripped_set = set(stripped)
        subj_in_frame = any(v in stripped_set or (len(v.split()) > 1 and v in " ".join(stripped)) for v in variants)
        subj_in_both = any(re.search(rf"\b{re.escape(v)}\b", t1) for v in variants) and any(
            re.search(rf"\b{re.escape(v)}\b", t2) for v in variants
        )
        if subj_in_frame or (subj_in_both and (t1 in variants or t2 in variants)):
            predicates = (t1, t2)
    return predicates


def _pair(c, subject):
    """Screen for a minimal contrast. Semantic validity still needs dev review."""
    try:
        pos = _string(c.get("positive"))
        neg = _string(c.get("negative"))
    except ValueError:
        return None, None
    variants = _subject_variants(subject)
    if not variants:
        return None, None
    phrases = [_strip_article(_fold(t).strip(" .!?")) for t in (pos, neg)]
    if phrases[0] == phrases[1]:
        return None, None

    predicates = _match_with_variants(phrases, variants)
    if predicates is None:
        base = _strip_article(_fold(subject).strip(" .!?"))
        words = base.split()
        # Head-noun fallback for multi-word subjects (e.g. "fire hydrant" -> "hydrant").
        if len(words) >= 2 and len(words[-1]) >= 3 and words[-1] not in _PAIR_FRAME_STOPWORDS:
            predicates = _match_with_variants(phrases, _subject_variants(words[-1]))
        # Abstract scene/property subject fallback (requires a concrete shared noun frame).
        if predicates is None and (base in _ABSTRACT_SUBJECTS or (words and words[-1] in _ABSTRACT_SUBJECTS)):
            t1, t2, stripped = _strip_common_frame(phrases[0], phrases[1])
            if t1 and t2 and any(len(w) >= 3 and w not in _PAIR_FRAME_STOPWORDS for w in stripped):
                predicates = (t1, t2)
    if predicates is None:
        return None, None
    for predicate in predicates:
        if not predicate or _MULTI_CLAUSE_RE.search(predicate):
            return None, None
    return pos, neg


def _stem_token(word: str) -> str:
    if word in _NEGATION_TOKENS:
        return "__neg__"
    if word in _IRREGULAR_SINGULARS:
        return _IRREGULAR_SINGULARS[word]
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 3 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 3 and word.endswith("es"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _tokens_match(a: str, b: str) -> bool:
    sa, sb = _stem_token(a), _stem_token(b)
    if a == b or sa == sb:
        return True
    if sa == "__neg__" or sb == "__neg__":
        return False
    for x, y in ((a, b), (sa, sb)):
        if min(len(x), len(y)) >= 4 and abs(len(x) - len(y)) <= 4 and (x.startswith(y) or y.startswith(x)):
            return True
    return False


def _evidence_grounded(evidence: str, instruction: str, obj: str = "") -> tuple[bool, bool]:
    ev_fold, instr_fold = _fold(evidence), _fold(instruction)
    ev_loose, instr_loose = _fold_loose(evidence), _fold_loose(instruction)
    if ev_fold in instr_fold or (ev_loose and ev_loose in instr_loose):
        return True, False
    ev_content = [t for t in ev_loose.split() if t and t not in _EVIDENCE_STOPWORDS]
    instr_content = [t for t in instr_loose.split() if t and t not in _EVIDENCE_STOPWORDS]
    if not ev_content or not instr_content:
        return False, False
    obj_tokens = [t for t in _fold_loose(obj).split() if t]
    in_obj = lambda tok: any(_tokens_match(tok, ot) for ot in obj_tokens)
    in_instr = lambda tok: any(_tokens_match(tok, it) for it in instr_content)
    ev_core = [t for t in ev_content if not in_obj(t) or in_instr(t)]
    if not ev_core:
        return False, False
    matched = [t for t in ev_core if in_instr(t)]
    if not matched or len(matched) / len(ev_core) < 0.5:
        return False, False
    if len(matched) < len(ev_core) and all(in_obj(t) for t in matched):
        return False, False
    return True, True


def _new_diagnostics(extra_keys: list[str]) -> dict:
    return {
        "total_raw": 0,
        "kept": 0,
        "dropped_fields": 0,
        "dropped_role": 0,
        "dropped_evidence": 0,
        "grounded_fuzzy": 0,
        "mapped_role": 0,
        "valid_pairs": 0,
        "dropped_pairs": 0,
        "deduped_ids": 0,
        "extra_top_keys": extra_keys,
        "missing_conditions_list": False,
    }


def _parse_conditions_list(raw_conditions, instruction: str, diagnostics: dict) -> list[dict]:
    if not isinstance(raw_conditions, list):
        diagnostics["missing_conditions_list"] = True
        return []

    diagnostics["total_raw"] = len(raw_conditions)
    conditions, seen = [], set()
    next_id = 1
    for item in raw_conditions:
        if not isinstance(item, dict):
            diagnostics["dropped_fields"] += 1
            continue
        try:
            c = {key: _string(item.get(key)) for key in ("object", "attribute", "role", "evidence")}
        except ValueError:
            diagnostics["dropped_fields"] += 1
            continue
        mapped = _ROLE_MAP.get(_fold(c["role"]))
        if mapped is None:
            diagnostics["dropped_role"] += 1
            continue
        if mapped != c["role"]:
            diagnostics["mapped_role"] += 1
        c["role"] = mapped
        grounded, is_fuzzy = _evidence_grounded(c["evidence"], instruction, c["object"])
        if not grounded:
            diagnostics["dropped_evidence"] += 1
            continue
        if is_fuzzy:
            diagnostics["grounded_fuzzy"] += 1

        raw_id = item.get("id")
        try:
            cid = _string(raw_id)
        except ValueError:
            cid = ""
        if not cid or cid in seen:
            while f"c{next_id}" in seen:
                next_id += 1
            cid = f"c{next_id}"
            next_id += 1
            diagnostics["deduped_ids"] += 1
        seen.add(cid)
        c["id"] = cid
        c["positive"], c["negative"] = _pair(item, c["object"])
        if c["positive"] and c["negative"]:
            diagnostics["valid_pairs"] += 1
        elif item.get("positive") is not None or item.get("negative") is not None:
            diagnostics["dropped_pairs"] += 1
        conditions.append(c)
    diagnostics["kept"] = len(conditions)
    return conditions


def parse_initial_detailed(raw: str, instruction: str) -> tuple[str, list[dict], dict]:
    """Parse initial output, decoupling q0 validity from conditions and recording diagnostics."""
    obj = _load_json_object(raw, strict_body=False)
    extra_keys = sorted(set(obj) - {"q0", "conditions"})
    q0 = _string(obj.get("q0"))
    diagnostics = _new_diagnostics(extra_keys)
    conditions = _parse_conditions_list(obj.get("conditions"), instruction, diagnostics)
    return q0, conditions, diagnostics


def parse_conditions_only(raw: str, instruction: str) -> tuple[list[dict], dict]:
    """Parse a lightweight retry returning {"conditions":[...]} or a bare JSON list."""
    if not isinstance(raw, str):
        raise ValueError("Expected JSON text")
    body = _strip_fence(raw)
    if body.lstrip().startswith("["):
        parsed = json.loads(body, object_pairs_hook=_unique, parse_constant=_invalid_constant)
        if not isinstance(parsed, list):
            raise ValueError("Expected a JSON list of conditions")
        raw_conditions = parsed
        extra_keys: list[str] = []
    else:
        obj = _load_json_object(raw, strict_body=False)
        extra_keys = sorted(set(obj) - {"conditions"})
        raw_conditions = obj.get("conditions")
    diagnostics = _new_diagnostics(extra_keys)
    conditions = _parse_conditions_list(raw_conditions, instruction, diagnostics)
    return conditions, diagnostics


def parse_initial(raw: str, instruction: str) -> tuple[str, list[dict]]:
    """Freeze grounded requirements C, retaining those without a usable pair in C."""
    q0, conditions, _ = parse_initial_detailed(raw, instruction)
    return q0, conditions


def parse_q0_only(raw: str) -> str:
    """Parse a lightweight retry caption containing only {"q0": "..."}."""
    obj = _load_json_object(raw, strict_body=False)
    return _string(obj.get("q0"))


def parse_rewrite(raw: str) -> str:
    obj = _load_json_object(raw, strict_body=False)
    return _string(obj.get("q1"))


def parse_verdict(raw: str, conditions: list[dict]) -> dict[str, str]:
    obj = _load_json_object(raw, strict_body=False)
    labels = obj.get("verdicts")
    ids = [c["id"] for c in conditions]
    if not isinstance(labels, dict) or set(labels) != set(ids) or len(labels) != len(ids):
        raise ValueError("Verdict ids differ from locked condition ids")
    normalized = {}
    for key in ids:
        val = labels[key]
        if isinstance(val, str):
            val = val.strip().casefold()
        if val not in ("pass", "fail", "unclear"):
            raise ValueError("Expected pass, fail or unclear")
        normalized[key] = val
    return normalized


_TILE_KEY_RE = re.compile(r"^\D*(\d+)\D*$")


def parse_grid_rerank(raw: str, count: int) -> tuple[list[int], dict[int, float]]:
    """Parse listwise grid rerank output into a complete 1..count order and clamped 0..10 scores."""
    if count < 1:
        raise ValueError("Expected count >= 1")
    obj = _load_json_object(raw, strict_body=False)

    scores: dict[int, float] = {}
    raw_scores = obj.get("scores")
    if isinstance(raw_scores, dict):
        for k, v in raw_scores.items():
            idx = None
            if isinstance(k, int) and not isinstance(k, bool):
                idx = k
            elif isinstance(k, str):
                m = _TILE_KEY_RE.match(k.strip())
                if m:
                    idx = int(m.group(1))
            if idx is None or not (1 <= idx <= count):
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                val = float(v)
                if math.isfinite(val):
                    scores[idx] = max(0.0, min(10.0, val))
            elif isinstance(v, str):
                try:
                    val = float(v.strip())
                except ValueError:
                    continue
                if math.isfinite(val):
                    scores[idx] = max(0.0, min(10.0, val))

    ranking: list[int] = []
    seen: set[int] = set()
    raw_ranking = obj.get("ranking")
    if isinstance(raw_ranking, list):
        for item in raw_ranking:
            idx = None
            if isinstance(item, int) and not isinstance(item, bool):
                idx = item
            elif isinstance(item, str):
                m = _TILE_KEY_RE.match(item.strip())
                if m:
                    idx = int(m.group(1))
            if idx is not None and 1 <= idx <= count and idx not in seen:
                seen.add(idx)
                ranking.append(idx)

    if not ranking and not scores:
        raise ValueError("Empty or invalid grid rerank output")

    missing = sorted((i for i in range(1, count + 1) if i not in seen), key=lambda i: (-scores.get(i, -1.0), i))
    ranking.extend(missing)
    for pos, idx in enumerate(ranking):
        if idx not in scores:
            scores[idx] = 10.0 * (count - pos) / count
    return ranking, scores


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
