"""Configuration loader, YAML fallback, policy presets, and stable SHA-256 hashing for VARE-CIR V7."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

from zscir.common import PROJECT, atomic, digest

DEFAULT_CONFIG_PATH = PROJECT / "configs" / "vare_v7.yaml"

REQUIRED_V61_KEYS: tuple[str, ...] = (
    "clip_model",
    "clip_pretrained",
    "clip_repo",
    "clip_revision",
    "vlm_model",
    "vlm_revision",
    "alphas",
    "alpha_weights",
    "r1_slerp_alpha",
    "lse_tau",
    "rrf_k",
    "rrf_weights",
    "pool_save_k",
    "k_ref_small",
    "k_init",
    "k_max",
    "verify_min_pixels",
    "verify_max_pixels",
    "verify_batch_size",
    "verify_prompt_mode",
    "w_r",
    "z_clip",
    "z_r_clip",
    "tau_anchor",
    "tau_reflect",
    "max_anchors",
    "real_i2i_k",
    "real_i2i_aggregate",
    "beta_anchor_high",
    "beta_anchor_mid",
    "hybrid_i2i_k",
    "hybrid_rocchio_k",
    "low_expand_k",
    "lever2_low_mode",
    "rocchio_init_alpha",
    "rocchio_pos_weight",
    "rocchio_neg_weight_mid",
    "rocchio_neg_weight_low",
    "rocchio_neg_top_m",
    "rocchio_neg_max_k",
    "rocchio_neg_tau",
    "enable_2hop_rescue",
    "two_hop_k",
    "reflect_feedback_k",
    "reflect_new_k",
    "lever3_enabled",
    "seed",
    "bootstrap",
    "prompts",
)

POLICY_NAMES: tuple[str, ...] = (
    "v61_k80",
    "m1",
    "m2_skip",
    "m2_margin",
    "m2_full",
    "m1_m2",
    "m3",
    "m1_m3",
    "m2_m3",
    "m1_m2_m3",
)
ALL_POLICY_NAME = "all"
CLI_POLICY_CHOICES: tuple[str, ...] = (ALL_POLICY_NAME, *POLICY_NAMES)

_NUM_INT_RE = re.compile(r"^-?\d+$")
_NUM_FLOAT_RE = re.compile(r"^-?(?:\d+\.\d*|\.\d+|\d+[eE][+-]?\d+|\d+\.\d+[eE][+-]?\d+)$")


def _try_import_yaml():
    try:
        import yaml  # type: ignore

        return yaml
    except ImportError:
        return None


def _split_inline_list(inner: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    in_quote: str | None = None
    escape = False
    for ch in inner:
        if escape:
            buf.append(ch)
            escape = False
            continue
        if ch == "\\" and in_quote == '"':
            buf.append(ch)
            escape = True
            continue
        if ch in ('"', "'"):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
            buf.append(ch)
            continue
        if ch == "," and in_quote is None:
            item = "".join(buf).strip()
            if item:
                parts.append(item)
            buf = []
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _strip_comment(line: str) -> str:
    in_quote: str | None = None
    escape = False
    for i, ch in enumerate(line):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_quote == '"':
            escape = True
            continue
        if ch in ('"', "'"):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
            continue
        if ch == "#" and in_quote is None:
            if i == 0 or line[i - 1].isspace():
                return line[:i].rstrip()
    return line.rstrip()


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if val == "" or val in ("null", "Null", "NULL", "~"):
        return None
    if val in ("true", "True", "TRUE"):
        return True
    if val in ("false", "False", "FALSE"):
        return False
    if val == "[]":
        return []
    if val == "{}":
        return {}
    if val.startswith('"') and val.endswith('"') and len(val) >= 2:
        return json.loads(val)
    if val.startswith("'") and val.endswith("'") and len(val) >= 2:
        return val[1:-1].replace("''", "'")
    if val.startswith("[") and val.endswith("]"):
        return [_parse_scalar(item) for item in _split_inline_list(val[1:-1])]
    if _NUM_INT_RE.match(val):
        return int(val)
    if _NUM_FLOAT_RE.match(val):
        return float(val)
    return val


def _split_key_value(content: str) -> tuple[str, str]:
    in_quote: str | None = None
    escape = False
    for i, ch in enumerate(content):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_quote == '"':
            escape = True
            continue
        if ch in ('"', "'"):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
            continue
        if ch == ":" and in_quote is None:
            if i + 1 == len(content) or content[i + 1].isspace():
                key = content[:i].strip()
                if (key.startswith('"') and key.endswith('"')) or (
                    key.startswith("'") and key.endswith("'")
                ):
                    key = str(_parse_scalar(key))
                return key, content[i + 1 :].strip()
    raise ValueError(f"Invalid YAML mapping line: {content!r}")


def _parse_yaml_stdlib(text: str) -> dict[str, Any]:
    """Minimal, strict YAML subset parser (dicts, lists, quoted/unquoted scalars, comments)."""
    tokens: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        if "\t" in raw_line[: len(raw_line) - len(raw_line.lstrip(" \t"))]:
            raise ValueError(f"Tabs are not allowed in YAML indentation: {raw_line!r}")
        cleaned = _strip_comment(raw_line)
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        tokens.append((indent, cleaned.lstrip(" ")))

    if not tokens:
        return {}

    def _parse_block(idx: int, min_indent: int) -> tuple[Any, int]:
        indent, content = tokens[idx]
        if indent < min_indent:
            raise ValueError(f"Unexpected indentation at line: {content!r}")
        if content.startswith("- ") or content == "-":
            arr: list[Any] = []
            while idx < len(tokens):
                cur_indent, cur_content = tokens[idx]
                if cur_indent < indent:
                    break
                if cur_indent != indent or not (cur_content.startswith("- ") or cur_content == "-"):
                    break
                item_str = cur_content[1:].strip()
                idx += 1
                if item_str == "":
                    if idx < len(tokens) and tokens[idx][0] > indent:
                        val, idx = _parse_block(idx, tokens[idx][0])
                    else:
                        val = None
                else:
                    val = _parse_scalar(item_str)
                arr.append(val)
            return arr, idx

        mapping: dict[str, Any] = {}
        while idx < len(tokens):
            cur_indent, cur_content = tokens[idx]
            if cur_indent < indent:
                break
            if cur_indent != indent:
                raise ValueError(f"Inconsistent indentation at line: {cur_content!r}")
            if cur_content.startswith("- ") or cur_content == "-":
                break
            key, val_str = _split_key_value(cur_content)
            idx += 1
            if val_str == "":
                if idx < len(tokens) and tokens[idx][0] > indent:
                    val, idx = _parse_block(idx, tokens[idx][0])
                else:
                    val = {}
            else:
                val = _parse_scalar(val_str)
            if key in mapping:
                raise ValueError(f"Duplicate YAML key: {key!r}")
            mapping[key] = val
        return mapping, idx

    result, next_idx = _parse_block(0, 0)
    if next_idx != len(tokens):
        raise ValueError(f"Unparsed YAML trailing content at: {tokens[next_idx][1]!r}")
    if not isinstance(result, dict):
        raise ValueError("Top-level YAML config must be a mapping")
    return result


def _emit_scalar_stdlib(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return repr(val)
    return json.dumps(str(val), ensure_ascii=False)


def _dump_yaml_stdlib(obj: Any, indent: int = 0) -> str:
    pad = " " * indent
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        lines_out: list[str] = []
        for k, v in obj.items():
            key_str = str(k)
            if not re.match(r"^[A-Za-z0-9_.-]+$", key_str):
                key_str = json.dumps(key_str, ensure_ascii=False)
            if isinstance(v, dict):
                if not v:
                    lines_out.append(f"{pad}{key_str}: {{}}")
                else:
                    lines_out.append(f"{pad}{key_str}:")
                    lines_out.append(_dump_yaml_stdlib(v, indent + 2))
            elif isinstance(v, (list, tuple)):
                if not v:
                    lines_out.append(f"{pad}{key_str}: []")
                elif all(not isinstance(x, (dict, list, tuple)) for x in v):
                    inline = ", ".join(_emit_scalar_stdlib(x) for x in v)
                    lines_out.append(f"{pad}{key_str}: [{inline}]")
                else:
                    lines_out.append(f"{pad}{key_str}:")
                    for x in v:
                        if isinstance(x, (dict, list, tuple)):
                            lines_out.append(f"{pad}  -")
                            lines_out.append(_dump_yaml_stdlib(x, indent + 4))
                        else:
                            lines_out.append(f"{pad}  - {_emit_scalar_stdlib(x)}")
            else:
                lines_out.append(f"{pad}{key_str}: {_emit_scalar_stdlib(v)}")
        return "\n".join(lines_out)
    if isinstance(obj, (list, tuple)):
        if not obj:
            return "[]"
        return "[" + ", ".join(_emit_scalar_stdlib(x) for x in obj) + "]"
    return _emit_scalar_stdlib(obj)


def load_yaml(path: Path | str, *, force_stdlib: bool = False) -> dict[str, Any]:
    """Load a YAML mapping using PyYAML when available, or the deterministic stdlib fallback."""
    text = Path(path).read_text(encoding="utf-8")
    yaml_mod = None if force_stdlib else _try_import_yaml()
    if yaml_mod is not None:
        data = yaml_mod.safe_load(text)
    else:
        data = _parse_yaml_stdlib(text)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def dump_yaml(obj: dict[str, Any], *, force_stdlib: bool = False) -> str:
    """Serialize a dict to deterministic YAML text."""
    yaml_mod = None if force_stdlib else _try_import_yaml()
    if yaml_mod is not None:
        return yaml_mod.safe_dump(obj, sort_keys=True, allow_unicode=True)
    return _dump_yaml_stdlib(_sort_nested(obj)) + "\n"


def _sort_nested(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _sort_nested(obj[k]) for k in sorted(obj)}
    if isinstance(obj, list):
        return [_sort_nested(x) for x in obj]
    if isinstance(obj, tuple):
        return [_sort_nested(x) for x in obj]
    return obj


def validate_required_v61_keys(cfg: dict[str, Any]) -> None:
    """Fail fast if any required V6.1 parameter is missing or None."""
    missing = [key for key in REQUIRED_V61_KEYS if key not in cfg or cfg[key] is None]
    if missing:
        raise ValueError(
            "Missing required V6.1 configuration fields (refusing to guess defaults): "
            + ", ".join(missing)
        )
    if bool(cfg.get("lever3_enabled", False)):
        raise ValueError("Lever 3 must remain disabled in VARE-CIR V7 baseline config (lever3_enabled=false).")


def apply_policy_preset(cfg: dict[str, Any], policy_name: str) -> dict[str, Any]:
    """Apply a named policy preset (or `'all'` single-pass K50+K80 collection) onto a deep copy of `cfg`."""
    presets = cfg.get("policy_presets") or {}
    if policy_name == ALL_POLICY_NAME:
        base_name = "v61_k80"
        if base_name not in presets:
            raise ValueError(f"Missing base preset {base_name!r} required for policy='all'")
        out = copy.deepcopy(cfg)
        for k, v in presets[base_name].items():
            out[k] = copy.deepcopy(v)
        out["policy_name"] = ALL_POLICY_NAME
        out["collect_all_policies"] = True
        return out
    if policy_name not in presets:
        raise ValueError(
            f"Unknown policy preset {policy_name!r}. Valid presets: {[ALL_POLICY_NAME, *sorted(presets)]}"
        )
    out = copy.deepcopy(cfg)
    for k, v in presets[policy_name].items():
        out[k] = copy.deepcopy(v)
    out["policy_name"] = policy_name
    out["collect_all_policies"] = False
    return out


def compute_prompt_hash(cfg: dict[str, Any]) -> str:
    payload = {
        "prompts": cfg.get("prompts") or {},
        "genecis_prompt_mode": cfg.get("genecis_prompt_mode", "generic"),
        "genecis_task_prompts": cfg.get("genecis_task_prompts") or {},
        "fashioniq_structured_prompt": bool(cfg.get("fashioniq_structured_prompt", False)),
        "verify_prompt_mode": cfg.get("verify_prompt_mode", "ref_cand"),
    }
    return digest(payload)


def compute_config_hash(cfg: dict[str, Any]) -> str:
    # Exclude volatile runtime-only fields that do not change model outputs/rankings.
    volatile = {
        "soft_limit_minutes",
        "zip_every_minutes",
        "zip_every_queries",
        "checkpoints_zip_dirname",
    }
    semantic = {k: v for k, v in cfg.items() if k not in volatile}
    return digest(semantic)


def resolve_config(
    config_path: Path | str | None = None,
    *,
    policy_name: str | None = None,
    overrides: dict[str, Any] | None = None,
    force_stdlib_yaml: bool = False,
) -> tuple[dict[str, Any], str, str]:
    """Load, validate, apply preset/overrides, and return `(resolved_cfg, config_hash, prompt_hash)`."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    cfg = load_yaml(path, force_stdlib=force_stdlib_yaml)
    validate_required_v61_keys(cfg)

    chosen_policy = policy_name or str(cfg.get("policy_name", "v61_k80"))
    cfg = apply_policy_preset(cfg, chosen_policy)

    if overrides:
        for k, v in overrides.items():
            if v is not None:
                cfg[k] = copy.deepcopy(v)

    # Normalize sequence fields to lists for JSON/YAML consistency.
    for key in ("alphas", "alpha_weights", "rrf_weights", "k_milestones", "k_sweep"):
        if key in cfg and isinstance(cfg[key], tuple):
            cfg[key] = list(cfg[key])

    # Convenience alias for cer.retrieval/cer.index compatibility.
    cfg.setdefault("k1", int(cfg["k_max"]))

    validate_required_v61_keys(cfg)
    return cfg, compute_config_hash(cfg), compute_prompt_hash(cfg)


def save_resolved_config(cfg: dict[str, Any], path: Path | str, *, force_stdlib: bool = False) -> Path:
    out_path = Path(path)
    text = dump_yaml(cfg, force_stdlib=force_stdlib)
    with atomic(out_path) as f:
        f.write(text)
    return out_path
