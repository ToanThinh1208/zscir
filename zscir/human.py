"""Two-stage, blinded CIRR annotation and paired human evaluation of H2.

No target, model condition, retrieval score or VLM label enters this module.
Only hand-entered cells in the two raters' sheets, consensus and adjudication
are consumed. See docs/human.md for the workflow and metric definitions.
"""

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

METHODS = ("B0", "P", "P-count", "B4")
BASE = ("query", "reference", "instruction")
ITEM = BASE + ("candidate", "condition_id", "condition")
LABELS = {
    "pass": "pass",
    "fail": "fail",
    "unclear": "unclear",
    "đạt": "pass",
    "vi phạm": "fail",
    "chưa rõ": "unclear",
}


def _write(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _lock(path, data):
    """A changed sample, image mapping or condition list invalidates old ratings."""
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != data:
            raise ValueError(f"Blind annotation lock mismatch: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _sheet(path, items, column):
    """Create once, then read by immutable fields. Row order is immaterial."""
    fields = (BASE if column == "conditions" else ITEM) + (column,)
    if not path.exists():
        _write(path, fields, items)
    positions = {tuple(item[f] for f in fields[:-1]): i for i, item in enumerate(items)}
    values = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or ()) != set(fields) or len(reader.fieldnames) != len(fields):
            raise ValueError(f"Unexpected human worksheet columns: {path}")
        for line, row in enumerate(reader, start=2):
            key = tuple(row[f] for f in fields[:-1])
            if None in row or key not in positions or positions[key] in values:
                raise ValueError(f"Unknown or duplicate item: {path}:{line}")
            value = (row[column] or "").strip()
            if value and column == "label":
                value = LABELS.get(value.casefold())
                if not value:
                    raise ValueError(f"Expected pass/fail/unclear: {path}:{line}")
            values[positions[key]] = value
    return [values.get(i, "") for i in range(len(items))]


def _sample(cfg, queries, rows, n):
    # Selection precedes inspecting any decision or candidate.
    rng = random.Random(cfg["seed"])
    queries = sorted(queries, key=lambda q: q["id"])
    if len({q["id"] for q in queries}) != len(queries):
        raise ValueError("Duplicate CIRR query in H2 sample frame")
    if len(queries) < n:
        return [], {}
    chosen = rng.sample(queries, n)
    outputs = {q["id"]: {} for q in chosen}
    for row in rows:
        qid, method = row["id"], row["method"]
        if qid in outputs and method in METHODS:
            if method in outputs[qid]:
                raise ValueError(f"Duplicate H2 prediction: {qid} {method}")
            outputs[qid][method] = row
    key, items = {}, []
    for i, query in enumerate(chosen, 1):
        results = outputs[query["id"]]
        if len(results) != len(METHODS):
            return [], {}
        if results["P"].get("M") != results["P-count"].get("M"):
            raise ValueError("H2 requires identical M in P and P-count")
        token = f"Q{i:04d}"
        ids = sorted({r["top"] for r in results.values()})
        rng.shuffle(ids)
        images = {f"{token}_{j}": img for j, img in enumerate(ids, 1)}
        aliases = {img: alias for alias, img in images.items()}
        key[token] = {
            "id": query["id"],
            "reference": query["reference"],
            "images": images,
            "methods": {m: aliases[results[m]["top"]] for m in METHODS},
        }
        items.append(dict(query=token, reference=token + "_ref", instruction=query["instruction"]))
    return items, key


def export_images(root, gallery):
    """Opt-in local assets for authorized raters. Never include in a report ZIP."""
    base = Path(root) / "human"
    key = json.loads((base / "private/key.json").read_text(encoding="utf-8"))
    directory = base / "local_images"
    directory.mkdir(exist_ok=True)
    for token, entry in key.items():
        images = {token + "_ref": entry["reference"]}
        if (base / "blinded.csv").is_file():
            images.update(entry["images"])
        for name, image_id in images.items():
            image = gallery[image_id].open()
            image.info.clear()
            image.save(directory / (name + ".png"))
    return directory


def _ratio(num, den):
    return num / den if den else None


def _agreement(first, second):
    n = len(first)
    if not n:
        return None, None
    a, b = Counter(first), Counter(second)
    observed = sum(x == y for x, y in zip(first, second)) / n
    expected = sum(a[k] * b[k] for k in a) / n**2
    return observed, _ratio(observed - expected, 1 - expected)


def _cluster_ci(samples, cfg):
    """Resample whole reference clusters including queries with no A pass."""
    sums = defaultdict(lambda: [0, 0])
    for ref, eligible, delta in samples:
        sums[ref][0] += delta
        sums[ref][1] += eligible
    totals = np.asarray(list(sums.values()), dtype=np.int64)
    rng = np.random.default_rng(cfg["seed"])
    ratios = []
    for start in range(0, cfg["bootstrap"], 512):
        k = min(512, cfg["bootstrap"] - start)
        draws = rng.integers(0, len(totals), size=(k, len(totals)))
        num, den = totals[draws].sum(axis=1).T
        valid = den > 0
        ratios.extend(num[valid] / den[valid])
    if not ratios:
        return None, None, 0
    low, high = np.percentile(ratios, [2.5, 97.5])
    return float(low), float(high), len(ratios)


def _score(key, items, labels, cfg, pessimistic=False):
    evidence = defaultdict(dict)
    for item, label in zip(items, labels):
        evidence[item["candidate"]][item["condition_id"]] = label
    losses, recovered, unclear, beneficial = (Counter() for _ in range(4))
    eligible = opportunities = missed = n_conditions = 0
    samples = []
    for entry in key.values():
        ratings = {m: evidence[token] for m, token in entry["methods"].items()}
        kept = {c for c, v in ratings["B0"].items() if v == "pass"}
        failed = {c for c, v in ratings["B0"].items() if v == "fail"}
        eligible += bool(kept)
        opportunities += len(failed)
        n_conditions += len(ratings["B0"])
        lost, repaired = {}, {}
        for method, verdict in ratings.items():
            passed = {c for c, v in verdict.items() if v == "pass"}
            lost[method] = (
                not kept <= passed if pessimistic else any(verdict[c] == "fail" for c in kept)
            )
            losses[method] += lost[method]
            unclear[method] += sum(v == "unclear" for v in verdict.values())
            recovered[method] += len(failed & passed)
            repaired[method] = kept <= passed and bool(failed & passed)
            beneficial[method] += repaired[method]
        missed += repaired["P-count"] and not repaired["P"]
        samples.append((entry["reference"], bool(kept), lost["P"] - lost["P-count"]))
    low, high, valid = _cluster_ci(samples, cfg)
    result = dict(
        analysis="pessimistic" if pessimistic else "primary",
        denominator=eligible,
        p_loss=losses["P"],
        count_loss=losses["P-count"],
        delta=_ratio(losses["P"] - losses["P-count"], eligible),
        ci_low=low,
        ci_high=high,
        bootstrap_valid=valid,
        missed=missed,
        recovery_denominator=opportunities,
        rated_conditions=n_conditions,
    )
    for method in METHODS:
        result[method + "_loss_n"] = losses[method]
        result[method + "_loss_rate"] = _ratio(losses[method], eligible)
        result[method + "_recovered_n"] = recovered[method]
        result[method + "_recovery_rate"] = _ratio(recovered[method], opportunities)
        result[method + "_beneficial_n"] = beneficial[method]
        result[method + "_unclear_rate"] = _ratio(unclear[method], n_conditions)
    return result


def evaluate(root: Path, cfg: dict, queries: list[dict], rows: list[dict], gallery: dict) -> dict:
    """Advance one blinded study. No image copies or model calls on this path."""
    root = Path(root)
    base = root / "human"
    result = dict(
        dataset=cfg["dataset"],
        mode=cfg["mode"],
        status="not_applicable",
        complete=False,
        stage="skipped",
        n=0,
        missing=0,
        missing_cells=0,
        n_ge3=None,
        denominator=None,
        count_loss=None,
        p_loss=None,
        delta=None,
        ci_low=None,
        ci_high=None,
        missed=None,
        kappa=None,
        agreement=None,
        unclear_rate=None,
    )

    def finish(*analyses):
        data = [{**result, **a} for a in analyses] or [result]
        _write(root / "report/tables/table_h2.csv", list(data[0]), data)
        return data[0]

    if cfg["dataset"] != "cirr" or cfg["mode"] not in ("pilot", "full"):
        return finish()
    n = 120 if cfg["mode"] == "pilot" else 300
    result.update(status="pending", stage="conditions", n=n, missing=n)
    inputs, key = _sample(cfg, queries, rows, n)
    if not key:
        result.update(stage="predictions")
        return finish()
    _lock(base / "private/key.json", key)

    def awaiting(items, *columns):
        missing = [
            item["query"] for column in columns for item, value in zip(items, column) if not value
        ]
        result.update(missing=len(set(missing)), missing_cells=len(missing))
        return bool(missing)

    raters = [base / "rater1", base / "rater2"]
    individual = [_sheet(r / "conditions.csv", inputs, "conditions") for r in raters]
    if awaiting(inputs, *individual):
        return finish()
    consensus = _sheet(base / "consensus.csv", inputs, "conditions")
    if awaiting(inputs, consensus):
        return finish()

    items = []
    counts = []
    for entry, text in zip(inputs, consensus):
        conditions = [] if text == "-" else [c.strip() for c in text.split("|")]
        if not all(conditions) or len(set(conditions)) != len(conditions):
            raise ValueError(f"Empty or repeated condition at {entry['query']}")
        counts.append(len(conditions))
        for alias in key[entry["query"]]["images"]:
            for i, condition in enumerate(conditions, 1):
                items.append(dict(**entry, candidate=alias, condition_id=f"C{i}", condition=condition))
    _lock(base / "private/conditions.json", dict(zip(key, consensus)))
    _write(base / "blinded.csv", ITEM, items)
    result.update(stage="ratings", n_ge3=sum(k >= 3 for k in counts), unique_items=len(items))
    first, second = [_sheet(r / "ratings.csv", items, "label") for r in raters]
    if awaiting(items, first, second):
        return finish()
    paired = [dict(**item, rater1=x, rater2=y) for item, x, y in zip(items, first, second)]
    _write(base / "ratings.csv", ITEM + ("rater1", "rater2"), paired)
    agreement, kappa = _agreement(first, second)
    conflicts = [i for i, (x, y) in enumerate(zip(first, second)) if x != y]
    result.update(agreement=agreement, kappa=kappa, stage="adjudication", conflicts=len(conflicts))
    disputed = [items[i] for i in conflicts]
    decisions = _sheet(base / "adjudication.csv", disputed, "label")
    if awaiting(disputed, decisions):
        return finish()
    labels = list(first)
    for i, value in zip(conflicts, decisions):
        labels[i] = value
    result.update(
        complete=True, stage="done", unclear_rate=_ratio(labels.count("unclear"), len(labels))
    )
    primary = _score(key, items, labels, cfg)
    result.update(status="complete" if primary["denominator"] else "undefined")
    return finish(primary, _score(key, items, labels, cfg, pessimistic=True))
