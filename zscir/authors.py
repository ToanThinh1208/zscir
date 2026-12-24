"""Pinned native entry points and independent paired rescoring."""

import argparse
import shlex
import subprocess
import time
from pathlib import Path

import numpy as np

from .common import PROJECT, file_hash, lines, read, save, table
from .metrics import cluster_ci, cluster_draws, metrics
from .proposal_pipeline import _scored, setup_run

PINS = read(PROJECT / "config/authors.json")


def verify(repo, pin):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    if (
        Path(git("rev-parse", "--show-toplevel")).resolve() != repo.resolve()
        or git("rev-parse", "HEAD") != pin["commit"]
        or git("status", "--porcelain", "--untracked-files=no")
    ):
        raise ValueError("Wrong checkout or modified tracked files")
    return git("ls-files", "--others", "--exclude-standard").splitlines()


def native(action, name, base, step=1, extra=()):
    pin = PINS[name]
    repo = base / name
    if action == "fetch" and not repo.exists():
        repo.mkdir(parents=True)
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        subprocess.run(
            ["git", "-C", str(repo), "fetch", "--depth=1", pin["url"], pin["commit"]], check=True
        )
        subprocess.run(["git", "-C", str(repo), "checkout", "--detach", "FETCH_HEAD"], check=True)
    other = verify(repo, pin)
    print(name, pin["commit"], "untracked:", len(other), flush=True)
    if action != "run":
        return
    if not 1 <= step <= len(pin["commands"]):
        raise ValueError("No such native step")
    cmd = shlex.split(pin["commands"][step - 1]) + list(extra)
    log = base / "logs" / f"{name}-{time.time_ns()}.json"
    record = dict(name=name, commit=pin["commit"], command=cmd, untracked=other, verified_after=False)
    save(log, record)
    result = subprocess.run(cmd, cwd=repo)
    record["returncode"] = result.returncode
    save(log, record)
    verify(repo, pin)
    save(log, dict(record, verified_after=True))
    result.check_returncode()


def predictions(path, qs, ds, fmt):
    if fmt == "jsonl":
        yield from lines(path)
        return
    if fmt != "circo-map" or ds != "circo":
        raise ValueError("Unknown format for dataset")
    import json

    from .data import image_id

    def unique(pairs):
        result = dict(pairs)
        if len(pairs) != len(result):
            raise ValueError("Duplicate query")
        return result

    data = json.loads(path.read_text(), object_pairs_hook=unique)
    if data.keys() != qs.keys():
        raise ValueError("Unexpected CIRCO split")
    for i, ids in data.items():
        if not isinstance(ids, list):
            raise ValueError("Expected a list of image IDs")
        ref = qs[i]["reference"]
        order = [image_id(j) for j in ids]
        if len(set(order)) != len(order):
            raise ValueError("Duplicate image")
        yield dict(id=i, reference=ref, ranking=[j for j in order if j != ref][:50])


def paired(ctx, path, fmt="jsonl"):

    rows, _ = _scored(ctx)
    ours = {r["id"]: r["metrics"] for r in rows if r["method"] == "P"}
    lock = ctx.root / "lock"
    qs = {q["id"]: q for q in lines(lock / "queries.jsonl")}
    if not qs or ours.keys() != qs.keys():
        raise ValueError("Incomplete P")
    cfg = ctx.cfg
    ds = cfg["dataset"]
    pools = {k: set(v) for k, v in read(lock / "pools.json").items()}
    labels = {label["id"]: label for label in lines(lock / "labels.jsonl")}
    scores = {}
    for row in predictions(path, qs, ds, fmt):
        i = row["id"]
        if i in scores or i not in qs:
            raise ValueError("Duplicate or foreign query")
        q = qs[i]
        order = row["ranking"]
        if not isinstance(order, list) or row["reference"] != q["reference"]:
            raise ValueError("Invalid reference or ranking")
        pool = pools[i if ds == "genecis" else q["group"]]
        ref = q["reference"]
        n = len(pool) - int(ref in pool)
        if len(order) != n and not (ds == "circo" and len(order) == min(50, n)):
            raise ValueError("Incomplete ranking")
        if ref in order or not pool.issuperset(order):
            raise ValueError("Wrong gallery")
        scores[i] = metrics(ds, order, labels[i])
    if scores.keys() != qs.keys():
        raise ValueError("Missing queries")
    refs = [q["reference"] for q in qs.values()]
    expected_groups = {"fashioniq": ("dress", "shirt", "toptee"), "genecis": ("focus_attribute", "change_attribute", "focus_object", "change_object")}.get(ds)
    present_groups = {q["group"] for q in qs.values()}
    has_macro = expected_groups is not None and set(expected_groups) <= present_groups
    for key in next(iter(scores.values())):
        a = np.array([ours[i][key] for i in qs])
        b = np.array([scores[i][key] for i in qs])
        lo, hi = cluster_ci(a - b, refs, seed=cfg["seed"], bootstrap=cfg["bootstrap"])
        yield dict(
            mode=cfg["mode"],
            dataset=ds,
            split=cfg["split"],
            aggregation="micro",
            metric=key,
            n=len(qs),
            P=a.mean(),
            external=b.mean(),
            delta=(a - b).mean(),
            low=lo,
            high=hi,
        )
        if has_macro:
            rng = np.random.default_rng(cfg["seed"])
            p_means, e_means, d_draws = [], [], []
            for g in expected_groups:
                g_ids = [qid for qid, q in qs.items() if q["group"] == g]
                ga = np.array([ours[i][key] for i in g_ids])
                gb = np.array([scores[i][key] for i in g_ids])
                g_refs = [qs[i]["reference"] for i in g_ids]
                p_means.append(ga.mean())
                e_means.append(gb.mean())
                d_draws.append(cluster_draws(ga - gb, g_refs, rng, cfg["bootstrap"])[:, 0])
            macro_draws = np.mean(d_draws, axis=0)
            mlo, mhi = np.quantile(macro_draws, [0.025, 0.975])
            yield dict(
                mode=cfg["mode"],
                dataset=ds,
                split=cfg["split"],
                aggregation="macro",
                metric=key,
                n=len(qs),
                P=float(np.mean(p_means)),
                external=float(np.mean(e_means)),
                delta=float(np.mean(p_means) - np.mean(e_means)),
                low=float(mlo),
                high=float(mhi),
            )


def compare(root, manifest):
    ctx = setup_run(mode="posthoc", run_dir=root)
    meta = read(manifest)
    name = meta["method"]
    if meta["commit"] != PINS[name]["commit"] or meta["protocol_sha256"] != file_hash(
        root / "lock/locked.json"
    ):
        raise ValueError("Wrong commit or protocol")
    path = manifest.parent / meta["predictions"]
    sha = file_hash(path)
    if sha != meta["sha256"]:
        raise ValueError("Prediction checksum mismatch")
    result = list(paired(ctx, path, meta.get("format", "jsonl")))
    if file_hash(path) != sha:
        raise ValueError("Predictions changed")
    out = root / "authors" / name / sha
    save(out / "declared_source.json", meta)
    table(out / "paired.csv", [dict(method=name, **r) for r in result])
    print(out / "paired.csv")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("fetch", "verify", "run"):
        p = sub.add_parser(action)
        p.add_argument("name", choices=PINS)
        p.add_argument("--base", type=Path, default=Path("../author_sources"))
        if action == "run":
            p.add_argument("--step", type=int, default=1)
            p.add_argument("--args", nargs=argparse.REMAINDER, default=[])
    p = sub.add_parser("compare")
    p.add_argument("root", type=Path)
    p.add_argument("manifest", type=Path)
    args = parser.parse_args()
    if args.action == "compare":
        compare(args.root, args.manifest)
    else:
        native(args.action, args.name, args.base, getattr(args, "step", 1), getattr(args, "args", []))


if __name__ == "__main__":
    main()
