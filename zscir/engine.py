"""Inference on a single unlabeled query. Replay and live use the same code."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from baseline import rankers, reference

from . import path, schema, selector
from .common import digest


def check_midpoints(ids, a, b, intervals):
    for row in intervals:
        mid = (row["left"] + row["right"]) / 2
        if path.winner(ids, path.interpolate(a, b, mid)) != row["id"]:
            raise ValueError(f"Wrong envelope winner: {row['id']}")


class QuerySession:
    """A fresh instance per replay query, or per (method, query, repeat) live."""

    def __init__(self, cfg, model, query, pool, vectors, lookup, open_image):
        if set(query) != {"id", "reference", "instruction", "group"}:
            raise ValueError("Unexpected query fields")
        self.cfg, self.model, self.query = cfg, model, query
        self.open = open_image
        self.ref = self.open(query["reference"])
        self.ids = [i for i in pool if i != query["reference"]]
        self.lookup, self.vectors = lookup, vectors
        self.indices = np.fromiter((lookup[i] for i in self.ids), dtype=int)
        self.stats = {}
        self.evidence = {}
        self.scores = {}
        self.verdicts, self.probs = {}, {}
        self.pairs = None
        self.errors = {}

    def add_time(self, key, start):
        self.stats[key] = self.stats.get(key, 0.0) + perf_counter() - start

    def scores_for(self, text):
        start = perf_counter()
        t = self.model.encode_texts([text])[0]
        # Gather only scores when the pool spans almost the entire index.
        if len(self.indices) * 2 >= len(self.vectors):
            s = (self.vectors @ t)[self.indices]
        else:
            s = self.vectors[self.indices] @ t
        self.add_time("retrieval_seconds", start)
        return t, s.astype(np.float64)

    def initial(self):
        instruction = self.query["instruction"]
        error = ""
        try:
            raw = self.model.generate("initial", [self.ref], instruction=instruction)
            q0, conditions = schema.parse_initial(raw, instruction)
            if not conditions:
                error = "empty"
        except (ValueError, RuntimeError) as exc:
            self.errors["initial"] = type(exc).__name__
            error, q0, conditions = "initial", instruction, []
        t0, a = self.scores_for(q0)
        self.scores.update(t0=t0, a=a)
        ranked = path.order(self.ids, a)
        top = np.partition(a, -2)[-2:] if len(a) > 1 else [0.0, 0.0]
        self.evidence.update(
            id=self.query["id"],
            q0=q0,
            conditions=conditions,
            D=sum(1 for c in conditions if c.get("positive") and c.get("negative")),
            A=ranked[0],
            feedback=ranked[:3],
            gap=float(top[-1] - top[-2]),
            error=error,
            failures=self.errors,
            pool_hash=digest(self.ids),
        )

    def rewrite(self, nofb=False, need_path=True):
        info = self.evidence
        item = {} if nofb else info
        error = info["error"] if info["error"] in ("initial", "empty") else ""
        q1 = None
        prefix = "nofb_" if nofb else ""
        if not error:
            task = "nofb" if nofb else "rewrite"
            images = [self.ref] + ([] if nofb else [self.open(i) for i in info["feedback"]])
            try:
                raw = self.model.generate(
                    task,
                    images,
                    instruction=self.query["instruction"],
                    q0=info["q0"],
                    conditions=info["conditions"],
                )
                q1 = schema.parse_rewrite(raw)
            except (ValueError, RuntimeError) as exc:
                self.errors[task] = type(exc).__name__
                error = "rewrite"
        s = self.scores
        t1, b = (s["t0"], s["a"]) if error else self.scores_for(q1)
        s[prefix + "b"], s[prefix + "t1"] = b, t1
        start = perf_counter()
        intervals = path.intermediates(self.ids, s["a"], b) if need_path else None
        if intervals:
            check_midpoints(self.ids, s["a"], b, intervals)
        self.add_time("path_seconds", start)
        item.update(
            q1=q1, error=error, intervals=intervals, K=len(intervals or []), F=path.winner(self.ids, b)
        )
        if nofb:
            info["nofb"] = item

    def restore(self, info, scores):
        if info["id"] != self.query["id"] or digest(self.ids) != info["pool_hash"]:
            raise ValueError("Gallery or query changed during replay")
        self.evidence, self.scores = info, scores
        self.errors = info["failures"]
        for key in ("", "nofb"):
            if key and key not in info:
                continue
            item = info[key] if key else info
            a, b = scores["a"], scores["nofb_b" if key else "b"]
            if path.winner(self.ids, a) != info["A"] or path.winner(self.ids, b) != item["F"]:
                raise ValueError("Changed endpoints")
            check_midpoints(self.ids, a, b, item["intervals"])

    def probabilities(self, names):
        if not self.evidence["D"]:
            return {}
        start = perf_counter()
        unseen = [i for i in names if i not in self.probs]
        if unseen:
            if self.pairs is None:
                texts = [
                    c[key]
                    for c in self.evidence["conditions"]
                    if c.get("positive") and c.get("negative")
                    for key in ("positive", "negative")
                ]
                self.pairs = self.model.encode_texts(texts)
            logits = self.vectors[[self.lookup[i] for i in unseen]] @ self.pairs.T
            prob = selector.sigmoid_scores(logits[:, ::2], logits[:, 1::2], self.cfg["tau"])
            self.probs.update(zip(unseen, prob.tolist()))
        self.add_time("attribute_seconds", start)
        return {i: self.probs[i] for i in names}

    def verify(self, name):
        if name not in self.verdicts:
            start = perf_counter()
            conditions = self.evidence["conditions"]
            try:
                raw = self.model.generate(
                    "verify",
                    [self.ref, self.open(name)],
                    instruction=self.query["instruction"],
                    conditions=conditions,
                )
                verdict = schema.parse_verdict(raw, conditions)
            except (ValueError, RuntimeError) as exc:
                self.errors["verify:" + name] = type(exc).__name__
                verdict = None
            self.verdicts[name] = verdict
            self.add_time("verification_seconds", start)
        return self.verdicts[name]

    def skip(self, method, random_skip):
        if self.evidence.get("error") in ("initial", "empty"):
            return False
        if method == "P-random":
            return random_skip
        return method == "P-gate" and self.evidence["gap"] > self.cfg["thresholds"][1]

    def run(self, method, seed, random_skip=False, live=False):
        independent = method.startswith("R") and method not in ("R3", "RRF")
        if live and not independent:
            self.initial()
            if method != "B0" and not self.skip(method, random_skip):
                self.rewrite(nofb=method == "P-noFB", need_path=False)
        info, scores = self.evidence, self.scores
        item = info.get("nofb", info) if method == "P-noFB" else info
        error = "" if independent else item["error"]
        start = perf_counter()
        if independent or (method == "R3" and not error):
            result = reference.run(
                method,
                self.cfg["dataset"],
                self.ids,
                self.vectors[self.indices],
                self.ref,
                self.query["instruction"],
                self.model,
                t0=scores.get("t0"),
                t1=scores.get("t1"),
            )
            result.setdefault("M", None)
            result.setdefault("lambda", None)
            result.setdefault("verified", [])
        else:
            result = rankers.rank(
                "B1" if method == "R3" else method,
                self.ids,
                scores["a"],
                scores.get("nofb_b" if method == "P-noFB" else "b"),
                self.probabilities,
                self.verify,
                beta=self.cfg["beta"],
                gamma=self.cfg["gamma"],
                seed=int(digest([self.query["id"], seed])[:16], 16),
                skip=self.skip(method, random_skip),
                intervals=item.get("intervals"),
                error=error,
            )
        self.add_time("ranking_inclusive_seconds", start)
        result["skip"] = result["reason"] == "skip"
        result["error"] = "" if result["skip"] or (method == "B0" and error == "rewrite") else error
        if any(self.verdicts.get(i) is None for i in result["verified"]):
            result["error"] = "verify"
        if "fallback" in result["reason"]:
            result["error"] = result["reason"]
        return result

    def candidate_record(self):
        record = self.evidence.copy()
        record["p"] = self.probs
        for item in [record] + ([record["nofb"]] if "nofb" in record else []):
            intervals = item["intervals"]
            p = self.probs if all(r["id"] in self.probs for r in intervals) else {}
            item["intervals"] = selector.score_intervals(
                intervals, record["A"], p, beta=self.cfg["beta"], gamma=self.cfg["gamma"]
            )
        return record
