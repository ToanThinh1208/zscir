"""Inference on a single unlabeled query. Replay and live use the same code."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from baseline import clip_slerp, rankers, reference

from . import montage, path, schema, selector
from .common import digest


_FALLBACK_WEIGHTS = {"cirr": 0.9, "circo": 0.8, "fashioniq": 0.8, "genecis": 0.8}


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
        self.ref_vector = np.asarray(vectors[lookup[query["reference"]]], dtype=np.float64)
        self.stats = {}
        self.evidence = {}
        self.scores = {}
        self.verdicts, self.probs = {}, {}
        self.pairs = None
        self.role_cache, self.role_specs, self.grid_reranks = {}, None, {}
        self.errors = {}
        self.error_details = {}

    def add_time(self, key, start):
        self.stats[key] = self.stats.get(key, 0.0) + perf_counter() - start

    def scores_for_vector(self, vec):
        start = perf_counter()
        arr = np.asarray(vec, dtype=self.vectors.dtype)
        # Gather only scores when the pool spans almost the entire index.
        if len(self.indices) * 2 >= len(self.vectors):
            s = (self.vectors @ arr)[self.indices]
        else:
            s = self.vectors[self.indices] @ arr
        self.add_time("retrieval_seconds", start)
        return s.astype(np.float64)

    def _slerp_ref_scores(self, text_vec):
        v4 = self.cfg.get("v4") or {}
        alphas = v4.get("alphas")
        if alphas:
            alpha_list = [float(a) for a in alphas]
            raw_w = v4.get("alpha_weights") or [1.0] * len(alpha_list)
            weights = np.asarray(raw_w, dtype=np.float64)
            if len(weights) != len(alpha_list) or weights.sum() <= 0:
                weights = np.full(len(alpha_list), 1.0 / len(alpha_list), dtype=np.float64)
            else:
                weights = weights / weights.sum()
            total = np.zeros(len(self.ids), dtype=np.float64)
            for alpha, w in zip(alpha_list, weights):
                q_vec = clip_slerp.slerp(self.ref_vector, text_vec, alpha)
                total += float(w) * self.scores_for_vector(q_vec)
            return total
        alpha = float(v4.get("alpha", 0.8))
        q_vec = clip_slerp.slerp(self.ref_vector, text_vec, alpha)
        return self.scores_for_vector(q_vec)

    def scores_for(self, text):
        start = perf_counter()
        t = self.model.encode_texts([text])[0]
        self.add_time("retrieval_seconds", start)
        return t, self.scores_for_vector(t)

    def _classify_parse_error(self, raw, exc):
        if not isinstance(raw, str):
            return "non_string"
        if "{" in raw and "}" not in raw:
            return "truncated"
        msg = str(exc).lower()
        if "truncated" in msg:
            return "truncated"
        if "duplicate" in msg:
            return "duplicate_key"
        if "no json" in msg:
            return "no_json"
        if "expecting" in msg or "json" in msg:
            return "json_decode"
        return type(exc).__name__

    def initial(self):
        instruction = self.query["instruction"]
        error = ""
        raw = None
        parse_diag = None
        initial_retried = False
        q0 = None
        conditions: list[dict] = []
        try:
            raw = self.model.generate("initial", [self.ref], instruction=instruction)
            q0, conditions, parse_diag = schema.parse_initial_detailed(raw, instruction)
            if not conditions:
                retry_raw = None
                initial_retried = True
                try:
                    retry_raw = self.model.generate(
                        "initial_conditions", [self.ref], instruction=instruction, q0=q0
                    )
                    retry_conditions, retry_diag = schema.parse_conditions_only(retry_raw, instruction)
                    if retry_conditions:
                        conditions = retry_conditions
                        parse_diag = dict(
                            retry_diag,
                            initial_missing_conditions_list=bool(
                                (parse_diag or {}).get("missing_conditions_list")
                            ),
                            retried_conditions=True,
                        )
                    else:
                        error = "empty"
                        self.error_details["initial"] = {
                            "reason": "no_conditions",
                            "raw_snippet": raw[:300] if isinstance(raw, str) else "",
                            "retry": "no_conditions",
                            "retry_snippet": retry_raw[:300] if isinstance(retry_raw, str) else "",
                        }
                except (ValueError, RuntimeError) as retry_exc:
                    error = "empty"
                    self.error_details["initial"] = {
                        "reason": "no_conditions",
                        "raw_snippet": raw[:300] if isinstance(raw, str) else "",
                        "retry": f"failed:{type(retry_exc).__name__}",
                        "retry_snippet": retry_raw[:300] if isinstance(retry_raw, str) else "",
                    }
        except (ValueError, RuntimeError) as exc:
            reason = self._classify_parse_error(raw, exc)
            self.errors["initial"] = type(exc).__name__
            self.error_details["initial"] = {
                "reason": reason,
                "message": str(exc)[:200],
                "raw_snippet": raw[:300] if isinstance(raw, str) else "",
            }
            # Attempt at most one lightweight q0-only retry when output started a JSON object
            # (e.g. truncated or malformed conditions) so we recover the visual caption.
            if isinstance(raw, str) and "{" in raw:
                retry_raw = None
                initial_retried = True
                try:
                    retry_raw = self.model.generate("initial_q0", [self.ref], instruction=instruction)
                    q0 = schema.parse_q0_only(retry_raw)
                    error = "empty"
                    self.error_details["initial"]["retry"] = "recovered_q0"
                except (ValueError, RuntimeError) as retry_exc:
                    self.error_details["initial"]["retry"] = f"failed:{type(retry_exc).__name__}"
                    self.error_details["initial"]["retry_snippet"] = (
                        retry_raw[:200] if isinstance(retry_raw, str) else ""
                    )
                    error, q0, conditions = "initial", instruction, []
            else:
                error, q0, conditions = "initial", instruction, []

        if error == "initial":
            # Replace subject-less raw instruction fallback with R1 (SLERP ref + instruction).
            t_instr = self.model.encode_texts([instruction])[0]
            w = _FALLBACK_WEIGHTS.get(self.cfg["dataset"], 0.8)
            t0 = clip_slerp.slerp(self.ref_vector, t_instr, w).astype(np.float32)
            a = self.scores_for_vector(t0)
        else:
            t0, a = self.scores_for(q0)
        self.scores.update(t0=t0, a=a)
        a_ref = self._slerp_ref_scores(t0)
        self.scores["a_ref"] = a_ref
        ref_t0_cos = float(np.clip(np.dot(self.ref_vector, t0), -1.0, 1.0))
        ranked = path.order(self.ids, a)
        feedback = path.order(self.ids, a_ref)[:3]
        top = np.partition(a, -2)[-2:] if len(a) > 1 else [0.0, 0.0]
        self.evidence.update(
            id=self.query["id"],
            q0=q0,
            conditions=conditions,
            D=sum(1 for c in conditions if c.get("positive") and c.get("negative")),
            A=ranked[0],
            feedback=feedback,
            gap=float(top[-1] - top[-2]),
            ref_t0_cos=ref_t0_cos,
            error=error,
            failures=self.errors,
            error_details=self.error_details,
            parse_diagnostics=parse_diag,
            initial_retried=initial_retried,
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
                self.error_details[task] = {
                    "reason": self._classify_parse_error(None, exc),
                    "message": str(exc)[:200],
                }
                error = "rewrite"
        s = self.scores
        t1, b = (s["t0"], s["a"]) if error else self.scores_for(q1)
        s[prefix + "b"], s[prefix + "t1"] = b, t1
        if error:
            s[prefix + "b_ref"] = s.get("a_ref", s["a"])
        else:
            s[prefix + "b_ref"] = self._slerp_ref_scores(t1)
        drift_cos = float(np.clip(np.dot(np.asarray(s["t0"], dtype=np.float64), np.asarray(t1, dtype=np.float64)), -1.0, 1.0))
        ref_t1_cos = float(np.clip(np.dot(self.ref_vector, np.asarray(t1, dtype=np.float64)), -1.0, 1.0))
        start = perf_counter()
        intervals = path.intermediates(self.ids, s["a"], b) if need_path else None
        if intervals:
            check_midpoints(self.ids, s["a"], b, intervals)
        self.add_time("path_seconds", start)
        item.update(
            q1=q1,
            error=error,
            intervals=intervals,
            K=len(intervals or []),
            F=path.winner(self.ids, b),
            drift_cos=drift_cos,
            ref_t1_cos=ref_t1_cos,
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

    def role_scores(self, names):
        conditions = self.evidence.get("conditions") or []
        if not conditions or not names:
            return {}
        start = perf_counter()
        unseen = [i for i in names if i not in self.role_cache and i in self.lookup]
        if unseen:
            if self.role_specs is None:
                phrases, signs = [], []
                for c in conditions:
                    role = c.get("role")
                    obj = (c.get("object") or "").strip()
                    attr = (c.get("attribute") or "").strip()
                    if role == "remove":
                        phrase = obj or attr
                        sign = -1.0
                    elif role in ("add", "keep"):
                        if obj and obj.casefold() in attr.casefold():
                            phrase = attr
                        else:
                            phrase = f"{obj} {attr}".strip()
                        sign = 1.0
                    else:
                        continue
                    if phrase:
                        phrases.append(phrase)
                        signs.append(sign)
                if phrases:
                    vecs = self.model.encode_texts(phrases)
                    self.role_specs = (vecs, np.asarray(signs, dtype=np.float64))
                else:
                    self.role_specs = (None, None)
            vecs, signs = self.role_specs
            if vecs is not None and len(signs) > 0:
                logits = self.vectors[[self.lookup[i] for i in unseen]] @ vecs.T
                agg = (logits * signs[None, :]).mean(axis=1)
                self.role_cache.update(zip(unseen, agg.astype(float).tolist()))
        self.add_time("attribute_seconds", start)
        return {i: self.role_cache[i] for i in names if i in self.role_cache}

    def rerank_grid(self, names):
        key = tuple(names)
        if key not in self.grid_reranks:
            start = perf_counter()
            conditions = self.evidence.get("conditions") or []
            compact_conds = [
                {k: c[k] for k in ("id", "object", "attribute", "role", "evidence") if k in c}
                for c in conditions
            ]
            try:
                grid_im = montage.build_candidate_grid([self.open(i) for i in names])
                raw = self.model.generate(
                    "rerank_grid",
                    [self.ref, grid_im],
                    instruction=self.query["instruction"],
                    conditions=compact_conds,
                    count=len(names),
                )
                parsed = schema.parse_grid_rerank(raw, len(names))
            except (ValueError, RuntimeError) as exc:
                self.errors["rerank_grid"] = type(exc).__name__
                self.error_details["rerank_grid"] = {"message": str(exc)[:200]}
                parsed = None
            self.grid_reranks[key] = parsed
            self.add_time("verification_seconds", start)
        return self.grid_reranks[key]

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
                self.error_details["verify:" + name] = {"message": str(exc)[:200]}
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
                a_ref=scores.get("a_ref"),
                b_ref=scores.get("nofb_b_ref" if method == "P-noFB" else "b_ref"),
                drift_cos=item.get("drift_cos", 1.0),
                v4_cfg=self.cfg.get("v4"),
                role_scores=self.role_scores,
                rerank_grid=self.rerank_grid,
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
            p = (
                self.probs
                if record["A"] in self.probs and all(r["id"] in self.probs for r in intervals)
                else {}
            )
            item["intervals"] = selector.score_intervals(
                intervals, record["A"], p, beta=self.cfg["beta"], gamma=self.cfg["gamma"]
            )
        return record
